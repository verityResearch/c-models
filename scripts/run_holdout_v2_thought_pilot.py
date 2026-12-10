#!/usr/bin/env python3
"""Run the exact production thought prompt as a replayable diagnostic pilot.

This runner does not mint judge authority or a calibration digest. It preserves
the canonical OpenAI-compatible request and complete response bytes, holds the
current production renderer sources and explicitly named deployment files, and
replays every verdict and metric before publishing a report. Requested sampling
knobs are not effective-semantics attestations, and caller-supplied pilot
provenance is not independently re-established here.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import time
from typing import Any, Iterator, Mapping, Sequence
from urllib import request


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from gem_pipeline.judge_authority import (  # noqa: E402
    THOUGHT_ROLE,
    canonical_sha256,
    hold_judge_source_authority,
    validate_request_semantics,
)
from holdout_v2_builder_common import read_regular_json  # noqa: E402
from judge_output_contract_precheck import (  # noqa: E402
    require_passing_precheck,
)


PILOT_SCHEMA = "english-thought-judge-diagnostic-pilot-v2"
LEGACY_PILOT_SCHEMA = "english-thought-judge-diagnostic-pilot-v1"
REPORT_SCHEMA = "english-thought-judge-native-diagnostic-report-v2"
LAYER = "thought"
MAX_HTTP_RESPONSE_BODY_BYTES = 1024 * 1024
MAX_HTTP_RESPONSE_BODY_BASE64_CHARS = 4 * (
    (MAX_HTTP_RESPONSE_BODY_BYTES + 2) // 3)
DERIVATION_NEGATIVE_MUTATIONS = (
    "answer_only_assertion",
    "circular_answer_justification",
    "irrelevant_surface_feature_justification",
    "unsupported_authority_appeal",
)
RULE_NEGATIVE_MUTATIONS = (
    "explicit_unused_rule_name_drop",
    "ornamental_rule_name_drop",
    "misapplied_rule_name_drop",
    "irrelevant_rule_name_drop",
)
REQUIRED_DEPLOYMENT_BINDINGS = frozenset({
    "model_artifact",
    "runtime_executable",
    "model_launcher",
    "router_executable",
    "router_config",
    "runner_source_snapshot",
})
ROLE_PAIR_REQUIRED_DEPLOYMENT_BINDINGS = frozenset({
    "semantic_model_artifact",
    "thought_model_artifact",
    "runtime_executable",
    "semantic_model_launcher",
    "thought_model_launcher",
    "router_executable",
    "semantic_router_config",
    "thought_router_config",
    "runner_source_snapshot",
})
DEFAULT_REQUEST_SEMANTICS: Mapping[str, Any] = {
    "reasoning_effort": "none",
    "temperature": 0,
    "seed": 0,
    "top_p": 1.0,
    "top_k": 0,
    "max_output_tokens": 384,
    "stop_sequences": [],
    "response_format": "json_object",
}
_BINDING_LABEL = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_CASE_KEYS = {
    "triplet_id", "source_fingerprint", "family_name", "instruction",
    "response", "case_id", "thought", "mutation", "expected_derives",
    "expected_rule_used",
}


class ResponseBodyTooLarge(ValueError):
    """Raised when a judge HTTP response exceeds the retained-byte limit."""


def _read_response_body(response: Any) -> bytes:
    body = response.read(MAX_HTTP_RESPONSE_BODY_BYTES + 1)
    if len(body) > MAX_HTTP_RESPONSE_BODY_BYTES:
        del body
        raise ResponseBodyTooLarge(
            "judge HTTP response body exceeds "
            f"{MAX_HTTP_RESPONSE_BODY_BYTES} bytes")
    return body


def _canonical_sha256(value: Any) -> str:
    """Compatibility alias used by the deterministic pilot builder."""
    return canonical_sha256(value)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"thought-judge JSON repeats key: {key}")
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"thought-judge JSON contains non-finite number: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(
            f"thought-judge JSON contains non-finite number: {value}")
    return parsed


def _strict_json_loads(value: str | bytes) -> Any:
    return json.loads(
        value,
        object_pairs_hook=_reject_duplicate_pairs,
        parse_constant=_reject_nonfinite,
        parse_float=_finite_float,
    )


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _sha256(value: Any, label: str) -> str:
    digest = _nonempty_text(value, label)
    if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _validated_pilot_cases(pilot: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    schema = pilot.get("schema")
    cases = pilot.get("cases")
    if schema not in {PILOT_SCHEMA, LEGACY_PILOT_SCHEMA} \
            or pilot.get("non_authoritative") is not True:
        raise ValueError("thought pilot contract is invalid")
    if not isinstance(cases, list) or not cases \
            or pilot.get("cases_sha256") != canonical_sha256(cases):
        raise ValueError("thought pilot cases are invalid")
    if schema == LEGACY_PILOT_SCHEMA:
        # Historical v1 diagnostics remain readable. Their looser labels and
        # metadata never acquire the stricter v2 calibration posture.
        return cases

    expected_top_keys = {
        "schema", "non_authoritative", "semantic_pilot_schema",
        "semantic_pilot_cases_sha256", "derivation_negative_mutations",
        "rule_negative_mutations", "source_count", "case_count",
        "family_count", "cases_sha256", "cases",
    }
    if set(pilot) != expected_top_keys:
        raise ValueError("thought pilot v2 keys are not exact")
    if pilot.get("semantic_pilot_schema") not in {
            "english-judge-diagnostic-pilot-v1",
            "english-judge-diagnostic-pilot-v2",
            }:
        raise ValueError("thought pilot semantic source schema is invalid")
    _sha256(
        pilot.get("semantic_pilot_cases_sha256"),
        "thought pilot semantic cases digest")
    if pilot.get("derivation_negative_mutations") \
            != list(DERIVATION_NEGATIVE_MUTATIONS):
        raise ValueError("thought pilot derivation mutation catalog is invalid")
    if pilot.get("rule_negative_mutations") != list(RULE_NEGATIVE_MUTATIONS):
        raise ValueError("thought pilot rule mutation catalog is invalid")

    triplets: dict[str, list[Mapping[str, Any]]] = {}
    case_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, Mapping) or set(case) != _CASE_KEYS:
            raise ValueError("thought pilot v2 case keys are not exact")
        for field in (
            "triplet_id", "family_name", "instruction", "response",
            "case_id", "thought", "mutation",
        ):
            _nonempty_text(case.get(field), f"thought pilot case {field}")
        _sha256(
            case.get("source_fingerprint"),
            "thought pilot source fingerprint")
        if not isinstance(case.get("expected_derives"), bool) \
                or not isinstance(case.get("expected_rule_used"), bool):
            raise ValueError("thought pilot v2 verdict labels must be booleans")
        case_id = str(case["case_id"])
        if case_id in case_ids:
            raise ValueError("thought pilot v2 case IDs must be unique")
        case_ids.add(case_id)
        triplets.setdefault(str(case["triplet_id"]), []).append(case)

    source_fingerprints: set[str] = set()
    observed_derivation_mutations: Counter[str] = Counter()
    observed_rule_mutations: Counter[str] = Counter()
    for triplet_id, rows in triplets.items():
        if len(rows) != 3:
            raise ValueError(f"thought pilot triplet {triplet_id} is incomplete")
        for field in (
            "source_fingerprint", "family_name", "instruction", "response",
        ):
            if len({row[field] for row in rows}) != 1:
                raise ValueError(
                    f"thought pilot triplet {triplet_id} changes {field}")
        source = str(rows[0]["source_fingerprint"])
        if source in source_fingerprints:
            raise ValueError("thought pilot v2 repeats a source across triplets")
        source_fingerprints.add(source)
        labels = {
            (
                str(row["mutation"]), row["expected_derives"],
                row["expected_rule_used"],
            )
            for row in rows
        }
        sound = {("none", True, True)}
        derivation = {
            (mutation, False, True)
            for mutation in DERIVATION_NEGATIVE_MUTATIONS
        }
        bad_rule = {
            (mutation, True, False) for mutation in RULE_NEGATIVE_MUTATIONS
        }
        if len(labels & sound) != 1 or len(labels & derivation) != 1 \
                or len(labels & bad_rule) != 1 or len(labels) != 3:
            raise ValueError(
                f"thought pilot triplet {triplet_id} label catalog is invalid")
        observed_derivation_mutations.update(
            mutation for mutation, expected_derives, expected_rule_used in labels
            if expected_derives is False and expected_rule_used is True)
        observed_rule_mutations.update(
            mutation for mutation, expected_derives, expected_rule_used in labels
            if expected_derives is True and expected_rule_used is False)

    mutation_count = len(DERIVATION_NEGATIVE_MUTATIONS)
    if len(triplets) < mutation_count or len(triplets) % mutation_count != 0:
        raise ValueError(
            "thought pilot v2 source count must balance the mutation catalogs")
    expected_per_mutation = len(triplets) // mutation_count
    expected_derivation_mutations = Counter({
        mutation: expected_per_mutation
        for mutation in DERIVATION_NEGATIVE_MUTATIONS
    })
    expected_rule_mutations = Counter({
        mutation: expected_per_mutation for mutation in RULE_NEGATIVE_MUTATIONS
    })
    if observed_derivation_mutations != expected_derivation_mutations:
        raise ValueError(
            "thought pilot v2 derivation mutation coverage is not balanced")
    if observed_rule_mutations != expected_rule_mutations:
        raise ValueError(
            "thought pilot v2 rule mutation coverage is not balanced")

    summary = {
        "source_count": len(triplets),
        "case_count": len(cases),
        "family_count": len({str(case["family_name"]) for case in cases}),
    }
    if any(
        isinstance(pilot.get(field), bool)
        or not isinstance(pilot.get(field), int)
        or pilot.get(field) != expected
        for field, expected in summary.items()
    ):
        raise ValueError("thought pilot v2 summary counts do not replay")
    return cases


def _validated_runtime_cases(
    cases: list[Mapping[str, Any]], schema: Any,
) -> list[Mapping[str, Any]]:
    validated: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping) or set(case) != _CASE_KEYS:
            raise ValueError(f"thought pilot case {index} keys are not exact")
        for field in (
            "triplet_id", "family_name", "instruction", "response",
            "case_id", "thought", "mutation",
        ):
            _nonempty_text(case.get(field), f"thought pilot case {index} {field}")
        _sha256(
            case.get("source_fingerprint"),
            f"thought pilot case {index} source fingerprint")
        if not isinstance(case.get("expected_derives"), bool):
            raise ValueError("thought pilot expected_derives must be boolean")
        expected_rule = case.get("expected_rule_used")
        if not isinstance(expected_rule, bool) \
                and not (schema == LEGACY_PILOT_SCHEMA and expected_rule is None):
            raise ValueError(
                "thought pilot expected_rule_used must be boolean or legacy null")
        case_id = str(case["case_id"])
        if case_id in seen:
            raise ValueError("thought pilot case IDs must be unique")
        seen.add(case_id)
        validated.append(case)
    return validated


def parse_thought_output(value: Any) -> dict[str, Any]:
    """Validate one parsed output against the production thought shape."""
    if not isinstance(value, Mapping):
        raise ValueError("thought-judge output must be an object")
    verdict = dict(value)
    if set(verdict) != {"derives", "rule_used", "errors"}:
        raise ValueError("thought-judge verdict schema mismatch")
    if not isinstance(verdict["derives"], bool) \
            or not isinstance(verdict["rule_used"], bool):
        raise ValueError("thought-judge verdicts must be booleans")
    errors = verdict["errors"]
    if not isinstance(errors, list) \
            or any(not isinstance(item, str) for item in errors):
        raise ValueError("thought-judge errors must be an array of strings")
    return verdict


def parse_message(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not isinstance(value.get("content"), str):
        raise ValueError("thought-judge message content must be text")
    try:
        verdict = _strict_json_loads(value["content"])
    except json.JSONDecodeError as exc:
        raise ValueError("thought-judge content is not JSON") from exc
    return parse_thought_output(verdict)


def _bounded_text(value: Any, limit: int = 4096) -> dict[str, Any]:
    if not isinstance(value, str):
        return {"raw_content_type": type(value).__name__}
    encoded = value.encode("utf-8")
    return {
        "raw_content_sha256": hashlib.sha256(encoded).hexdigest(),
        "raw_content_bytes": len(encoded),
        "raw_content_truncated": len(encoded) > limit,
        "raw_content": encoded[:limit].decode("utf-8", errors="replace"),
    }


def _response_evidence(body: bytes) -> dict[str, Any]:
    return {
        "response_body_base64": base64.b64encode(body).decode("ascii"),
        "response_body_sha256": hashlib.sha256(body).hexdigest(),
        "response_body_bytes": len(body),
    }


def _response_bytes(value: Mapping[str, Any]) -> bytes:
    encoded = value.get("response_body_base64")
    if not isinstance(encoded, str):
        raise ValueError("thought diagnostic response body must be base64 text")
    byte_length = value.get("response_body_bytes")
    if isinstance(byte_length, bool) or not isinstance(byte_length, int) \
            or not 0 <= byte_length <= MAX_HTTP_RESPONSE_BODY_BYTES:
        raise ValueError(
            "thought diagnostic response body byte length is invalid")
    if len(encoded) > MAX_HTTP_RESPONSE_BODY_BASE64_CHARS:
        raise ValueError(
            "thought diagnostic response body base64 exceeds maximum length")
    try:
        body = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValueError("thought diagnostic response body base64 is invalid") from exc
    if byte_length != len(body):
        raise ValueError("thought diagnostic response body byte length mismatch")
    digest = _sha256(
        value.get("response_body_sha256"),
        "thought diagnostic response body digest")
    if digest != hashlib.sha256(body).hexdigest():
        raise ValueError("thought diagnostic response body digest mismatch")
    return body


def _decode_openai_response(
    body: bytes,
) -> tuple[Mapping[str, Any], Mapping[str, Any], dict[str, Any], str]:
    decoded = _strict_json_loads(body)
    if not isinstance(decoded, Mapping):
        raise ValueError("thought-judge response must be an object")
    choices = decoded.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], Mapping):
        raise ValueError("thought-judge response choices are malformed")
    choice = choices[0]
    message = choice.get("message")
    verdict = parse_message(message)
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        raise ValueError(
            f"thought-judge finish_reason is {finish_reason!r}")
    assert isinstance(message, Mapping)
    return decoded, message, verdict, finish_reason


def _best_effort_message_content(body: bytes) -> Any:
    try:
        decoded = _strict_json_loads(body)
        if not isinstance(decoded, Mapping):
            return None
        choices = decoded.get("choices")
        if not isinstance(choices, list) or not choices \
                or not isinstance(choices[0], Mapping):
            return None
        message = choices[0].get("message")
        if not isinstance(message, Mapping):
            return None
        return message.get("content")
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _validated_deployment_bindings(
    value: Any,
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError("thought diagnostic deployment bindings must be an object")
    bindings = dict(value)
    labels = set(bindings)
    singular_missing = sorted(REQUIRED_DEPLOYMENT_BINDINGS - labels)
    pair_missing = sorted(ROLE_PAIR_REQUIRED_DEPLOYMENT_BINDINGS - labels)
    if singular_missing and pair_missing:
        raise ValueError(
            "thought diagnostic deployment bindings are incomplete: "
            f"singular={singular_missing}, role_pair={pair_missing}")
    for label, binding in bindings.items():
        if not isinstance(label, str) or not _BINDING_LABEL.fullmatch(label) \
                or not isinstance(binding, Mapping) \
                or set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError("thought diagnostic deployment binding is malformed")
        path = _nonempty_text(
            binding.get("path"), f"deployment binding {label} path")
        if not Path(path).is_absolute():
            raise ValueError(
                f"deployment binding {label} path must be absolute")
        byte_length = binding.get("bytes")
        if isinstance(byte_length, bool) or not isinstance(byte_length, int) \
                or byte_length < 0:
            raise ValueError(
                f"deployment binding {label} byte length is invalid")
        _sha256(binding.get("sha256"), f"deployment binding {label} digest")
    return {
        str(label): dict(binding)
        for label, binding in sorted(bindings.items())
    }


def _run_case(
    case: Mapping[str, Any],
    endpoint: str,
    timeout: float,
    model_name: str,
    request_semantics: Mapping[str, Any],
    source_authority: Any,
) -> dict[str, Any]:
    started = time.monotonic()
    marker = secrets.token_hex(8)
    system_prompt, user_prompt = source_authority.render_case_prompts(
        LAYER,
        instruction=str(case["instruction"]),
        response=str(case["response"]),
        thought=str(case["thought"]),
        marker=marker,
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": request_semantics["temperature"],
        "seed": request_semantics["seed"],
        "top_p": request_semantics["top_p"],
        "top_k": request_semantics["top_k"],
        "max_tokens": request_semantics["max_output_tokens"],
        "stop": request_semantics["stop_sequences"],
        "response_format": {"type": request_semantics["response_format"]},
        "reasoning_effort": request_semantics["reasoning_effort"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    request_bytes = _canonical_bytes(payload)
    request_url = endpoint.rstrip("/") + "/v1/chat/completions"
    req = request.Request(
        request_url,
        data=request_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    result: dict[str, Any] = {
        "case_id": case["case_id"],
        "triplet_id": case["triplet_id"],
        "family_name": case["family_name"],
        "mutation": case["mutation"],
        "expected_derives": case["expected_derives"],
        "expected_rule_used": case["expected_rule_used"],
        "request_url": request_url,
        "request": payload,
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
    }
    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = _read_response_body(response)
    except Exception as exc:  # noqa: BLE001 - transport is recorded fail-closed.
        result.update({
            "status": "transport_failure",
            "predicted_derives": None,
            "predicted_rule_used": None,
            "derives_correct": False,
            "rule_used_correct": False,
            "correct": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
    else:
        try:
            decoded, _message, verdict, finish_reason = (
                _decode_openai_response(body))
        except Exception as exc:  # noqa: BLE001 - output is recorded fail-closed.
            result.update({
                "status": "output_failure",
                "predicted_derives": None,
                "predicted_rule_used": None,
                "derives_correct": False,
                "rule_used_correct": False,
                "correct": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                **_response_evidence(body),
                **_bounded_text(_best_effort_message_content(body)),
            })
        else:
            derives_correct = (
                verdict["derives"] is case["expected_derives"])
            expected_rule = case["expected_rule_used"]
            rule_correct = expected_rule is None \
                or verdict["rule_used"] is expected_rule
            result.update({
                "status": "judged",
                "predicted_derives": verdict["derives"],
                "predicted_rule_used": verdict["rule_used"],
                "derives_correct": derives_correct,
                "rule_used_correct": rule_correct,
                "correct": derives_correct and rule_correct,
                "raw_output": verdict,
                **_response_evidence(body),
                "finish_reason": finish_reason,
                "usage": decoded.get("usage"),
                "timings": decoded.get("timings"),
                "system_fingerprint": decoded.get("system_fingerprint"),
            })
    result["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return result


def _metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    judged = [row for row in results if row["status"] == "judged"]
    derives_invalid = [
        row for row in judged if row["expected_derives"] is False]
    derives_valid = [
        row for row in judged if row["expected_derives"] is True]
    rule_scored = [
        row for row in judged if row["expected_rule_used"] is not None]
    rule_invalid = [
        row for row in rule_scored if row["expected_rule_used"] is False]
    rule_valid = [
        row for row in rule_scored if row["expected_rule_used"] is True]
    return {
        "case_count": len(results),
        "judged_count": len(judged),
        "correct_count": sum(row["correct"] is True for row in judged),
        "derives_correct_count": sum(
            row["derives_correct"] is True for row in judged),
        "critical_derivation_false_accept_count": sum(
            row["predicted_derives"] is True for row in derives_invalid),
        "derivation_false_reject_count": sum(
            row["predicted_derives"] is False for row in derives_valid),
        "rule_used_correct_count": sum(
            row["rule_used_correct"] is True for row in rule_scored),
        "rule_used_scored_count": len(rule_scored),
        "rule_false_accept_count": sum(
            row["predicted_rule_used"] is True for row in rule_invalid),
        "rule_false_reject_count": sum(
            row["predicted_rule_used"] is False for row in rule_valid),
        "output_failure_count": sum(
            row["status"] == "output_failure" for row in results),
        "transport_failure_count": sum(
            row["status"] == "transport_failure" for row in results),
    }


def _pilot_source_posture(pilot: Mapping[str, Any]) -> dict[str, bool]:
    semantic_digest = pilot.get("semantic_pilot_cases_sha256")
    caller_asserted = isinstance(semantic_digest, str) \
        and len(semantic_digest) == 64 \
        and all(character in "0123456789abcdef" for character in semantic_digest)
    return {
        "semantic_pilot_binding_caller_asserted": caller_asserted,
        "semantic_pilot_binding_replayed": False,
        "expected_derives_recomputed": False,
        "expected_rule_used_recomputed": False,
        "mutation_derivation_recomputed": False,
        "source_fingerprint_recomputed": False,
        "source_exclusion_replayed": False,
    }


def run_pilot(
    pilot: Mapping[str, Any],
    endpoint: str,
    *,
    source_authority: Any,
    workers: int = 1,
    timeout: float = 660.0,
    model_name: str = "bound-by-endpoint",
    request_semantics: Mapping[str, Any] = DEFAULT_REQUEST_SEMANTICS,
    deployment_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the exact production thought layer and return replayable evidence."""
    cases = _validated_runtime_cases(
        _validated_pilot_cases(pilot), pilot.get("schema"))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be positive")
    semantics = dict(validate_request_semantics(
        request_semantics, "thought diagnostic request semantics"))
    _nonempty_text(model_name, "model_name")
    _nonempty_text(endpoint, "endpoint")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or timeout <= 0:
        raise ValueError("timeout must be positive")
    if not math.isfinite(float(timeout)):
        raise ValueError("timeout must be finite")
    bindings = _validated_deployment_bindings(deployment_bindings)
    source_authority.assert_unchanged()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _run_case,
                case,
                endpoint,
                float(timeout),
                model_name,
                semantics,
                source_authority,
            )
            for case in cases
        ]
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: str(row["case_id"]))
    source_authority.assert_unchanged()
    contract = dict(source_authority.role_contract(THOUGHT_ROLE))
    source_authority.assert_unchanged()
    return {
        "schema": REPORT_SCHEMA,
        "non_authoritative": True,
        "authority_granted": False,
        "calibration_digest_eligible": False,
        "transport_profile": "openai-compatible-diagnostic-v1",
        "production_transport_parity": False,
        "effective_request_attested": False,
        "deployment_attested": False,
        "runner_execution_attested": False,
        "pilot_source_posture": _pilot_source_posture(pilot),
        "pilot_schema": pilot["schema"],
        "pilot_object_sha256": canonical_sha256(pilot),
        "pilot_cases_sha256": pilot["cases_sha256"],
        "semantic_pilot_schema": pilot.get("semantic_pilot_schema"),
        "semantic_pilot_cases_sha256": pilot.get(
            "semantic_pilot_cases_sha256"),
        "endpoint": endpoint,
        "model_name": model_name,
        "production_prompt_text_and_shape_contract": contract,
        "deployment_bindings": bindings,
        "deployment_bindings_sha256": canonical_sha256(bindings),
        "requested_openai_semantics": semantics,
        "client_timeout_seconds": float(timeout),
        "workers": workers,
        "metrics": _metrics(results),
        "results_sha256": canonical_sha256(results),
        "results": results,
    }


def _validate_result(
    value: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    endpoint: str,
    model_name: str,
    request_semantics: Mapping[str, Any],
    source_authority: Any,
) -> Mapping[str, Any]:
    row = value
    base_keys = {
        "case_id", "triplet_id", "family_name", "mutation",
        "expected_derives", "expected_rule_used", "request_url", "request",
        "request_sha256", "status", "predicted_derives",
        "predicted_rule_used", "derives_correct", "rule_used_correct",
        "correct", "elapsed_seconds",
    }
    expected_identity = {
        "case_id": case["case_id"],
        "triplet_id": case["triplet_id"],
        "family_name": case["family_name"],
        "mutation": case["mutation"],
        "expected_derives": case["expected_derives"],
        "expected_rule_used": case["expected_rule_used"],
    }
    for field, expected in expected_identity.items():
        if row.get(field) != expected:
            raise ValueError(f"thought diagnostic result {field} mismatch")
    if row.get("request_url") != endpoint.rstrip("/") + "/v1/chat/completions":
        raise ValueError("thought diagnostic result request URL mismatch")
    elapsed = row.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) \
            or not math.isfinite(float(elapsed)) or elapsed < 0:
        raise ValueError("thought diagnostic elapsed_seconds is invalid")

    payload = row.get("request")
    if not isinstance(payload, Mapping):
        raise ValueError("thought diagnostic request must be an object")
    expected_request_keys = {
        "model", "temperature", "seed", "top_p", "top_k", "max_tokens",
        "stop", "response_format", "reasoning_effort", "messages",
    }
    if set(payload) != expected_request_keys:
        raise ValueError("thought diagnostic request keys are not exact")
    if payload.get("model") != model_name \
            or payload.get("temperature") != request_semantics.get("temperature") \
            or payload.get("seed") != request_semantics.get("seed") \
            or payload.get("top_p") != request_semantics.get("top_p") \
            or payload.get("top_k") != request_semantics.get("top_k") \
            or payload.get("max_tokens") != request_semantics.get(
                "max_output_tokens") \
            or payload.get("stop") != request_semantics.get("stop_sequences"):
        raise ValueError("thought diagnostic request sampling mismatch")
    if payload.get("reasoning_effort") != request_semantics.get(
            "reasoning_effort"):
        raise ValueError("thought diagnostic request reasoning effort mismatch")
    if payload.get("response_format") != {
            "type": request_semantics.get("response_format")}:
        raise ValueError("thought diagnostic request response format mismatch")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) != 2 \
            or not isinstance(messages[0], Mapping) \
            or not isinstance(messages[1], Mapping) \
            or set(messages[0]) != {"role", "content"} \
            or set(messages[1]) != {"role", "content"} \
            or messages[0].get("role") != "system" \
            or messages[1].get("role") != "user" \
            or not isinstance(messages[0].get("content"), str) \
            or not isinstance(messages[1].get("content"), str):
        raise ValueError("thought diagnostic request messages are malformed")
    expected_system, expected_user = source_authority.render_bound_case_prompts(
        LAYER,
        instruction=str(case["instruction"]),
        response=str(case["response"]),
        thought=str(case["thought"]),
        system_prompt=str(messages[0]["content"]),
    )
    if messages[0]["content"] != expected_system \
            or messages[1]["content"] != expected_user:
        raise ValueError(
            "thought diagnostic request does not match the exact renderer")
    request_sha256 = _sha256(
        row.get("request_sha256"), "thought diagnostic request digest")
    if request_sha256 != canonical_sha256(payload):
        raise ValueError("thought diagnostic request digest mismatch")

    status = row.get("status")
    if status == "judged":
        allowed = base_keys | {
            "raw_output", "response_body_sha256", "response_body_base64",
            "response_body_bytes", "finish_reason", "usage", "timings",
            "system_fingerprint",
        }
        if set(row) != allowed:
            raise ValueError("judged thought diagnostic result keys are not exact")
        body = _response_bytes(row)
        decoded, _message, preserved_output, preserved_finish = (
            _decode_openai_response(body))
        output = parse_thought_output(row.get("raw_output"))
        if output != preserved_output:
            raise ValueError(
                "thought diagnostic raw output disagrees with preserved response body")
        expected_rule = case["expected_rule_used"]
        derives_correct = output["derives"] is case["expected_derives"]
        rule_correct = expected_rule is None \
            or output["rule_used"] is expected_rule
        expected_scalars = {
            "predicted_derives": output["derives"],
            "predicted_rule_used": output["rule_used"],
            "derives_correct": derives_correct,
            "rule_used_correct": rule_correct,
            "correct": derives_correct and rule_correct,
            "finish_reason": preserved_finish,
        }
        for field, expected in expected_scalars.items():
            if row.get(field) != expected:
                raise ValueError(
                    f"thought diagnostic {field} disagrees with response body")
        for field in ("usage", "timings", "system_fingerprint"):
            if row.get(field) != decoded.get(field):
                raise ValueError(
                    f"thought diagnostic {field} disagrees with response body")
    elif status == "transport_failure":
        allowed = base_keys | {"error_type", "error"}
        if set(row) != allowed:
            raise ValueError(
                "transport-failure thought result keys are not exact")
        for field in (
            "predicted_derives", "predicted_rule_used",
        ):
            if row.get(field) is not None:
                raise ValueError("thought transport failure must fail closed")
        for field in (
            "derives_correct", "rule_used_correct", "correct",
        ):
            if row.get(field) is not False:
                raise ValueError("thought transport failure must fail closed")
        _nonempty_text(row.get("error_type"), "thought transport error type")
        _nonempty_text(row.get("error"), "thought transport error")
    elif status == "output_failure":
        evidence_keys = set(row) - base_keys - {
            "error_type", "error", "response_body_sha256",
            "response_body_base64", "response_body_bytes",
        }
        if evidence_keys not in (
            {"raw_content_type"},
            {
                "raw_content_sha256", "raw_content_bytes",
                "raw_content_truncated", "raw_content",
            },
        ):
            raise ValueError(
                "output-failure thought raw evidence keys are not exact")
        for field in ("predicted_derives", "predicted_rule_used"):
            if row.get(field) is not None:
                raise ValueError("thought output failure must fail closed")
        for field in ("derives_correct", "rule_used_correct", "correct"):
            if row.get(field) is not False:
                raise ValueError("thought output failure must fail closed")
        _nonempty_text(row.get("error_type"), "thought output error type")
        _nonempty_text(row.get("error"), "thought output error")
        body = _response_bytes(row)
        try:
            _decode_openai_response(body)
        except Exception as exc:  # noqa: BLE001 - replay exact failure posture.
            if row.get("error_type") != type(exc).__name__ \
                    or row.get("error") != str(exc):
                raise ValueError(
                    "thought output failure disagrees with preserved response body")
        else:
            raise ValueError(
                "thought output-failure body now satisfies the output contract")
        expected_evidence = _bounded_text(_best_effort_message_content(body))
        actual_evidence = {key: row[key] for key in evidence_keys}
        if actual_evidence != expected_evidence:
            raise ValueError(
                "thought raw-content evidence disagrees with response body")
        if "raw_content_sha256" in row:
            _sha256(row["raw_content_sha256"], "thought raw content digest")
            raw_bytes = row.get("raw_content_bytes")
            if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) \
                    or raw_bytes < 0:
                raise ValueError("thought raw content byte length is invalid")
            if not isinstance(row.get("raw_content_truncated"), bool) \
                    or not isinstance(row.get("raw_content"), str):
                raise ValueError("thought raw content evidence is malformed")
        else:
            _nonempty_text(row.get("raw_content_type"), "thought raw content type")
    else:
        raise ValueError("thought diagnostic result status is invalid")
    return row


def validate_report(
    report_value: Any,
    pilot: Mapping[str, Any],
    *,
    source_authority: Any,
    pilot_file_sha256: str | None = None,
) -> Mapping[str, Any]:
    """Independently replay one persisted thought diagnostic report."""
    if not isinstance(report_value, Mapping):
        raise ValueError("thought diagnostic report must be an object")
    report = report_value
    expected_keys = {
        "schema", "non_authoritative", "authority_granted",
        "calibration_digest_eligible", "transport_profile",
        "production_transport_parity", "effective_request_attested",
        "deployment_attested", "runner_execution_attested",
        "pilot_source_posture", "pilot_schema", "pilot_object_sha256",
        "pilot_cases_sha256", "semantic_pilot_schema",
        "semantic_pilot_cases_sha256", "endpoint", "model_name",
        "production_prompt_text_and_shape_contract", "deployment_bindings",
        "deployment_bindings_sha256", "requested_openai_semantics",
        "client_timeout_seconds", "workers", "metrics", "results_sha256",
        "results",
    }
    if pilot_file_sha256 is not None:
        expected_keys.add("pilot_file_sha256")
    if set(report) != expected_keys:
        raise ValueError("thought diagnostic report keys are not exact")
    if report.get("schema") != REPORT_SCHEMA \
            or report.get("non_authoritative") is not True \
            or report.get("authority_granted") is not False \
            or report.get("calibration_digest_eligible") is not False \
            or report.get("transport_profile") != (
                "openai-compatible-diagnostic-v1") \
            or report.get("production_transport_parity") is not False \
            or report.get("effective_request_attested") is not False \
            or report.get("deployment_attested") is not False \
            or report.get("runner_execution_attested") is not False:
        raise ValueError("thought diagnostic report posture is invalid")
    cases = _validated_runtime_cases(
        _validated_pilot_cases(pilot), pilot.get("schema"))
    if report.get("pilot_schema") != pilot.get("schema") \
            or report.get("pilot_object_sha256") != canonical_sha256(pilot) \
            or report.get("pilot_cases_sha256") != pilot.get("cases_sha256") \
            or report.get("semantic_pilot_schema") != pilot.get(
                "semantic_pilot_schema") \
            or report.get("semantic_pilot_cases_sha256") != pilot.get(
                "semantic_pilot_cases_sha256"):
        raise ValueError("thought diagnostic report pilot binding mismatch")
    if report.get("pilot_source_posture") != _pilot_source_posture(pilot):
        raise ValueError("thought diagnostic pilot source posture is invalid")
    if pilot_file_sha256 is not None:
        expected_pilot_digest = _sha256(
            pilot_file_sha256, "expected thought pilot file digest")
        if report.get("pilot_file_sha256") != expected_pilot_digest:
            raise ValueError("thought diagnostic pilot file digest mismatch")
    endpoint = _nonempty_text(report.get("endpoint"), "thought endpoint")
    model_name = _nonempty_text(report.get("model_name"), "thought model name")
    workers = report.get("workers")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("thought diagnostic workers is invalid")
    timeout = report.get("client_timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not math.isfinite(float(timeout)) or timeout <= 0:
        raise ValueError("thought diagnostic client timeout is invalid")
    request_semantics = validate_request_semantics(
        report.get("requested_openai_semantics"),
        "thought diagnostic report requested OpenAI semantics")
    source_authority.assert_unchanged()
    if report.get("production_prompt_text_and_shape_contract") != dict(
            source_authority.role_contract(THOUGHT_ROLE)):
        raise ValueError("thought diagnostic production prompt contract is stale")
    bindings = _validated_deployment_bindings(report.get("deployment_bindings"))
    if report.get("deployment_bindings_sha256") != canonical_sha256(bindings):
        raise ValueError("thought diagnostic deployment binding digest mismatch")
    results = report.get("results")
    if not isinstance(results, list) or len(results) != len(cases):
        raise ValueError("thought diagnostic report result count is invalid")
    if report.get("results_sha256") != canonical_sha256(results):
        raise ValueError("thought diagnostic report results digest mismatch")
    if results != sorted(results, key=lambda row: str(row.get("case_id"))):
        raise ValueError("thought diagnostic results are not canonically ordered")
    cases_by_id = {str(case["case_id"]): case for case in cases}
    seen: set[str] = set()
    validated_results: list[Mapping[str, Any]] = []
    for result in results:
        if not isinstance(result, Mapping):
            raise ValueError("thought diagnostic result must be an object")
        case_id = str(result.get("case_id"))
        if case_id not in cases_by_id or case_id in seen:
            raise ValueError("thought diagnostic result case identity is invalid")
        seen.add(case_id)
        validated_results.append(_validate_result(
            result,
            case=cases_by_id[case_id],
            endpoint=endpoint,
            model_name=model_name,
            request_semantics=request_semantics,
            source_authority=source_authority,
        ))
    if report.get("metrics") != _metrics(validated_results):
        raise ValueError("thought diagnostic report metrics do not replay")
    source_authority.assert_unchanged()
    return report


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev), int(value.st_ino), int(value.st_mode),
        int(value.st_nlink), int(value.st_size), int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


class _HeldBindings:
    def __init__(self, opened: Mapping[str, Mapping[str, Any]]) -> None:
        self._opened = dict(opened)

    @property
    def manifest(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            label: {
                "path": value["path"],
                "bytes": value["bytes"],
                "sha256": value["sha256"],
            }
            for label, value in sorted(self._opened.items())
        }

    def assert_unchanged(self) -> None:
        for label, value in self._opened.items():
            try:
                descriptor_stat = os.fstat(int(value["descriptor"]))
                path_stat = os.lstat(str(value["path"]))
            except OSError as exc:
                raise ValueError(
                    f"deployment binding changed during thought pilot: {label}") \
                    from exc
            if (
                _file_identity(descriptor_stat) != value["identity"]
                or _file_identity(path_stat) != value["identity"]
                or not stat.S_ISREG(descriptor_stat.st_mode)
                or descriptor_stat.st_nlink != 1
            ):
                raise ValueError(
                    f"deployment binding changed during thought pilot: {label}")


@contextmanager
def hold_deployment_bindings(
    bindings: list[str],
) -> Iterator[_HeldBindings]:
    """Hash and hold explicitly named deployment files for the full pilot."""
    if not bindings:
        raise ValueError("at least one deployment binding is required")
    opened: dict[str, Mapping[str, Any]] = {}
    try:
        for item in bindings:
            label, separator, raw_path = item.partition("=")
            if not separator or not _BINDING_LABEL.fullmatch(label):
                raise ValueError(
                    "deployment binding must use lowercase label=/absolute/path")
            if label in opened:
                raise ValueError(f"deployment binding label repeats: {label}")
            path = Path(raw_path)
            if not path.is_absolute():
                raise ValueError(
                    f"deployment binding path must be absolute: {label}")
            if path.resolve(strict=False) != path:
                raise ValueError(
                    "deployment binding path must not traverse symlinks: "
                    f"{label}")
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                before = os.fstat(descriptor)
                path_before = os.lstat(path)
                identity = _file_identity(before)
                if (
                    not stat.S_ISREG(before.st_mode)
                    or before.st_nlink != 1
                    or _file_identity(path_before) != identity
                ):
                    raise ValueError(
                        "deployment binding is not a direct singly linked file: "
                        f"{label}")
                digest = hashlib.sha256()
                offset = 0
                while offset < before.st_size:
                    chunk = os.pread(
                        descriptor,
                        min(4 * 1024 * 1024, before.st_size - offset),
                        offset,
                    )
                    if not chunk:
                        raise ValueError(
                            f"deployment binding ended early: {label}")
                    digest.update(chunk)
                    offset += len(chunk)
                after = os.fstat(descriptor)
                path_after = os.lstat(path)
                if _file_identity(after) != identity \
                        or _file_identity(path_after) != identity:
                    raise ValueError(
                        f"deployment binding changed while hashing: {label}")
                opened[label] = {
                    "descriptor": descriptor,
                    "identity": identity,
                    "path": str(path),
                    "bytes": before.st_size,
                    "sha256": digest.hexdigest(),
                }
            except BaseException:
                os.close(descriptor)
                raise
        held = _HeldBindings(opened)
        held.assert_unchanged()
        yield held
        held.assert_unchanged()
    finally:
        for value in opened.values():
            try:
                os.close(int(value["descriptor"]))
            except OSError:
                pass


def _publish_exclusive(path: str | os.PathLike[str], value: Any) -> Path:
    output = Path(os.path.abspath(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(output, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--semantic-format-precheck",
        required=True,
        help="Companion sealed semantic/adversarial output-contract precheck",
    )
    parser.add_argument(
        "--thought-format-precheck",
        required=True,
        help="Sealed passing thought output-contract precheck",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=660.0)
    parser.add_argument("--model-name", default="bound-by-endpoint")
    parser.add_argument(
        "--reasoning-effort", choices=["none", "low", "medium", "high"],
        default="none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--stop", action="append", default=[])
    parser.add_argument(
        "--bind-file",
        action="append",
        default=[],
        metavar="LABEL=/ABSOLUTE/PATH",
        help="Deployment file to hash and hold for the complete diagnostic",
    )
    args = parser.parse_args()
    pilot, pilot_sha256 = read_regular_json(args.pilot)
    # This records a source snapshot for review, not an attestation of the bytes
    # Python loaded before main() began.
    runner_binding = f"runner_source_snapshot={Path(__file__).resolve()}"
    semantic_precheck_path = Path(args.semantic_format_precheck).resolve()
    thought_precheck_path = Path(args.thought_format_precheck).resolve()
    if semantic_precheck_path == thought_precheck_path:
        raise ValueError("role-specific format prechecks must be distinct")
    precheck_bindings = [
        f"format_precheck_semantic={semantic_precheck_path}",
        f"format_precheck_thought={thought_precheck_path}",
    ]
    with hold_deployment_bindings(
            [runner_binding, *precheck_bindings, *args.bind_file]) as bindings:
        validated_precheck = require_passing_precheck(
            thought_precheck_path,
            required_role=THOUGHT_ROLE,
            endpoint=args.endpoint,
            model_name=args.model_name,
        )
        if bindings.manifest.get(
                "format_precheck_thought") != validated_precheck:
            raise ValueError(
                "held thought format precheck disagrees with validation")
        bindings.assert_unchanged()
        with hold_judge_source_authority() as source_authority:
            report = run_pilot(
                pilot,
                args.endpoint,
                source_authority=source_authority,
                workers=args.workers,
                timeout=args.timeout,
                model_name=args.model_name,
                request_semantics={
                    "reasoning_effort": args.reasoning_effort,
                    "temperature": 0,
                    "seed": args.seed,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "max_output_tokens": args.max_output_tokens,
                    "stop_sequences": args.stop,
                    "response_format": "json_object",
                },
                deployment_bindings=bindings.manifest,
            )
            report["pilot_file_sha256"] = pilot_sha256
            validate_report(
                report,
                pilot,
                source_authority=source_authority,
                pilot_file_sha256=pilot_sha256,
            )
        bindings.assert_unchanged()
    output = _publish_exclusive(args.output, report)
    print(f"English thought-judge diagnostic report saved to {output}")
    print(json.dumps(report["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
