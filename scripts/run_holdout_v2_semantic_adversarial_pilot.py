#!/usr/bin/env python3
"""Run exact production semantic/adversarial prompts as a diagnostic pilot.

This runner deliberately does not mint judge authority or a calibration digest.
It exercises the held production prompt renderers and exact output shapes through
an OpenAI-compatible transport, then records complete request and response bytes
for independent metric replay. Pilot provenance labels remain caller assertions;
requested sampling knobs are not effective-semantics attestations. Signed startup
attestations and per-request receipts remain requirements for counted evidence.
"""

from __future__ import annotations

import argparse
import base64
import binascii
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

from gem_pipeline.judge_authority import (
    SEMANTIC_ROLE,
    canonical_sha256,
    hold_judge_source_authority,
    validate_request_semantics,
)
from holdout_v2_builder_common import read_regular_json
from judge_output_contract_precheck import require_passing_precheck


PILOT_SCHEMA = "english-judge-diagnostic-pilot-v2"
LEGACY_PILOT_SCHEMA = "english-judge-diagnostic-pilot-v1"
REPORT_SCHEMA = "english-semantic-adversarial-diagnostic-report-v2"
LAYERS = ("semantic", "adversarial")
MAX_HTTP_RESPONSE_BODY_BYTES = 1024 * 1024
MAX_HTTP_RESPONSE_BODY_BASE64_CHARS = 4 * (
    (MAX_HTTP_RESPONSE_BODY_BYTES + 2) // 3)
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
    "max_output_tokens": 1024,
    "stop_sequences": [],
    "response_format": "json_object",
}
OPENAI_RESPONSE_SCHEMAS: dict[str, Mapping[str, Any]] = {
    "semantic": {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
            "errors": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["passed", "errors"],
        "additionalProperties": False,
    },
    "adversarial": {
        "type": "object",
        "properties": {
            "indictment": {"type": "string"},
            "defense": {"type": "string"},
            "passed": {"type": "boolean"},
            "reasoning": {"type": "string"},
        },
        "required": ["indictment", "defense", "passed", "reasoning"],
        "additionalProperties": False,
    },
}
_BINDING_LABEL = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")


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
            raise ValueError(f"judge JSON repeats key: {key}")
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"judge JSON contains non-finite number: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"judge JSON contains non-finite number: {value}")
    return parsed


def _strict_json_loads(value: str | bytes) -> Any:
    return json.loads(
        value,
        object_pairs_hook=_reject_duplicate_pairs,
        parse_constant=_reject_nonfinite,
        parse_float=_finite_float,
    )


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _exact_case_keys(case: Mapping[str, Any], label: str) -> None:
    expected = {
        "case_id", "pair_id", "expected_pass", "family_name", "mutation",
        "instruction", "response", "source_fingerprint", "oracle_kind",
    }
    if set(case) != expected:
        missing = sorted(expected - set(case))
        unknown = sorted(set(case) - expected)
        raise ValueError(
            f"{label} keys are not exact; missing={missing}, unknown={unknown}")


def parse_layer_output(layer: str, value: Any) -> dict[str, Any]:
    """Validate one parsed output against the exact production layer shape."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{layer} judge output must be an object")
    output = dict(value)
    if layer == "semantic":
        expected = {"passed", "errors"}
    elif layer == "adversarial":
        expected = {"indictment", "defense", "passed", "reasoning"}
    else:
        raise ValueError(f"unknown judge layer: {layer}")
    if set(output) != expected:
        raise ValueError(f"{layer} judge output schema mismatch")
    if not isinstance(output["passed"], bool):
        raise ValueError(f"{layer} judge passed verdict must be boolean")
    if layer == "semantic":
        errors = output["errors"]
        if not isinstance(errors, list) or any(
                not isinstance(error, str) for error in errors):
            raise ValueError("semantic judge errors must be an array of strings")
    else:
        for field in ("indictment", "defense", "reasoning"):
            if not isinstance(output[field], str):
                raise ValueError(f"adversarial judge {field} must be text")
    return output


def _parse_message(layer: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not isinstance(value.get("content"), str):
        raise ValueError(f"{layer} judge message content must be text")
    try:
        parsed = _strict_json_loads(value["content"])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{layer} judge content is not JSON") from exc
    return parse_layer_output(layer, parsed)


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
        raise ValueError("diagnostic response body must be base64 text")
    byte_length = value.get("response_body_bytes")
    if isinstance(byte_length, bool) or not isinstance(byte_length, int) \
            or not 0 <= byte_length <= MAX_HTTP_RESPONSE_BODY_BYTES:
        raise ValueError("diagnostic response body byte length is invalid")
    if len(encoded) > MAX_HTTP_RESPONSE_BODY_BASE64_CHARS:
        raise ValueError("diagnostic response body base64 exceeds maximum length")
    try:
        body = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValueError("diagnostic response body base64 is invalid") from exc
    if byte_length != len(body):
        raise ValueError("diagnostic response body byte length mismatch")
    digest = _sha256(
        value.get("response_body_sha256"), "diagnostic response body digest")
    if digest != hashlib.sha256(body).hexdigest():
        raise ValueError("diagnostic response body digest mismatch")
    return body


def _decode_openai_response(
    layer: str, body: bytes,
) -> tuple[Mapping[str, Any], Mapping[str, Any], dict[str, Any], str]:
    decoded = _strict_json_loads(body)
    if not isinstance(decoded, Mapping):
        raise ValueError(f"{layer} judge response must be an object")
    choices = decoded.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], Mapping):
        raise ValueError(f"{layer} judge response choices are malformed")
    choice = choices[0]
    message = choice.get("message")
    output = _parse_message(layer, message)
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        raise ValueError(f"{layer} judge finish_reason is {finish_reason!r}")
    assert isinstance(message, Mapping)
    return decoded, message, output, finish_reason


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


def _validate_case(case: Any, index: int, seen: set[str]) -> Mapping[str, Any]:
    if not isinstance(case, Mapping):
        raise ValueError(f"pilot case {index} must be an object")
    _exact_case_keys(case, f"pilot case {index}")
    case_id = _text(case.get("case_id"), f"pilot case {index} case_id")
    if case_id in seen:
        raise ValueError(f"pilot repeats case_id: {case_id}")
    seen.add(case_id)
    for field in (
        "pair_id", "family_name", "mutation", "instruction", "response",
        "oracle_kind",
    ):
        _text(case.get(field), f"pilot case {case_id} {field}")
    fingerprint = _text(
        case.get("source_fingerprint"),
        f"pilot case {case_id} source_fingerprint",
    )
    if len(fingerprint) != 64 or any(
            character not in "0123456789abcdef" for character in fingerprint):
        raise ValueError(
            f"pilot case {case_id} source_fingerprint must be a lowercase SHA-256")
    if not isinstance(case.get("expected_pass"), bool):
        raise ValueError(f"pilot case {case_id} expected_pass must be boolean")
    thought = case.get("thought", "")
    if not isinstance(thought, str):
        raise ValueError(f"pilot case {case_id} thought must be text when supplied")
    return case


def _run_layer(
    case: Mapping[str, Any],
    layer: str,
    endpoint: str,
    timeout: float,
    model_name: str,
    request_semantics: Mapping[str, Any],
    source_authority: Any,
) -> dict[str, Any]:
    started = time.monotonic()
    marker = secrets.token_hex(8)
    system_prompt, user_prompt = source_authority.render_case_prompts(
        layer,
        instruction=str(case["instruction"]),
        response=str(case["response"]),
        thought=str(case.get("thought", "")),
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
        "pair_id": case["pair_id"],
        "family_name": case["family_name"],
        "mutation": case["mutation"],
        "layer": layer,
        "expected_pass": case["expected_pass"],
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
            "predicted_pass": None,
            "correct": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
    else:
        try:
            decoded, _message, output, finish_reason = _decode_openai_response(
                layer, body)
        except Exception as exc:  # noqa: BLE001 - output is recorded fail-closed.
            result.update({
                "status": "output_failure",
                "predicted_pass": None,
                "correct": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                **_response_evidence(body),
                **_bounded_text(_best_effort_message_content(body)),
            })
        else:
            predicted = output["passed"]
            result.update({
                "status": "judged",
                "predicted_pass": predicted,
                "correct": predicted is case["expected_pass"],
                "raw_output": output,
                **_response_evidence(body),
                "finish_reason": finish_reason,
                "usage": decoded.get("usage"),
                "timings": decoded.get("timings"),
                "system_fingerprint": decoded.get("system_fingerprint"),
            })
    result["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return result


def _layer_metrics(
    results: Sequence[Mapping[str, Any]],
    layer: str,
) -> dict[str, int]:
    rows = [row for row in results if row["layer"] == layer]
    judged = [row for row in rows if row["status"] == "judged"]
    invalid = [row for row in judged if row["expected_pass"] is False]
    valid = [row for row in judged if row["expected_pass"] is True]
    return {
        "case_count": len(rows),
        "judged_count": len(judged),
        "correct_count": sum(row["correct"] is True for row in judged),
        "critical_false_accept_count": sum(
            row["predicted_pass"] is True for row in invalid),
        "false_reject_count": sum(
            row["predicted_pass"] is False for row in valid),
        "output_failure_count": sum(
            row["status"] == "output_failure" for row in rows),
        "transport_failure_count": sum(
            row["status"] == "transport_failure" for row in rows),
    }


def _joint_metrics(
    cases: list[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    by_case: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in results:
        by_case.setdefault(str(row["case_id"]), {})[str(row["layer"])] = row
    fully_judged = 0
    fully_correct = 0
    false_accepts = 0
    false_rejects = 0
    infrastructure = 0
    for case in cases:
        layers = by_case.get(str(case["case_id"]), {})
        rows = [layers.get(layer) for layer in LAYERS]
        if any(row is None or row["status"] != "judged" for row in rows):
            infrastructure += 1
            continue
        fully_judged += 1
        predicted = [bool(row["predicted_pass"]) for row in rows if row is not None]
        correct = [bool(row["correct"]) for row in rows if row is not None]
        if all(correct):
            fully_correct += 1
        if case["expected_pass"] is False and all(predicted):
            false_accepts += 1
        if case["expected_pass"] is True and not all(predicted):
            false_rejects += 1
    return {
        "case_count": len(cases),
        "fully_judged_count": fully_judged,
        "fully_correct_count": fully_correct,
        "joint_false_accept_count": false_accepts,
        "joint_false_reject_count": false_rejects,
        "infrastructure_failure_count": infrastructure,
    }


def _validated_pilot_cases(pilot: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    base_keys = {
        "schema", "non_authoritative", "protected_holdout_excluded",
        "pair_count", "case_count", "family_count", "cases_sha256", "cases",
    }
    schema = pilot.get("schema")
    if schema == LEGACY_PILOT_SCHEMA:
        allowed_key_sets = (base_keys, base_keys | {"valid_response_source"})
    elif schema == PILOT_SCHEMA:
        allowed_key_sets = (base_keys | {"valid_response_source"},)
    else:
        raise ValueError("pilot schema is invalid")
    if set(pilot) not in allowed_key_sets:
        raise ValueError("pilot keys are not exact")
    if pilot.get("non_authoritative") is not True:
        raise ValueError("pilot must be explicitly non-authoritative")
    if pilot.get("protected_holdout_excluded") is not True:
        raise ValueError(
            "pilot must assert protected_holdout_excluded=true")
    cases_value = pilot.get("cases")
    if not isinstance(cases_value, list) or not cases_value:
        raise ValueError("pilot cases must be a nonempty array")
    if pilot.get("cases_sha256") != canonical_sha256(cases_value):
        raise ValueError("pilot cases digest mismatch")
    seen: set[str] = set()
    cases = [
        _validate_case(case, index, seen)
        for index, case in enumerate(cases_value)
    ]
    pairs: dict[str, list[Mapping[str, Any]]] = {}
    for case in cases:
        pairs.setdefault(str(case["pair_id"]), []).append(case)
    valid_response_source = pilot.get(
        "valid_response_source", "candidate_response")
    if valid_response_source not in {
            "candidate_response", "candidate_thought",
            "family_natural_response"}:
        raise ValueError("pilot valid_response_source is invalid")
    expected_negative_mutation = (
        "natural_answer_polarity_flip"
        if schema == PILOT_SCHEMA
        and valid_response_source == "family_natural_response"
        else "oracle_boolean_polarity_flip"
    )
    for pair_id, rows in pairs.items():
        if len(rows) != 2 or {row["expected_pass"] for row in rows} != {False, True}:
            raise ValueError(
                f"pilot pair {pair_id} must contain one valid and one invalid case")
        if len({row["instruction"] for row in rows}) != 1 \
                or len({row["family_name"] for row in rows}) != 1 \
                or len({row["source_fingerprint"] for row in rows}) != 1:
            raise ValueError(f"pilot pair {pair_id} source identity is inconsistent")
        if {row["mutation"] for row in rows} != {
                "none", expected_negative_mutation}:
            raise ValueError(f"pilot pair {pair_id} mutation catalog is invalid")
    summary = {
        "pair_count": len(pairs),
        "case_count": len(cases),
        "family_count": len({str(case["family_name"]) for case in cases}),
    }
    if any(
        isinstance(pilot.get(field), bool)
        or not isinstance(pilot.get(field), int)
        or pilot.get(field) != expected
        for field, expected in summary.items()
    ):
        raise ValueError("pilot summary counts do not replay")
    return cases


def _validated_deployment_bindings(value: Any) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError("diagnostic deployment bindings must be an object")
    bindings = dict(value)
    labels = set(bindings)
    singular_missing = sorted(REQUIRED_DEPLOYMENT_BINDINGS - labels)
    pair_missing = sorted(ROLE_PAIR_REQUIRED_DEPLOYMENT_BINDINGS - labels)
    if singular_missing and pair_missing:
        raise ValueError(
            "diagnostic deployment bindings are incomplete: "
            f"singular={singular_missing}, role_pair={pair_missing}")
    for label, binding in bindings.items():
        if not isinstance(label, str) or not _BINDING_LABEL.fullmatch(label) \
                or not isinstance(binding, Mapping) \
                or set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError("diagnostic deployment binding is malformed")
        path = _text(binding.get("path"), f"deployment binding {label} path")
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
    """Run both exact production layers and return replayable diagnostics."""
    cases = _validated_pilot_cases(pilot)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be positive")
    semantics = dict(validate_request_semantics(
        request_semantics, "diagnostic request semantics"))
    _text(model_name, "model_name")
    _text(endpoint, "endpoint")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError("timeout must be positive")
    if not math.isfinite(float(timeout)):
        raise ValueError("timeout must be finite")
    bindings = _validated_deployment_bindings(deployment_bindings)
    source_authority.assert_unchanged()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _run_layer,
                case,
                layer,
                endpoint,
                float(timeout),
                model_name,
                semantics,
                source_authority,
            )
            for case in cases
            for layer in LAYERS
        ]
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: (str(row["case_id"]), str(row["layer"])))
    source_authority.assert_unchanged()
    contract = dict(source_authority.role_contract(SEMANTIC_ROLE))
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
        "pilot_source_posture": {
            "caller_asserted_protected_holdout_excluded": pilot[
                "protected_holdout_excluded"],
            "expected_pass_recomputed": False,
            "mutation_derivation_recomputed": False,
            "source_fingerprint_recomputed": False,
            "source_exclusion_replayed": False,
        },
        "pilot_cases_sha256": pilot["cases_sha256"],
        "endpoint": endpoint,
        "model_name": model_name,
        "production_prompt_text_and_shape_contract": contract,
        "deployment_bindings": bindings,
        "deployment_bindings_sha256": canonical_sha256(bindings),
        "requested_openai_semantics": semantics,
        "client_timeout_seconds": float(timeout),
        "workers": workers,
        "metrics": {
            **{layer: _layer_metrics(results, layer) for layer in LAYERS},
            "joint": _joint_metrics(cases, results),
        },
        "results_sha256": canonical_sha256(results),
        "results": results,
    }


def _sha256(value: Any, label: str) -> str:
    digest = _text(value, label)
    if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _validate_result(
    value: Any,
    *,
    case: Mapping[str, Any],
    layer: str,
    endpoint: str,
    model_name: str,
    request_semantics: Mapping[str, Any],
    source_authority: Any,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("diagnostic result must be an object")
    row = value
    base_keys = {
        "case_id", "pair_id", "family_name", "mutation", "layer",
        "expected_pass", "request", "request_sha256", "status",
        "request_url", "predicted_pass", "correct", "elapsed_seconds",
    }
    expected_identity = {
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "family_name": case["family_name"],
        "mutation": case["mutation"],
        "layer": layer,
        "expected_pass": case["expected_pass"],
    }
    for field, expected in expected_identity.items():
        if row.get(field) != expected:
            raise ValueError(f"diagnostic result {field} mismatch")
    if row.get("request_url") != endpoint.rstrip("/") + "/v1/chat/completions":
        raise ValueError("diagnostic result request URL mismatch")
    elapsed = row.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) \
            or not math.isfinite(float(elapsed)) or elapsed < 0:
        raise ValueError("diagnostic result elapsed_seconds is invalid")

    payload = row.get("request")
    if not isinstance(payload, Mapping):
        raise ValueError("diagnostic result request must be an object")
    expected_request_keys = {
        "model", "temperature", "seed", "top_p", "top_k", "max_tokens",
        "stop", "response_format", "reasoning_effort", "messages",
    }
    if set(payload) != expected_request_keys:
        raise ValueError("diagnostic result request keys are not exact")
    if payload.get("model") != model_name \
            or payload.get("temperature") != request_semantics.get("temperature") \
            or payload.get("seed") != request_semantics.get("seed") \
            or payload.get("top_p") != request_semantics.get("top_p") \
            or payload.get("top_k") != request_semantics.get("top_k") \
            or payload.get("max_tokens") != request_semantics.get(
                "max_output_tokens") \
            or payload.get("stop") != request_semantics.get("stop_sequences"):
        raise ValueError("diagnostic result request sampling mismatch")
    if payload.get("reasoning_effort") != request_semantics.get(
            "reasoning_effort"):
        raise ValueError("diagnostic result request reasoning effort mismatch")
    expected_response_format = {
        "type": request_semantics.get("response_format"),
    }
    if payload.get("response_format") != expected_response_format:
        raise ValueError("diagnostic result response schema mismatch")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) != 2 \
            or not isinstance(messages[0], Mapping) \
            or not isinstance(messages[1], Mapping) \
            or messages[0].get("role") != "system" \
            or messages[1].get("role") != "user" \
            or set(messages[0]) != {"role", "content"} \
            or set(messages[1]) != {"role", "content"} \
            or not isinstance(messages[0].get("content"), str) \
            or not isinstance(messages[1].get("content"), str):
        raise ValueError("diagnostic result messages are malformed")
    expected_system, expected_user = source_authority.render_bound_case_prompts(
        layer,
        instruction=str(case["instruction"]),
        response=str(case["response"]),
        thought=str(case.get("thought", "")),
        system_prompt=str(messages[0]["content"]),
    )
    if messages[0]["content"] != expected_system \
            or messages[1]["content"] != expected_user:
        raise ValueError("diagnostic result prompts do not match exact renderer")
    request_sha256 = _sha256(
        row.get("request_sha256"), "diagnostic result request digest")
    if request_sha256 != canonical_sha256(payload):
        raise ValueError("diagnostic result request digest mismatch")
    status = row.get("status")
    if status == "judged":
        allowed = base_keys | {
            "raw_output", "response_body_sha256", "finish_reason", "usage",
            "timings", "system_fingerprint", "response_body_base64",
            "response_body_bytes",
        }
        if set(row) != allowed:
            raise ValueError("judged diagnostic result keys are not exact")
        body = _response_bytes(row)
        decoded, _message, preserved_output, preserved_finish = (
            _decode_openai_response(layer, body))
        output = parse_layer_output(layer, row.get("raw_output"))
        if output != preserved_output:
            raise ValueError(
                "diagnostic raw output disagrees with preserved response body")
        if row.get("predicted_pass") is not output["passed"]:
            raise ValueError("diagnostic predicted verdict disagrees with raw output")
        if row.get("correct") is not (
                output["passed"] is case["expected_pass"]):
            raise ValueError("diagnostic correctness disagrees with raw output")
        if row.get("finish_reason") != preserved_finish:
            raise ValueError("diagnostic judged result did not finish with stop")
        for field in ("usage", "timings", "system_fingerprint"):
            if row.get(field) != decoded.get(field):
                raise ValueError(
                    f"diagnostic {field} disagrees with preserved response body")
    elif status == "transport_failure":
        allowed = base_keys | {"error_type", "error"}
        if set(row) != allowed:
            raise ValueError("transport-failure result keys are not exact")
        if row.get("predicted_pass") is not None or row.get("correct") is not False:
            raise ValueError("transport failure must fail closed")
        _text(row.get("error_type"), "transport failure error_type")
        _text(row.get("error"), "transport failure error")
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
            raise ValueError("output-failure raw evidence keys are not exact")
        if row.get("predicted_pass") is not None or row.get("correct") is not False:
            raise ValueError("output failure must fail closed")
        _text(row.get("error_type"), "output failure error_type")
        _text(row.get("error"), "output failure error")
        body = _response_bytes(row)
        try:
            _decode_openai_response(layer, body)
        except Exception as exc:  # noqa: BLE001 - replay exact failure posture.
            if row.get("error_type") != type(exc).__name__ \
                    or row.get("error") != str(exc):
                raise ValueError(
                    "diagnostic output failure disagrees with preserved response body")
        else:
            raise ValueError(
                "diagnostic output failure body now satisfies the output contract")
        expected_raw_evidence = _bounded_text(_best_effort_message_content(body))
        actual_raw_evidence = {
            key: row[key]
            for key in evidence_keys
        }
        if actual_raw_evidence != expected_raw_evidence:
            raise ValueError(
                "diagnostic raw-content evidence disagrees with response body")
        if "raw_content_sha256" in row:
            _sha256(row["raw_content_sha256"], "raw content digest")
            raw_bytes = row.get("raw_content_bytes")
            if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) \
                    or raw_bytes < 0:
                raise ValueError("raw content byte length is invalid")
            if not isinstance(row.get("raw_content_truncated"), bool) \
                    or not isinstance(row.get("raw_content"), str):
                raise ValueError("raw content evidence is malformed")
        else:
            _text(row.get("raw_content_type"), "raw content type")
    else:
        raise ValueError("diagnostic result status is invalid")
    return row


def validate_report(
    report_value: Any,
    pilot: Mapping[str, Any],
    *,
    source_authority: Any,
    pilot_file_sha256: str | None = None,
) -> Mapping[str, Any]:
    """Independently replay one persisted diagnostic report contract."""
    if not isinstance(report_value, Mapping):
        raise ValueError("diagnostic report must be an object")
    report = report_value
    expected_keys = {
        "schema", "non_authoritative", "authority_granted",
        "calibration_digest_eligible", "transport_profile",
        "production_transport_parity", "effective_request_attested",
        "deployment_attested", "runner_execution_attested",
        "pilot_source_posture", "pilot_cases_sha256", "endpoint", "model_name",
        "production_prompt_text_and_shape_contract", "deployment_bindings",
        "deployment_bindings_sha256", "requested_openai_semantics",
        "client_timeout_seconds", "workers", "metrics", "results_sha256",
        "results",
    }
    if pilot_file_sha256 is not None:
        expected_keys.add("pilot_file_sha256")
    if set(report) != expected_keys:
        raise ValueError("diagnostic report keys are not exact")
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
        raise ValueError("diagnostic report posture is invalid")
    cases = _validated_pilot_cases(pilot)
    if report.get("pilot_cases_sha256") != pilot.get("cases_sha256"):
        raise ValueError("diagnostic report pilot digest mismatch")
    expected_pilot_posture = {
        "caller_asserted_protected_holdout_excluded": pilot[
            "protected_holdout_excluded"],
        "expected_pass_recomputed": False,
        "mutation_derivation_recomputed": False,
        "source_fingerprint_recomputed": False,
        "source_exclusion_replayed": False,
    }
    if report.get("pilot_source_posture") != expected_pilot_posture:
        raise ValueError("diagnostic pilot source posture is invalid")
    if pilot_file_sha256 is not None:
        expected_pilot_digest = _sha256(
            pilot_file_sha256, "expected pilot file digest")
        if report.get("pilot_file_sha256") != expected_pilot_digest:
            raise ValueError("diagnostic report pilot file digest mismatch")
    endpoint = _text(report.get("endpoint"), "diagnostic endpoint")
    model_name = _text(report.get("model_name"), "diagnostic model name")
    workers = report.get("workers")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("diagnostic report workers is invalid")
    request_semantics = validate_request_semantics(
        report.get("requested_openai_semantics"),
        "diagnostic report requested OpenAI semantics")
    timeout = report.get("client_timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not math.isfinite(float(timeout)) or timeout <= 0:
        raise ValueError("diagnostic report client timeout is invalid")
    source_authority.assert_unchanged()
    if report.get("production_prompt_text_and_shape_contract") != dict(
            source_authority.role_contract(SEMANTIC_ROLE)):
        raise ValueError("diagnostic production prompt contract is stale")
    bindings = _validated_deployment_bindings(report.get("deployment_bindings"))
    if report.get("deployment_bindings_sha256") != canonical_sha256(bindings):
        raise ValueError("diagnostic deployment bindings digest mismatch")
    results = report.get("results")
    if not isinstance(results, list) or len(results) != len(cases) * len(LAYERS):
        raise ValueError("diagnostic report result count is invalid")
    if report.get("results_sha256") != canonical_sha256(results):
        raise ValueError("diagnostic report results digest mismatch")
    case_by_id = {str(case["case_id"]): case for case in cases}
    seen: set[tuple[str, str]] = set()
    validated_results: list[Mapping[str, Any]] = []
    for result in results:
        if not isinstance(result, Mapping):
            raise ValueError("diagnostic report result must be an object")
        case_id = str(result.get("case_id"))
        layer = str(result.get("layer"))
        if case_id not in case_by_id or layer not in LAYERS:
            raise ValueError("diagnostic result case or layer is unknown")
        identity = (case_id, layer)
        if identity in seen:
            raise ValueError("diagnostic report repeats a case layer")
        seen.add(identity)
        validated_results.append(_validate_result(
            result,
            case=case_by_id[case_id],
            layer=layer,
            endpoint=endpoint,
            model_name=model_name,
            request_semantics=request_semantics,
            source_authority=source_authority,
        ))
    expected_metrics = {
        **{
            layer: _layer_metrics(validated_results, layer)
            for layer in LAYERS
        },
        "joint": _joint_metrics(cases, validated_results),
    }
    if report.get("metrics") != expected_metrics:
        raise ValueError("diagnostic report metrics do not replay")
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
                    f"deployment binding changed during pilot: {label}") from exc
            if (
                _file_identity(descriptor_stat) != value["identity"]
                or _file_identity(path_stat) != value["identity"]
                or not stat.S_ISREG(descriptor_stat.st_mode)
                or descriptor_stat.st_nlink != 1
            ):
                raise ValueError(
                    f"deployment binding changed during pilot: {label}")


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
                raise ValueError(f"deployment binding path must be absolute: {label}")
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
                        f"deployment binding is not a direct singly linked file: {label}")
                digest = hashlib.sha256()
                offset = 0
                while offset < before.st_size:
                    chunk = os.pread(
                        descriptor, min(4 * 1024 * 1024, before.st_size - offset),
                        offset)
                    if not chunk:
                        raise ValueError(
                            f"deployment binding ended early: {label}")
                    digest.update(chunk)
                    offset += len(chunk)
                after = os.fstat(descriptor)
                path_after = os.lstat(path)
                if (
                    _file_identity(after) != identity
                    or _file_identity(path_after) != identity
                ):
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
        help="Sealed passing semantic/adversarial output-contract precheck",
    )
    parser.add_argument(
        "--thought-format-precheck",
        required=True,
        help="Companion sealed thought output-contract precheck",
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
    parser.add_argument("--max-output-tokens", type=int, default=1024)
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
            semantic_precheck_path,
            required_role=SEMANTIC_ROLE,
            endpoint=args.endpoint,
            model_name=args.model_name,
        )
        if bindings.manifest.get(
                "format_precheck_semantic") != validated_precheck:
            raise ValueError(
                "held semantic format precheck disagrees with validation")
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
    print(f"Semantic/adversarial diagnostic report saved to {output}")
    print(json.dumps(report["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
