#!/usr/bin/env python3
"""Independently replay a semantic/adversarial diagnostic report.

This script intentionally does not import the diagnostic runner or GEM's judge
authority implementation. It reconstructs the source contract, production
prompts, requests, response verdicts, failure evidence, and metrics with a
separate stdlib-only implementation. It can also rehash every deployment file
named by the report.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping, Sequence


PILOT_SCHEMA = "english-judge-diagnostic-pilot-v2"
LEGACY_PILOT_SCHEMA = "english-judge-diagnostic-pilot-v1"
REPORT_SCHEMA = "english-semantic-adversarial-diagnostic-report-v2"
REPLAY_SCHEMA = "english-semantic-adversarial-diagnostic-replay-v1"
SEMANTIC_ROLE = "semantic_adversarial"
LAYERS = ("semantic", "adversarial")
SEMANTIC_SOURCES = (
    "english_meaning_pipeline/src/config.py",
    "english_meaning_pipeline/src/verification/engine.py",
    "english_meaning_pipeline/src/verification/adversarial.py",
    "english_meaning_pipeline/src/verification/judge_local_checks.py",
    "english_meaning_pipeline/src/verification/judge_prompts.py",
    "english_meaning_pipeline/src/verification/prompt_safety.py",
    "english_meaning_pipeline/src/verification/authority_transport.py",
)
JUDGE_PROMPTS_SOURCE = \
    "english_meaning_pipeline/src/verification/judge_prompts.py"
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
CASE_KEYS = {
    "case_id", "pair_id", "expected_pass", "family_name", "mutation",
    "instruction", "response", "source_fingerprint", "oracle_kind",
}
MARKER_RE = re.compile(r"\[\[/?UNTRUSTED:([0-9a-f]{16})\]\]")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
BINDING_LABEL_RE = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")


def reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"judge JSON repeats key: {key}")
        value[key] = item
    return value


def reject_constant(value: str) -> Any:
    raise ValueError(f"judge JSON contains non-finite number: {value}")


def finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"judge JSON contains non-finite number: {value}")
    return parsed


def strict_loads(value: str | bytes) -> Any:
    return json.loads(
        value,
        object_pairs_hook=reject_pairs,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def sha256(value: Any, label: str) -> str:
    digest = text(value, label)
    if not SHA256_RE.fullmatch(digest):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
        value.st_size, value.st_mtime_ns, value.st_ctime_ns,
    )


def read_regular(path: Path) -> bytes:
    """Read one direct, singly linked file while rejecting identity drift."""
    if path.resolve(strict=False) != path:
        raise ValueError(f"path traverses a symlink: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"path is not a direct singly linked file: {path}")
        chunks: list[bytes] = []
        offset = 0
        while offset < before.st_size:
            chunk = os.pread(
                descriptor,
                min(4 * 1024 * 1024, before.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"file ended early: {path}")
            chunks.append(chunk)
            offset += len(chunk)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"file changed while held: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def hash_regular(path: Path) -> tuple[int, str]:
    """Hash one direct, singly linked file while rejecting identity drift."""
    if path.resolve(strict=False) != path:
        raise ValueError(f"path traverses a symlink: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"path is not a direct singly linked file: {path}")
        digest = hashlib.sha256()
        offset = 0
        while offset < before.st_size:
            chunk = os.pread(
                descriptor,
                min(4 * 1024 * 1024, before.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"file ended early: {path}")
            digest.update(chunk)
            offset += len(chunk)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"file changed while held: {path}")
        return before.st_size, digest.hexdigest()
    finally:
        os.close(descriptor)


def load_renderer(source: bytes) -> Mapping[str, Any]:
    namespace: dict[str, Any] = {
        "__name__": "independent_semantic_judge_renderer",
        "__file__": f"<held:{JUDGE_PROMPTS_SOURCE}>",
        "__package__": None,
    }
    exec(compile(
        source,
        f"<held:{JUDGE_PROMPTS_SOURCE}>",
        "exec",
        dont_inherit=True,
    ), namespace)
    if not callable(namespace.get("render_layer_prompts")):
        raise ValueError("held semantic/adversarial renderer is unavailable")
    return namespace


def semantic_source_contract(
    source_bytes: Mapping[str, bytes],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    sources = [
        {
            "path": relative,
            "sha256": hashlib.sha256(source_bytes[relative]).hexdigest(),
        }
        for relative in SEMANTIC_SOURCES
    ]
    renderer_sha256 = canonical_sha256({
        "profile": "english-judge-renderer-source-v1",
        "role": SEMANTIC_ROLE,
        "sources": sources,
    })
    prompt_sha256 = canonical_sha256({
        "profile": "english-judge-prompt-contract-v1",
        "role": SEMANTIC_ROLE,
        "layers": list(LAYERS),
        "renderer_sha256": renderer_sha256,
        "request_payload_keys": [
            "json", "prompt", "system", "temperature", "timeoutMs"],
    })
    response_schema = {
        "schema_version": 1,
        "layers": {
            "semantic": {
                "passed": "boolean",
                "errors": "array[string]",
            },
            "adversarial": {
                "indictment": "string",
                "defense": "string",
                "passed": "boolean",
                "reasoning": "string",
            },
        },
    }
    return ({
        "renderer": "english-judge-renderer-v1",
        "renderer_sha256": renderer_sha256,
        "prompt_sha256": prompt_sha256,
        "response_schema_sha256": canonical_sha256(response_schema),
    }, sources)


def validate_pilot(pilot: Any) -> list[Mapping[str, Any]]:
    if not isinstance(pilot, Mapping):
        raise ValueError("semantic/adversarial pilot must be an object")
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
        raise ValueError("semantic/adversarial pilot schema is invalid")
    if set(pilot) not in allowed_key_sets \
            or pilot.get("non_authoritative") is not True \
            or pilot.get("protected_holdout_excluded") is not True:
        raise ValueError("semantic/adversarial pilot posture is invalid")
    cases_value = pilot.get("cases")
    if not isinstance(cases_value, list) or not cases_value \
            or pilot.get("cases_sha256") != canonical_sha256(cases_value):
        raise ValueError("semantic/adversarial pilot cases digest mismatch")
    seen: set[str] = set()
    cases: list[Mapping[str, Any]] = []
    for index, case in enumerate(cases_value):
        if not isinstance(case, Mapping) or set(case) != CASE_KEYS:
            raise ValueError(f"semantic/adversarial pilot case {index} keys are not exact")
        case_id = text(
            case.get("case_id"),
            f"semantic/adversarial pilot case {index} case_id",
        )
        if case_id in seen:
            raise ValueError("semantic/adversarial pilot case IDs repeat")
        seen.add(case_id)
        for field in (
            "pair_id", "family_name", "mutation", "instruction", "response",
            "oracle_kind",
        ):
            text(case.get(field), f"semantic/adversarial case {case_id} {field}")
        sha256(
            case.get("source_fingerprint"),
            f"semantic/adversarial case {case_id} source fingerprint",
        )
        if not isinstance(case.get("expected_pass"), bool):
            raise ValueError("semantic/adversarial pilot labels must be booleans")
        cases.append(case)

    pairs: dict[str, list[Mapping[str, Any]]] = {}
    for case in cases:
        pairs.setdefault(str(case["pair_id"]), []).append(case)
    valid_response_source = pilot.get(
        "valid_response_source", "candidate_response")
    if valid_response_source not in {
            "candidate_response", "candidate_thought",
            "family_natural_response"}:
        raise ValueError("semantic/adversarial pilot valid-response source is invalid")
    negative_mutation = (
        "natural_answer_polarity_flip"
        if schema == PILOT_SCHEMA
        and valid_response_source == "family_natural_response"
        else "oracle_boolean_polarity_flip"
    )
    for pair_id, rows in pairs.items():
        if len(rows) != 2 \
                or {row["expected_pass"] for row in rows} != {False, True} \
                or len({row["instruction"] for row in rows}) != 1 \
                or len({row["family_name"] for row in rows}) != 1 \
                or len({row["source_fingerprint"] for row in rows}) != 1 \
                or {row["mutation"] for row in rows} != {
                    "none", negative_mutation}:
            raise ValueError(
                f"semantic/adversarial pilot pair is invalid: {pair_id}")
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
        raise ValueError("semantic/adversarial pilot summary does not replay")
    return cases


def validate_request_semantics(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "reasoning_effort", "temperature", "seed", "top_p", "top_k",
        "max_output_tokens", "stop_sequences", "response_format",
    }:
        raise ValueError("semantic/adversarial request semantics are malformed")
    if value.get("reasoning_effort") not in {"none", "low", "medium", "high"}:
        raise ValueError("semantic/adversarial reasoning effort is invalid")
    temperature = value.get("temperature")
    if isinstance(temperature, bool) \
            or not isinstance(temperature, (int, float)) \
            or not math.isfinite(float(temperature)) \
            or float(temperature) != 0.0:
        raise ValueError("semantic/adversarial request temperature is invalid")
    seed = value.get("seed")
    top_k = value.get("top_k")
    output_cap = value.get("max_output_tokens")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 \
            or isinstance(top_k, bool) or not isinstance(top_k, int) \
            or top_k < 0 \
            or isinstance(output_cap, bool) or not isinstance(output_cap, int) \
            or not 1 <= output_cap <= 1_000_000:
        raise ValueError("semantic/adversarial integer sampling fields are invalid")
    top_p = value.get("top_p")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) \
            or not math.isfinite(float(top_p)) \
            or not 0.0 < float(top_p) <= 1.0:
        raise ValueError("semantic/adversarial request top_p is invalid")
    stops = value.get("stop_sequences")
    if not isinstance(stops, list) or len(stops) != len(set(stops)) \
            or any(not isinstance(stop, str) or not stop for stop in stops):
        raise ValueError("semantic/adversarial stop sequences are invalid")
    if value.get("response_format") != "json_object":
        raise ValueError("semantic/adversarial response format is invalid")
    return value


def validate_output(layer: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{layer} judge output must be an object")
    expected = (
        {"passed", "errors"}
        if layer == "semantic"
        else {"indictment", "defense", "passed", "reasoning"}
    )
    if set(value) != expected:
        raise ValueError(f"{layer} judge output schema mismatch")
    if not isinstance(value.get("passed"), bool):
        raise ValueError(f"{layer} judge passed verdict must be boolean")
    if layer == "semantic":
        errors = value.get("errors")
        if not isinstance(errors, list) \
                or any(not isinstance(error, str) for error in errors):
            raise ValueError("semantic judge errors must be an array of strings")
    else:
        for field in ("indictment", "defense", "reasoning"):
            if not isinstance(value.get(field), str):
                raise ValueError(f"adversarial judge {field} must be text")
    return value


def parse_message(layer: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) \
            or not isinstance(value.get("content"), str):
        raise ValueError(f"{layer} judge message content must be text")
    try:
        parsed = strict_loads(value["content"])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{layer} judge content is not JSON") from exc
    return validate_output(layer, parsed)


def decode_response(
    layer: str, body: bytes,
) -> tuple[Mapping[str, Any], Mapping[str, Any], str]:
    decoded = strict_loads(body)
    if not isinstance(decoded, Mapping):
        raise ValueError(f"{layer} judge response must be an object")
    choices = decoded.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], Mapping):
        raise ValueError(f"{layer} judge response choices are malformed")
    choice = choices[0]
    output = parse_message(layer, choice.get("message"))
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        raise ValueError(f"{layer} judge finish_reason is {finish_reason!r}")
    return decoded, output, str(finish_reason)


def best_effort_content(body: bytes) -> Any:
    try:
        decoded = strict_loads(body)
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


def bounded_text(value: Any, limit: int = 4096) -> dict[str, Any]:
    if not isinstance(value, str):
        return {"raw_content_type": type(value).__name__}
    encoded = value.encode("utf-8")
    return {
        "raw_content_sha256": hashlib.sha256(encoded).hexdigest(),
        "raw_content_bytes": len(encoded),
        "raw_content_truncated": len(encoded) > limit,
        "raw_content": encoded[:limit].decode("utf-8", errors="replace"),
    }


def response_bytes(row: Mapping[str, Any]) -> bytes:
    encoded = row.get("response_body_base64")
    if not isinstance(encoded, str):
        raise ValueError("semantic/adversarial response body is not base64 text")
    try:
        body = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValueError(
            "semantic/adversarial response body base64 is invalid") from exc
    byte_count = row.get("response_body_bytes")
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) \
            or len(body) != byte_count \
            or hashlib.sha256(body).hexdigest() != row.get(
                "response_body_sha256"):
        raise ValueError("semantic/adversarial response body binding mismatch")
    return body


def layer_metrics(
    results: Sequence[Mapping[str, Any]], layer: str,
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


def joint_metrics(
    cases: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    by_identity = {
        (str(row["case_id"]), str(row["layer"])): row
        for row in results
    }
    fully_judged = 0
    fully_correct = 0
    false_accepts = 0
    false_rejects = 0
    infrastructure = 0
    for case in cases:
        rows = [
            by_identity[(str(case["case_id"]), layer)]
            for layer in LAYERS
        ]
        if any(row["status"] != "judged" for row in rows):
            infrastructure += 1
            continue
        fully_judged += 1
        if all(row["correct"] is True for row in rows):
            fully_correct += 1
        if case["expected_pass"] is False \
                and all(row["predicted_pass"] is True for row in rows):
            false_accepts += 1
        if case["expected_pass"] is True \
                and any(row["predicted_pass"] is False for row in rows):
            false_rejects += 1
    return {
        "case_count": len(cases),
        "fully_judged_count": fully_judged,
        "fully_correct_count": fully_correct,
        "joint_false_accept_count": false_accepts,
        "joint_false_reject_count": false_rejects,
        "infrastructure_failure_count": infrastructure,
    }


def validate_bindings(
    value: Any, *, check_files: bool,
) -> tuple[dict[str, Mapping[str, Any]], list[dict[str, Any]]]:
    if not isinstance(value, Mapping):
        raise ValueError("semantic/adversarial deployment bindings are malformed")
    bindings = dict(value)
    labels = set(bindings)
    singular_missing = sorted(REQUIRED_DEPLOYMENT_BINDINGS - labels)
    pair_missing = sorted(ROLE_PAIR_REQUIRED_DEPLOYMENT_BINDINGS - labels)
    if singular_missing and pair_missing:
        raise ValueError(
            "semantic/adversarial deployment bindings are incomplete: "
            f"singular={singular_missing}, role_pair={pair_missing}")
    observations: list[dict[str, Any]] = []
    for label, binding in sorted(bindings.items()):
        if not isinstance(label, str) or not BINDING_LABEL_RE.fullmatch(label) \
                or not isinstance(binding, Mapping) \
                or set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError(f"deployment binding is malformed: {label}")
        path = Path(text(binding.get("path"), f"binding {label} path"))
        if not path.is_absolute():
            raise ValueError(f"deployment binding path is relative: {label}")
        byte_count = binding.get("bytes")
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) \
                or byte_count < 0:
            raise ValueError(f"deployment binding size is invalid: {label}")
        digest = sha256(binding.get("sha256"), f"binding {label} digest")
        if check_files:
            observed_bytes, observed_digest = hash_regular(path)
            if observed_bytes != byte_count or observed_digest != digest:
                raise ValueError(f"deployment binding bytes changed: {label}")
            observations.append({
                "label": label,
                "path": str(path),
                "bytes": observed_bytes,
                "sha256": observed_digest,
            })
    return ({
        str(label): dict(binding)
        for label, binding in sorted(bindings.items())
    }, observations)


def _validate_result(
    row: Any,
    *,
    case: Mapping[str, Any],
    layer: str,
    endpoint: str,
    model_name: str,
    semantics: Mapping[str, Any],
    renderer: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError("semantic/adversarial result is not an object")
    base_keys = {
        "case_id", "pair_id", "family_name", "mutation", "layer",
        "expected_pass", "request", "request_sha256", "status",
        "request_url", "predicted_pass", "correct", "elapsed_seconds",
    }
    for field in (
        "case_id", "pair_id", "family_name", "mutation", "expected_pass",
    ):
        if row.get(field) != case.get(field):
            raise ValueError(f"semantic/adversarial result identity mismatch: {field}")
    if row.get("layer") != layer:
        raise ValueError("semantic/adversarial result layer mismatch")
    if row.get("request_url") != endpoint.rstrip("/") + "/v1/chat/completions":
        raise ValueError("semantic/adversarial result request URL mismatch")
    elapsed = row.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) \
            or not math.isfinite(float(elapsed)) or elapsed < 0:
        raise ValueError("semantic/adversarial elapsed time is invalid")

    payload = row.get("request")
    if not isinstance(payload, Mapping) or set(payload) != {
        "model", "temperature", "seed", "top_p", "top_k", "max_tokens",
        "stop", "response_format", "reasoning_effort", "messages",
    } or row.get("request_sha256") != canonical_sha256(payload):
        raise ValueError("semantic/adversarial request binding is invalid")
    field_map = {
        "temperature": "temperature",
        "seed": "seed",
        "top_p": "top_p",
        "top_k": "top_k",
        "max_tokens": "max_output_tokens",
        "stop": "stop_sequences",
        "reasoning_effort": "reasoning_effort",
    }
    if payload.get("model") != model_name or any(
            payload.get(target) != semantics.get(source)
            for target, source in field_map.items()) \
            or payload.get("response_format") != {
                "type": semantics["response_format"]}:
        raise ValueError("semantic/adversarial request sampling mismatch")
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
        raise ValueError("semantic/adversarial request messages are malformed")
    system = str(messages[0]["content"])
    user = str(messages[1]["content"])
    markers = MARKER_RE.findall(system)
    if len(markers) != 2 or markers[0] != markers[1]:
        raise ValueError("semantic/adversarial request marker pair is malformed")
    expected = renderer["render_layer_prompts"](
        layer,
        str(case["instruction"]),
        str(case["response"]),
        "",
        marker=markers[0],
    )
    if not isinstance(expected, tuple) or len(expected) != 2 \
            or (system, user) != (str(expected[0]), str(expected[1])):
        raise ValueError("semantic/adversarial prompt reconstruction mismatch")

    status = row.get("status")
    if status == "judged":
        if set(row) != base_keys | {
            "raw_output", "response_body_sha256", "response_body_base64",
            "response_body_bytes", "finish_reason", "usage", "timings",
            "system_fingerprint",
        }:
            raise ValueError("judged semantic/adversarial result keys are not exact")
        body = response_bytes(row)
        outer, preserved_output, finish_reason = decode_response(layer, body)
        raw_output = validate_output(layer, row.get("raw_output"))
        if dict(raw_output) != dict(preserved_output):
            raise ValueError("semantic/adversarial response output mismatch")
        predicted = preserved_output["passed"]
        if row.get("predicted_pass") is not predicted \
                or row.get("correct") is not (
                    predicted is case["expected_pass"]):
            raise ValueError("semantic/adversarial verdict accounting mismatch")
        if row.get("finish_reason") != finish_reason:
            raise ValueError("semantic/adversarial finish reason mismatch")
        for field in ("usage", "timings", "system_fingerprint"):
            if row.get(field) != outer.get(field):
                raise ValueError(
                    f"semantic/adversarial response metadata mismatch: {field}")
    elif status == "transport_failure":
        if set(row) != base_keys | {"error_type", "error"}:
            raise ValueError(
                "transport-failure semantic/adversarial keys are not exact")
        if row.get("predicted_pass") is not None \
                or row.get("correct") is not False:
            raise ValueError("semantic/adversarial transport failure did not fail closed")
        text(row.get("error_type"), "semantic/adversarial transport error type")
        text(row.get("error"), "semantic/adversarial transport error")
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
                "output-failure semantic/adversarial keys are not exact")
        if row.get("predicted_pass") is not None \
                or row.get("correct") is not False:
            raise ValueError("semantic/adversarial output failure did not fail closed")
        body = response_bytes(row)
        try:
            decode_response(layer, body)
        except Exception as exc:  # noqa: BLE001 - invalidity is the evidence.
            if row.get("error_type") != type(exc).__name__ \
                    or row.get("error") != str(exc):
                raise ValueError(
                    "semantic/adversarial output failure does not replay")
        else:
            raise ValueError(
                "semantic/adversarial output-failure body is now valid")
        expected_evidence = bounded_text(best_effort_content(body))
        if {key: row[key] for key in evidence_keys} != expected_evidence:
            raise ValueError("semantic/adversarial raw-content evidence mismatch")
        text(row.get("error_type"), "semantic/adversarial output error type")
        text(row.get("error"), "semantic/adversarial output error")
    else:
        raise ValueError("semantic/adversarial result status is invalid")
    return row


def failure_classification(
    cases: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    failures: dict[str, list[str]] = {
        "semantic_false_accept_case_ids": [],
        "semantic_false_reject_case_ids": [],
        "semantic_output_failure_case_ids": [],
        "semantic_transport_failure_case_ids": [],
        "adversarial_false_accept_case_ids": [],
        "adversarial_false_reject_case_ids": [],
        "adversarial_output_failure_case_ids": [],
        "adversarial_transport_failure_case_ids": [],
        "joint_infrastructure_failure_case_ids": [],
    }
    by_identity = {
        (str(row["case_id"]), str(row["layer"])): row
        for row in results
    }
    for row in results:
        layer = str(row["layer"])
        status = str(row["status"])
        case_id = str(row["case_id"])
        if status == "judged" and row["correct"] is False:
            direction = (
                "false_accept"
                if row["expected_pass"] is False
                else "false_reject"
            )
            failures[f"{layer}_{direction}_case_ids"].append(case_id)
        elif status in {"output_failure", "transport_failure"}:
            failures[f"{layer}_{status}_case_ids"].append(case_id)
    for case in cases:
        case_id = str(case["case_id"])
        if any(
            by_identity[(case_id, layer)]["status"] != "judged"
            for layer in LAYERS
        ):
            failures["joint_infrastructure_failure_case_ids"].append(case_id)
    return failures


def replay(
    report_path: Path,
    pilot_path: Path,
    source_root: Path,
    *,
    check_binding_files: bool,
) -> dict[str, Any]:
    report_bytes = read_regular(report_path)
    pilot_bytes = read_regular(pilot_path)
    report = strict_loads(report_bytes)
    pilot = strict_loads(pilot_bytes)
    cases = validate_pilot(pilot)
    if not isinstance(report, Mapping):
        raise ValueError("semantic/adversarial report must be an object")
    expected_report_keys = {
        "schema", "non_authoritative", "authority_granted",
        "calibration_digest_eligible", "transport_profile",
        "production_transport_parity", "effective_request_attested",
        "deployment_attested", "runner_execution_attested",
        "pilot_source_posture", "pilot_cases_sha256", "pilot_file_sha256",
        "endpoint", "model_name", "production_prompt_text_and_shape_contract",
        "deployment_bindings", "deployment_bindings_sha256",
        "requested_openai_semantics", "client_timeout_seconds", "workers",
        "metrics", "results_sha256", "results",
    }
    if set(report) != expected_report_keys \
            or report.get("schema") != REPORT_SCHEMA:
        raise ValueError("semantic/adversarial report keys or schema are invalid")
    for field, expected in (
        ("non_authoritative", True),
        ("authority_granted", False),
        ("calibration_digest_eligible", False),
        ("production_transport_parity", False),
        ("effective_request_attested", False),
        ("deployment_attested", False),
        ("runner_execution_attested", False),
    ):
        if report.get(field) is not expected:
            raise ValueError(
                f"semantic/adversarial report posture mismatch: {field}")
    if report.get("transport_profile") != "openai-compatible-diagnostic-v1":
        raise ValueError("semantic/adversarial transport profile is invalid")
    expected_posture = {
        "caller_asserted_protected_holdout_excluded": pilot[
            "protected_holdout_excluded"],
        "expected_pass_recomputed": False,
        "mutation_derivation_recomputed": False,
        "source_fingerprint_recomputed": False,
        "source_exclusion_replayed": False,
    }
    if report.get("pilot_source_posture") != expected_posture:
        raise ValueError("semantic/adversarial pilot source posture is invalid")
    pilot_digest = hashlib.sha256(pilot_bytes).hexdigest()
    if report.get("pilot_file_sha256") != pilot_digest \
            or report.get("pilot_cases_sha256") != pilot.get("cases_sha256"):
        raise ValueError("semantic/adversarial report pilot binding mismatch")

    source_root = source_root.resolve()
    source_bytes = {
        relative: read_regular(source_root / relative)
        for relative in SEMANTIC_SOURCES
    }
    contract, source_manifest = semantic_source_contract(source_bytes)
    if report.get("production_prompt_text_and_shape_contract") != contract:
        raise ValueError("semantic/adversarial production source contract mismatch")
    renderer = load_renderer(source_bytes[JUDGE_PROMPTS_SOURCE])

    bindings, binding_observations = validate_bindings(
        report.get("deployment_bindings"),
        check_files=check_binding_files,
    )
    bindings_digest = canonical_sha256(bindings)
    if report.get("deployment_bindings_sha256") != bindings_digest:
        raise ValueError("semantic/adversarial deployment bindings digest mismatch")
    semantics = validate_request_semantics(
        report.get("requested_openai_semantics"))
    endpoint = text(report.get("endpoint"), "semantic/adversarial endpoint")
    model_name = text(report.get("model_name"), "semantic/adversarial model")
    timeout = report.get("client_timeout_seconds")
    workers = report.get("workers")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not math.isfinite(float(timeout)) or timeout <= 0 \
            or isinstance(workers, bool) or not isinstance(workers, int) \
            or workers < 1:
        raise ValueError("semantic/adversarial runtime configuration is invalid")

    results = report.get("results")
    if not isinstance(results, list) or len(results) != len(cases) * len(LAYERS) \
            or report.get("results_sha256") != canonical_sha256(results):
        raise ValueError("semantic/adversarial report results binding is invalid")
    expected_order = sorted(
        (str(case["case_id"]), layer)
        for case in cases
        for layer in LAYERS
    )
    observed_order = [
        (str(row.get("case_id")), str(row.get("layer")))
        for row in results
        if isinstance(row, Mapping)
    ]
    if observed_order != expected_order \
            or len(observed_order) != len(results) \
            or len(set(observed_order)) != len(results):
        raise ValueError("semantic/adversarial result identities or ordering mismatch")
    case_by_id = {str(case["case_id"]): case for case in cases}
    validated = [
        _validate_result(
            row,
            case=case_by_id[str(row["case_id"])],
            layer=str(row["layer"]),
            endpoint=endpoint,
            model_name=model_name,
            semantics=semantics,
            renderer=renderer,
        )
        for row in results
    ]
    replayed_metrics = {
        **{layer: layer_metrics(validated, layer) for layer in LAYERS},
        "joint": joint_metrics(cases, validated),
    }
    if report.get("metrics") != replayed_metrics:
        raise ValueError("semantic/adversarial report metrics mismatch")
    failures = failure_classification(cases, validated)

    final_inputs = (
        (
            report_path,
            len(report_bytes),
            hashlib.sha256(report_bytes).hexdigest(),
        ),
        (pilot_path, len(pilot_bytes), pilot_digest),
        *(
            (
                source_root / relative,
                len(source_bytes[relative]),
                hashlib.sha256(source_bytes[relative]).hexdigest(),
            )
            for relative in SEMANTIC_SOURCES
        ),
    )
    for path, expected_size, expected_digest in final_inputs:
        final_size, final_digest = hash_regular(path)
        if final_size != expected_size or final_digest != expected_digest:
            raise ValueError(
                f"semantic/adversarial replay input changed: {path}")
    return {
        "schema": REPLAY_SCHEMA,
        "replay_passed": True,
        "replayed_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "report_bytes": len(report_bytes),
        "report_file_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "pilot_file_sha256": pilot_digest,
        "pilot_cases_sha256": canonical_sha256(cases),
        "source_files": source_manifest,
        "source_contract": contract,
        "source_contract_sha256": canonical_sha256(contract),
        "deployment_binding_count": len(bindings),
        "deployment_bindings_sha256": bindings_digest,
        "deployment_binding_files_verified": check_binding_files,
        "deployment_binding_observations": binding_observations,
        "result_count": len(validated),
        "results_sha256": canonical_sha256(validated),
        "metrics": replayed_metrics,
        "failure_classification": failures,
        "authority_granted": False,
        "calibration_digest_eligible": False,
    }


def publish_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL \
        | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o444)
    try:
        body = json.dumps(
            value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-binding-files", action="store_true")
    args = parser.parse_args()
    result = replay(
        args.report.resolve(),
        args.pilot.resolve(),
        args.source_root.resolve(),
        check_binding_files=args.verify_binding_files,
    )
    publish_exclusive(args.output.resolve(), result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
