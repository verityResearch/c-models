#!/usr/bin/env python3
"""Independently replay a thought-v2 diagnostic report from preserved bytes.

This script intentionally does not import the diagnostic runner or GEM's judge
authority implementation. It reconstructs the current thought source contract,
production prompts, requests, response verdicts, and metrics with a separate
stdlib-only implementation. It can also rehash every reported deployment file.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping, Sequence


PILOT_SCHEMA = "english-thought-judge-diagnostic-pilot-v2"
REPORT_SCHEMA = "english-thought-judge-native-diagnostic-report-v2"
REPLAY_SCHEMA = "english-thought-judge-diagnostic-replay-v1"
THOUGHT_ROLE = "thought"
THOUGHT_SOURCES = (
    "english_meaning_pipeline/src/config.py",
    "english_meaning_pipeline/src/verification/engine.py",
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
MARKER_RE = re.compile(r"\[\[/?UNTRUSTED:([0-9a-f]{16})\]\]")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
CASE_KEYS = {
    "triplet_id", "source_fingerprint", "family_name", "instruction",
    "response", "case_id", "thought", "mutation", "expected_derives",
    "expected_rule_used",
}


def reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON value: {value}")


def finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON value: {value}")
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


def read_regular(path: Path) -> bytes:
    if path.resolve(strict=False) != path:
        raise ValueError(f"path traverses a symlink: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        path_before = os.lstat(path)
        identity = (
            before.st_dev, before.st_ino, before.st_mode, before.st_nlink,
            before.st_size, before.st_mtime_ns, before.st_ctime_ns,
        )
        path_identity = (
            path_before.st_dev, path_before.st_ino, path_before.st_mode,
            path_before.st_nlink, path_before.st_size,
            path_before.st_mtime_ns, path_before.st_ctime_ns,
        )
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or path_identity != identity:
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
        after = os.fstat(descriptor)
        path_after = os.lstat(path)
        after_identity = (
            after.st_dev, after.st_ino, after.st_mode, after.st_nlink,
            after.st_size, after.st_mtime_ns, after.st_ctime_ns,
        )
        path_after_identity = (
            path_after.st_dev, path_after.st_ino, path_after.st_mode,
            path_after.st_nlink, path_after.st_size,
            path_after.st_mtime_ns, path_after.st_ctime_ns,
        )
        if after_identity != identity or path_after_identity != identity:
            raise ValueError(f"file changed while held: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def hash_regular(path: Path) -> tuple[int, str]:
    """Hash a direct singly linked file without retaining its contents."""
    if path.resolve(strict=False) != path:
        raise ValueError(f"path traverses a symlink: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        path_before = os.lstat(path)
        identity = (
            before.st_dev, before.st_ino, before.st_mode, before.st_nlink,
            before.st_size, before.st_mtime_ns, before.st_ctime_ns,
        )
        path_identity = (
            path_before.st_dev, path_before.st_ino, path_before.st_mode,
            path_before.st_nlink, path_before.st_size,
            path_before.st_mtime_ns, path_before.st_ctime_ns,
        )
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or path_identity != identity:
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
        after = os.fstat(descriptor)
        path_after = os.lstat(path)
        after_identity = (
            after.st_dev, after.st_ino, after.st_mode, after.st_nlink,
            after.st_size, after.st_mtime_ns, after.st_ctime_ns,
        )
        path_after_identity = (
            path_after.st_dev, path_after.st_ino, path_after.st_mode,
            path_after.st_nlink, path_after.st_size,
            path_after.st_mtime_ns, path_after.st_ctime_ns,
        )
        if after_identity != identity or path_after_identity != identity:
            raise ValueError(f"file changed while held: {path}")
        return before.st_size, digest.hexdigest()
    finally:
        os.close(descriptor)


def load_renderer(source: bytes) -> Mapping[str, Any]:
    namespace: dict[str, Any] = {
        "__name__": "independent_thought_judge_renderer",
        "__file__": f"<held:{JUDGE_PROMPTS_SOURCE}>",
        "__package__": None,
    }
    exec(compile(
        source,
        f"<held:{JUDGE_PROMPTS_SOURCE}>",
        "exec",
        dont_inherit=True,
    ), namespace)
    if not callable(namespace.get("thought_judge_prompts")):
        raise ValueError("held thought renderer is unavailable")
    return namespace


def thought_source_contract(
    source_bytes: Mapping[str, bytes],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    sources = [
        {"path": relative, "sha256": hashlib.sha256(
            source_bytes[relative]).hexdigest()}
        for relative in THOUGHT_SOURCES
    ]
    renderer_sha256 = canonical_sha256({
        "profile": "english-judge-renderer-source-v1",
        "role": THOUGHT_ROLE,
        "sources": sources,
    })
    prompt_sha256 = canonical_sha256({
        "profile": "english-judge-prompt-contract-v1",
        "role": THOUGHT_ROLE,
        "layers": ["thought"],
        "renderer_sha256": renderer_sha256,
        "request_payload_keys": [
            "json", "prompt", "system", "temperature", "timeoutMs"],
    })
    response_schema = {
        "schema_version": 1,
        "layers": {
            "thought": {
                "derives": "boolean",
                "rule_used": "boolean",
                "errors": "array[string]",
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
        raise ValueError("thought pilot must be an object")
    expected_keys = {
        "schema", "non_authoritative", "semantic_pilot_schema",
        "semantic_pilot_cases_sha256", "derivation_negative_mutations",
        "rule_negative_mutations", "source_count", "case_count",
        "family_count", "cases_sha256", "cases",
    }
    if set(pilot) != expected_keys or pilot.get("schema") != PILOT_SCHEMA \
            or pilot.get("non_authoritative") is not True:
        raise ValueError("thought pilot contract is invalid")
    if pilot.get("semantic_pilot_schema") not in {
            "english-judge-diagnostic-pilot-v1",
            "english-judge-diagnostic-pilot-v2",
            }:
        raise ValueError("thought pilot semantic source schema is invalid")
    if pilot.get("derivation_negative_mutations") != list(
            DERIVATION_NEGATIVE_MUTATIONS) \
            or pilot.get("rule_negative_mutations") != list(
                RULE_NEGATIVE_MUTATIONS):
        raise ValueError("thought pilot mutation catalog is invalid")
    sha256(
        pilot.get("semantic_pilot_cases_sha256"),
        "semantic pilot cases digest")
    cases = pilot.get("cases")
    if not isinstance(cases, list) or not cases \
            or pilot.get("cases_sha256") != canonical_sha256(cases):
        raise ValueError("thought pilot cases digest mismatch")
    seen: set[str] = set()
    triplets: dict[str, list[Mapping[str, Any]]] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping) or set(case) != CASE_KEYS:
            raise ValueError(f"thought pilot case {index} keys are not exact")
        for field in (
            "triplet_id", "family_name", "instruction", "response",
            "case_id", "thought", "mutation",
        ):
            text(case.get(field), f"thought pilot case {index} {field}")
        sha256(
            case.get("source_fingerprint"),
            f"thought pilot case {index} source fingerprint")
        if not isinstance(case.get("expected_derives"), bool) \
                or not isinstance(case.get("expected_rule_used"), bool):
            raise ValueError("thought pilot labels must be booleans")
        case_id = str(case["case_id"])
        if case_id in seen:
            raise ValueError("thought pilot case IDs repeat")
        seen.add(case_id)
        triplets.setdefault(str(case["triplet_id"]), []).append(case)
    seen_sources: set[str] = set()
    derivation_mutations: Counter[str] = Counter()
    rule_mutations: Counter[str] = Counter()
    for triplet_id, rows in triplets.items():
        labels = {
            (
                str(row["mutation"]), row["expected_derives"],
                row["expected_rule_used"],
            )
            for row in rows
        }
        if len(rows) != 3 \
                or len({row["family_name"] for row in rows}) != 1 \
                or len({row["instruction"] for row in rows}) != 1 \
                or len({row["response"] for row in rows}) != 1 \
                or len({row["source_fingerprint"] for row in rows}) != 1 \
                or ("none", True, True) not in labels \
                or not any(
                    mutation in DERIVATION_NEGATIVE_MUTATIONS
                    and derives is False and rule_used is True
                    for mutation, derives, rule_used in labels) \
                or not any(
                    mutation in RULE_NEGATIVE_MUTATIONS
                    and derives is True and rule_used is False
                    for mutation, derives, rule_used in labels):
            raise ValueError(f"thought pilot triplet is invalid: {triplet_id}")
        source = str(rows[0]["source_fingerprint"])
        if source in seen_sources:
            raise ValueError("thought pilot source repeats across triplets")
        seen_sources.add(source)
        derivation_mutations.update(
            mutation for mutation, derives, rule_used in labels
            if derives is False and rule_used is True)
        rule_mutations.update(
            mutation for mutation, derives, rule_used in labels
            if derives is True and rule_used is False)
    catalog_size = len(DERIVATION_NEGATIVE_MUTATIONS)
    if len(triplets) < catalog_size or len(triplets) % catalog_size != 0:
        raise ValueError("thought pilot mutation catalogs are not balanced")
    expected_per_mutation = len(triplets) // catalog_size
    if derivation_mutations != Counter({
            mutation: expected_per_mutation
            for mutation in DERIVATION_NEGATIVE_MUTATIONS}) \
            or rule_mutations != Counter({
                mutation: expected_per_mutation
                for mutation in RULE_NEGATIVE_MUTATIONS}):
        raise ValueError("thought pilot mutation catalogs are not balanced")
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
        raise ValueError("thought pilot summary does not replay")
    return cases


def validate_request_semantics(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "reasoning_effort", "temperature", "seed", "top_p", "top_k",
        "max_output_tokens", "stop_sequences", "response_format",
    }:
        raise ValueError("request semantics are malformed")
    if value.get("reasoning_effort") not in {"none", "low", "medium", "high"}:
        raise ValueError("request reasoning effort is invalid")
    temperature = value.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) \
            or not math.isfinite(float(temperature)) \
            or float(temperature) != 0.0:
        raise ValueError("request temperature is invalid")
    seed = value.get("seed")
    top_k = value.get("top_k")
    output_cap = value.get("max_output_tokens")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 \
            or isinstance(top_k, bool) or not isinstance(top_k, int) \
            or top_k < 0 \
            or isinstance(output_cap, bool) or not isinstance(output_cap, int) \
            or not 1 <= output_cap <= 1_000_000:
        raise ValueError("request integer sampling fields are invalid")
    top_p = value.get("top_p")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) \
            or not math.isfinite(float(top_p)) \
            or not 0.0 < float(top_p) <= 1.0:
        raise ValueError("request top_p is invalid")
    stops = value.get("stop_sequences")
    if not isinstance(stops, list) or len(stops) != len(set(stops)) \
            or any(not isinstance(stop, str) or not stop for stop in stops):
        raise ValueError("request stop sequences are invalid")
    if value.get("response_format") != "json_object":
        raise ValueError("request response format is invalid")
    return value


def validate_output(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) \
            or set(value) != {"derives", "rule_used", "errors"} \
            or not isinstance(value.get("derives"), bool) \
            or not isinstance(value.get("rule_used"), bool):
        raise ValueError("thought output schema mismatch")
    errors = value.get("errors")
    if not isinstance(errors, list) \
            or any(not isinstance(error, str) for error in errors):
        raise ValueError("thought output errors are malformed")
    return value


def decode_response(body: bytes) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    outer = strict_loads(body)
    if not isinstance(outer, Mapping):
        raise ValueError("thought response must be an object")
    choices = outer.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], Mapping):
        raise ValueError("thought response choices are malformed")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, Mapping) \
            or not isinstance(message.get("content"), str):
        raise ValueError("thought response message is malformed")
    output = validate_output(strict_loads(message["content"]))
    if choice.get("finish_reason") != "stop":
        raise ValueError("thought response did not finish with stop")
    return outer, output


def best_effort_content(body: bytes) -> Any:
    try:
        outer = strict_loads(body)
        return outer["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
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
        raise ValueError("response body is not base64 text")
    try:
        body = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValueError("response body base64 is invalid") from exc
    if len(body) != row.get("response_body_bytes") \
            or hashlib.sha256(body).hexdigest() != row.get(
                "response_body_sha256"):
        raise ValueError("response body binding mismatch")
    return body


def metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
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


def validate_bindings(
    value: Any, *, check_files: bool,
) -> tuple[dict[str, Mapping[str, Any]], list[dict[str, Any]]]:
    if not isinstance(value, Mapping):
        raise ValueError("deployment bindings are malformed")
    bindings = dict(value)
    labels = set(bindings)
    singular_missing = sorted(REQUIRED_DEPLOYMENT_BINDINGS - labels)
    pair_missing = sorted(ROLE_PAIR_REQUIRED_DEPLOYMENT_BINDINGS - labels)
    if singular_missing and pair_missing:
        raise ValueError(
            "deployment bindings are incomplete: "
            f"singular={singular_missing}, role_pair={pair_missing}")
    observations: list[dict[str, Any]] = []
    for label, binding in sorted(bindings.items()):
        if not isinstance(label, str) or not isinstance(binding, Mapping) \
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
        raise ValueError("thought report must be an object")
    expected_report_keys = {
        "schema", "non_authoritative", "authority_granted",
        "calibration_digest_eligible", "transport_profile",
        "production_transport_parity", "effective_request_attested",
        "deployment_attested", "runner_execution_attested",
        "pilot_source_posture", "pilot_schema", "pilot_object_sha256",
        "pilot_cases_sha256", "pilot_file_sha256", "semantic_pilot_schema",
        "semantic_pilot_cases_sha256", "endpoint", "model_name",
        "production_prompt_text_and_shape_contract", "deployment_bindings",
        "deployment_bindings_sha256", "requested_openai_semantics",
        "client_timeout_seconds", "workers", "metrics", "results_sha256",
        "results",
    }
    if set(report) != expected_report_keys \
            or report.get("schema") != REPORT_SCHEMA:
        raise ValueError("thought report keys or schema are invalid")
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
            raise ValueError(f"thought report posture mismatch: {field}")
    if report.get("transport_profile") != "openai-compatible-diagnostic-v1":
        raise ValueError("thought report transport profile is invalid")
    expected_posture = {
        "semantic_pilot_binding_caller_asserted": True,
        "semantic_pilot_binding_replayed": False,
        "expected_derives_recomputed": False,
        "expected_rule_used_recomputed": False,
        "mutation_derivation_recomputed": False,
        "source_fingerprint_recomputed": False,
        "source_exclusion_replayed": False,
    }
    if report.get("pilot_source_posture") != expected_posture:
        raise ValueError("thought report pilot source posture is invalid")
    pilot_digest = hashlib.sha256(pilot_bytes).hexdigest()
    if report.get("pilot_file_sha256") != pilot_digest \
            or report.get("pilot_schema") != PILOT_SCHEMA \
            or report.get("pilot_object_sha256") != canonical_sha256(pilot) \
            or report.get("pilot_cases_sha256") != pilot.get("cases_sha256") \
            or report.get("semantic_pilot_schema") != pilot.get(
                "semantic_pilot_schema") \
            or report.get("semantic_pilot_cases_sha256") != pilot.get(
                "semantic_pilot_cases_sha256"):
        raise ValueError("thought report pilot binding mismatch")

    source_root = source_root.resolve()
    source_bytes = {
        relative: read_regular(source_root / relative)
        for relative in THOUGHT_SOURCES
    }
    contract, source_manifest = thought_source_contract(source_bytes)
    if report.get("production_prompt_text_and_shape_contract") != contract:
        raise ValueError("thought report production source contract mismatch")
    renderer = load_renderer(source_bytes[JUDGE_PROMPTS_SOURCE])

    bindings, binding_observations = validate_bindings(
        report.get("deployment_bindings"),
        check_files=check_binding_files,
    )
    bindings_digest = canonical_sha256(bindings)
    if report.get("deployment_bindings_sha256") != bindings_digest:
        raise ValueError("thought report deployment bindings digest mismatch")
    semantics = validate_request_semantics(
        report.get("requested_openai_semantics"))
    endpoint = text(report.get("endpoint"), "thought report endpoint")
    model_name = text(report.get("model_name"), "thought report model")
    timeout = report.get("client_timeout_seconds")
    workers = report.get("workers")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not math.isfinite(float(timeout)) or timeout <= 0 \
            or isinstance(workers, bool) or not isinstance(workers, int) \
            or workers < 1:
        raise ValueError("thought report runtime configuration is invalid")

    results = report.get("results")
    if not isinstance(results, list) or len(results) != len(cases) \
            or report.get("results_sha256") != canonical_sha256(results):
        raise ValueError("thought report results binding is invalid")
    expected_order = sorted(str(case["case_id"]) for case in cases)
    observed_order = [str(row.get("case_id")) for row in results]
    if observed_order != expected_order or len(set(observed_order)) != len(results):
        raise ValueError("thought report result identities or ordering mismatch")
    case_by_id = {str(case["case_id"]): case for case in cases}
    base_keys = {
        "case_id", "triplet_id", "family_name", "mutation",
        "expected_derives", "expected_rule_used", "request_url", "request",
        "request_sha256", "status", "predicted_derives",
        "predicted_rule_used", "derives_correct", "rule_used_correct",
        "correct", "elapsed_seconds",
    }
    for row in results:
        if not isinstance(row, Mapping):
            raise ValueError("thought result is not an object")
        case = case_by_id[str(row["case_id"])]
        for field in (
            "triplet_id", "family_name", "mutation", "expected_derives",
            "expected_rule_used",
        ):
            if row.get(field) != case.get(field):
                raise ValueError(f"thought result identity mismatch: {field}")
        elapsed = row.get("elapsed_seconds")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) \
                or not math.isfinite(float(elapsed)) or elapsed < 0:
            raise ValueError("thought result elapsed time is invalid")
        if row.get("request_url") != endpoint.rstrip(
                "/") + "/v1/chat/completions":
            raise ValueError("thought result request URL mismatch")
        payload = row.get("request")
        if not isinstance(payload, Mapping) or set(payload) != {
            "model", "temperature", "seed", "top_p", "top_k", "max_tokens",
            "stop", "response_format", "reasoning_effort", "messages",
        } or row.get("request_sha256") != canonical_sha256(payload):
            raise ValueError("thought result request binding is invalid")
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
            raise ValueError("thought result request sampling mismatch")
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
            raise ValueError("thought result request messages are malformed")
        system = str(messages[0]["content"])
        user = str(messages[1]["content"])
        markers = MARKER_RE.findall(system)
        if len(markers) != 2 or markers[0] != markers[1]:
            raise ValueError("thought result marker pair is malformed")
        expected_system, expected_user = renderer["thought_judge_prompts"](
            str(case["instruction"]),
            str(case["thought"]),
            str(case["response"]),
            marker=markers[0],
        )
        if system != expected_system or user != expected_user:
            raise ValueError("thought result prompt reconstruction mismatch")

        status = row.get("status")
        if status == "judged":
            if set(row) != base_keys | {
                "raw_output", "response_body_sha256", "response_body_base64",
                "response_body_bytes", "finish_reason", "usage", "timings",
                "system_fingerprint",
            }:
                raise ValueError("judged thought result keys are not exact")
            body = response_bytes(row)
            outer, output = decode_response(body)
            if dict(output) != row.get("raw_output") \
                    or row.get("finish_reason") != "stop":
                raise ValueError("thought response output mismatch")
            derives_correct = output["derives"] is case["expected_derives"]
            rule_correct = output["rule_used"] is case["expected_rule_used"]
            expected = {
                "predicted_derives": output["derives"],
                "predicted_rule_used": output["rule_used"],
                "derives_correct": derives_correct,
                "rule_used_correct": rule_correct,
                "correct": derives_correct and rule_correct,
            }
            if any(row.get(field) != value for field, value in expected.items()):
                raise ValueError("thought response verdict accounting mismatch")
            for field in ("usage", "timings", "system_fingerprint"):
                if row.get(field) != outer.get(field):
                    raise ValueError(
                        f"thought response metadata mismatch: {field}")
        elif status == "transport_failure":
            if set(row) != base_keys | {"error_type", "error"}:
                raise ValueError("transport-failure thought keys are not exact")
            if row.get("predicted_derives") is not None \
                    or row.get("predicted_rule_used") is not None \
                    or any(row.get(field) is not False for field in (
                        "derives_correct", "rule_used_correct", "correct")):
                raise ValueError("thought transport failure did not fail closed")
            text(row.get("error_type"), "thought transport error type")
            text(row.get("error"), "thought transport error")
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
                raise ValueError("output-failure thought keys are not exact")
            if row.get("predicted_derives") is not None \
                    or row.get("predicted_rule_used") is not None \
                    or any(row.get(field) is not False for field in (
                        "derives_correct", "rule_used_correct", "correct")):
                raise ValueError("thought output failure did not fail closed")
            body = response_bytes(row)
            try:
                decode_response(body)
            except Exception:  # noqa: BLE001 - invalidity is the evidence.
                pass
            else:
                raise ValueError("thought output-failure body is now valid")
            expected_evidence = bounded_text(best_effort_content(body))
            if {key: row[key] for key in evidence_keys} != expected_evidence:
                raise ValueError("thought raw-content evidence mismatch")
            text(row.get("error_type"), "thought output error type")
            text(row.get("error"), "thought output error")
        else:
            raise ValueError("thought result status is invalid")

    replayed_metrics = metrics(results)
    if report.get("metrics") != replayed_metrics:
        raise ValueError("thought report metrics mismatch")
    failures = {
        "derivation_false_accept_case_ids": [
            str(row["case_id"]) for row in results
            if row["status"] == "judged"
            and row["expected_derives"] is False
            and row["predicted_derives"] is True
        ],
        "derivation_false_reject_case_ids": [
            str(row["case_id"]) for row in results
            if row["status"] == "judged"
            and row["expected_derives"] is True
            and row["predicted_derives"] is False
        ],
        "rule_false_accept_case_ids": [
            str(row["case_id"]) for row in results
            if row["status"] == "judged"
            and row["expected_rule_used"] is False
            and row["predicted_rule_used"] is True
        ],
        "rule_false_reject_case_ids": [
            str(row["case_id"]) for row in results
            if row["status"] == "judged"
            and row["expected_rule_used"] is True
            and row["predicted_rule_used"] is False
        ],
        "output_failure_case_ids": [
            str(row["case_id"]) for row in results
            if row["status"] == "output_failure"
        ],
        "transport_failure_case_ids": [
            str(row["case_id"]) for row in results
            if row["status"] == "transport_failure"
        ],
    }

    final_inputs = (
        (report_path, len(report_bytes), hashlib.sha256(report_bytes).hexdigest()),
        (pilot_path, len(pilot_bytes), pilot_digest),
        *(
            (
                source_root / relative,
                len(source_bytes[relative]),
                hashlib.sha256(source_bytes[relative]).hexdigest(),
            )
            for relative in THOUGHT_SOURCES
        ),
    )
    for path, expected_size, expected_digest in final_inputs:
        final_size, final_digest = hash_regular(path)
        if final_size != expected_size or final_digest != expected_digest:
            raise ValueError(f"replay input changed during validation: {path}")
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
        "result_count": len(results),
        "results_sha256": canonical_sha256(results),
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
