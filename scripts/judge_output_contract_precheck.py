#!/usr/bin/env python3
"""Run a cheap, protected-free English-judge output-contract precheck.

This gate sends one synthetic case through the exact production prompt renderer
and response parser for each selected layer.  It tests only strict JSON and the
OpenAI-compatible output envelope.  Verdict correctness is ignored, and a pass
grants no judge, calibration, certificate, capability, or training authority.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from gem_pipeline.judge_authority import (  # noqa: E402
    SEMANTIC_ROLE,
    THOUGHT_ROLE,
    canonical_sha256,
    hold_judge_source_authority,
)
REPORT_SCHEMA = "english-judge-output-contract-precheck-v1"
ROLE_ALL = "all"
ROLE_SELECTIONS = (SEMANTIC_ROLE, THOUGHT_ROLE, ROLE_ALL)
ROLE_LAYERS = {
    SEMANTIC_ROLE: ("semantic", "adversarial"),
    THOUGHT_ROLE: ("thought",),
    ROLE_ALL: ("semantic", "adversarial", "thought"),
}
FORMAT_FIXTURE: Mapping[str, Any] = {
    "case_id": "output-contract-precheck-v1",
    "pair_id": "output-contract-precheck-v1",
    "triplet_id": "output-contract-precheck-v1",
    "family_name": "synthetic_output_contract",
    "mutation": "format_only",
    "instruction": (
        "Every cobalt token is metallic. Object R is a cobalt token. "
        "Determine whether object R is metallic."
    ),
    "response": "Object R is metallic.",
    "thought": (
        "Every cobalt token is metallic and R is a cobalt token, so R is "
        "metallic by universal instantiation."
    ),
    "expected_pass": True,
    "expected_derives": True,
    "expected_rule_used": True,
}
FORMAT_FIXTURE_SHA256 = canonical_sha256(FORMAT_FIXTURE)
SOURCE_PATHS = {
    "precheck_source": "scripts/judge_output_contract_precheck.py",
    "semantic_runner_source":
        "scripts/run_holdout_v2_semantic_adversarial_pilot.py",
    "thought_runner_source": "scripts/run_holdout_v2_thought_pilot.py",
}
TOP_LEVEL_KEYS = {
    "schema", "created_at_utc", "non_authoritative",
    "protected_fixture_consumed", "verdict_correctness_ignored",
    "transport_failure_independently_attested", "artifact_bound",
    "deployment_attested", "judge_authority_granted",
    "calibration_digest_eligible", "certificate_eligible",
    "capability_eligible", "training_data_eligible", "candidate",
    "endpoint", "client_timeout_seconds", "format_fixture",
    "format_fixture_sha256", "requested_openai_semantics",
    "source_contracts", "source_bindings", "calls", "calls_sha256",
    "metrics", "format_contract_passed", "development_screen_allowed",
}


def _runner_modules() -> tuple[Any, Any]:
    # Deferred imports let the production runners import this gate without a
    # module-load cycle while preserving their exact request and replay paths.
    import run_holdout_v2_semantic_adversarial_pilot as semantic_runner
    import run_holdout_v2_thought_pilot as thought_runner
    return semantic_runner, thought_runner


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be canonical nonempty text")
    return value


def _candidate_text(value: Any, label: str) -> str:
    text = _text(value, label)
    encoded = text.encode("utf-8")
    if len(encoded) > 512 or any(character in text for character in "\r\n\0"):
        raise ValueError(f"{label} must be at most 512 UTF-8 bytes on one line")
    return text


def _utc_text(value: Any, label: str) -> str:
    timestamp = _text(value, label)
    try:
        parsed = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"{label} must be canonical UTC seconds") from exc
    if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != timestamp:
        raise ValueError(f"{label} must be canonical UTC seconds")
    return timestamp


def _role(value: Any) -> str:
    role = _text(value, "precheck role selection")
    if role not in ROLE_SELECTIONS:
        raise ValueError(f"unsupported precheck role selection: {role}")
    return role


def _role_includes(selection: str, required_role: str) -> bool:
    return selection == ROLE_ALL or selection == required_role


def _endpoint(value: Any) -> str:
    endpoint = _text(value, "precheck endpoint")
    if endpoint.endswith("/"):
        raise ValueError("precheck endpoint must not end with a slash")
    try:
        parsed = urlsplit(endpoint)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("precheck endpoint has an invalid port") from exc
    if parsed.scheme != "http" \
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} \
            or port is None or not 1 <= port <= 65535 \
            or parsed.username is not None or parsed.password is not None \
            or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("precheck endpoint must be explicit loopback HTTP")
    host = f"[{parsed.hostname}]" if parsed.hostname == "::1" else parsed.hostname
    if endpoint != f"http://{host}:{port}":
        raise ValueError("precheck endpoint is not canonical")
    return endpoint


def _timeout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(float(value)) \
            or not 0 < float(value) <= 3600:
        raise ValueError("precheck timeout must be finite and in (0, 3600]")
    return float(value)


def _source_keys(selection: str) -> tuple[str, ...]:
    keys = ["precheck_source"]
    if _role_includes(selection, SEMANTIC_ROLE):
        keys.append("semantic_runner_source")
    if _role_includes(selection, THOUGHT_ROLE):
        keys.append("thought_runner_source")
    return tuple(keys)


def _source_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev), int(value.st_ino), int(value.st_mode),
        int(value.st_nlink), int(value.st_size), int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"format precheck repeats JSON key: {key}")
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"format precheck contains non-finite number: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"format precheck contains non-finite number: {value}")
    return parsed


def _read_sealed_json(path: Path) -> tuple[Any, dict[str, Any]]:
    artifact = Path(os.path.abspath(path))
    descriptor = os.open(
        artifact, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        path_before = os.lstat(artifact)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or stat.S_IMODE(before.st_mode) != 0o444 \
                or _source_identity(before) != _source_identity(path_before):
            raise ValueError("format precheck must be direct sealed mode 0444")
        blocks: list[bytes] = []
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            blocks.append(block)
        after = os.fstat(descriptor)
        path_after = os.lstat(artifact)
        if _source_identity(before) != _source_identity(after) \
                or _source_identity(before) != _source_identity(path_after):
            raise ValueError("format precheck changed while being read")
    finally:
        os.close(descriptor)
    payload = b"".join(blocks)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("format precheck must be strict UTF-8 JSON") from exc
    return value, {
        "path": str(artifact),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _snapshot_source(root: Path, key: str) -> dict[str, Any]:
    relative = SOURCE_PATHS[key]
    path = root / relative
    if path.resolve(strict=False) != path:
        raise ValueError(f"precheck source path traverses a symlink: {relative}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        path_before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or _source_identity(before) != _source_identity(path_before):
            raise ValueError(f"precheck source is not singly linked: {relative}")
        digest = hashlib.sha256()
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after = os.fstat(descriptor)
        path_after = os.lstat(path)
        if _source_identity(before) != _source_identity(after) \
                or _source_identity(before) != _source_identity(path_after):
            raise ValueError(f"precheck source changed while read: {relative}")
        return {
            "path": relative,
            "bytes": int(before.st_size),
            "sha256": digest.hexdigest(),
        }
    finally:
        os.close(descriptor)


def _source_bindings(root: Path, selection: str) -> dict[str, dict[str, Any]]:
    return {
        key: _snapshot_source(root, key)
        for key in _source_keys(selection)
    }


def _requested_semantics(selection: str) -> dict[str, dict[str, Any]]:
    semantic_runner, thought_runner = _runner_modules()
    semantics: dict[str, dict[str, Any]] = {}
    if _role_includes(selection, SEMANTIC_ROLE):
        semantics[SEMANTIC_ROLE] = dict(
            semantic_runner.DEFAULT_REQUEST_SEMANTICS)
    if _role_includes(selection, THOUGHT_ROLE):
        semantics[THOUGHT_ROLE] = dict(
            thought_runner.DEFAULT_REQUEST_SEMANTICS)
    return semantics


def _source_contracts(
    selection: str,
    source_authority: Any,
) -> dict[str, dict[str, Any]]:
    contracts: dict[str, dict[str, Any]] = {}
    for role in (SEMANTIC_ROLE, THOUGHT_ROLE):
        if _role_includes(selection, role):
            contracts[role] = dict(source_authority.role_contract(role))
    return contracts


def _metrics(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    statuses = [call["result"]["status"] for call in calls]
    return {
        "selected_layers": [call["layer"] for call in calls],
        "call_count": len(calls),
        "judged_count": statuses.count("judged"),
        "output_failure_count": statuses.count("output_failure"),
        "transport_failure_count": statuses.count("transport_failure"),
    }


def build_report(
    *,
    candidate_id: str,
    model_name: str,
    role_selection: str,
    endpoint: str,
    timeout: float = 660.0,
    source_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run selected exact request/parser paths and return a replayable report."""
    candidate_id = _candidate_text(candidate_id, "candidate ID")
    model_name = _candidate_text(model_name, "candidate model name")
    selection = _role(role_selection)
    endpoint = _endpoint(endpoint)
    timeout = _timeout(timeout)
    root = Path(os.path.abspath(source_root))
    if root.resolve(strict=False) != root:
        raise ValueError("precheck source root must not traverse symlinks")
    semantic_runner, thought_runner = _runner_modules()
    semantics = _requested_semantics(selection)
    calls: list[dict[str, Any]] = []
    with hold_judge_source_authority(root) as source_authority:
        contracts = _source_contracts(selection, source_authority)
        if _role_includes(selection, SEMANTIC_ROLE):
            for layer in ("semantic", "adversarial"):
                calls.append({
                    "layer": layer,
                    "result": semantic_runner._run_layer(
                        FORMAT_FIXTURE,
                        layer,
                        endpoint,
                        timeout,
                        model_name,
                        semantics[SEMANTIC_ROLE],
                        source_authority,
                    ),
                })
        if _role_includes(selection, THOUGHT_ROLE):
            calls.append({
                "layer": "thought",
                "result": thought_runner._run_case(
                    FORMAT_FIXTURE,
                    endpoint,
                    timeout,
                    model_name,
                    semantics[THOUGHT_ROLE],
                    source_authority,
                ),
            })
        source_authority.assert_unchanged()
    metrics = _metrics(calls)
    passed = metrics["judged_count"] == metrics["call_count"]
    report = {
        "schema": REPORT_SCHEMA,
        "created_at_utc": _utc_now(),
        "non_authoritative": True,
        "protected_fixture_consumed": False,
        "verdict_correctness_ignored": True,
        "transport_failure_independently_attested": False,
        "artifact_bound": False,
        "deployment_attested": False,
        "judge_authority_granted": False,
        "calibration_digest_eligible": False,
        "certificate_eligible": False,
        "capability_eligible": False,
        "training_data_eligible": False,
        "candidate": {
            "candidate_id": candidate_id,
            "model_name": model_name,
            "role_selection": selection,
        },
        "endpoint": endpoint,
        "client_timeout_seconds": timeout,
        "format_fixture": dict(FORMAT_FIXTURE),
        "format_fixture_sha256": FORMAT_FIXTURE_SHA256,
        "requested_openai_semantics": semantics,
        "source_contracts": contracts,
        "source_bindings": _source_bindings(root, selection),
        "calls": calls,
        "calls_sha256": canonical_sha256(calls),
        "metrics": metrics,
        "format_contract_passed": passed,
        "development_screen_allowed": passed,
    }
    return validate_report(report, source_root=root)


def validate_report(
    value: Any,
    *,
    source_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Replay a precheck report against current held sources and response bytes."""
    if not isinstance(value, Mapping) or set(value) != TOP_LEVEL_KEYS:
        raise ValueError("output-contract precheck keys are not exact")
    report = dict(value)
    exact_posture = {
        "non_authoritative": True,
        "protected_fixture_consumed": False,
        "verdict_correctness_ignored": True,
        "transport_failure_independently_attested": False,
        "artifact_bound": False,
        "deployment_attested": False,
        "judge_authority_granted": False,
        "calibration_digest_eligible": False,
        "certificate_eligible": False,
        "capability_eligible": False,
        "training_data_eligible": False,
    }
    if report.get("schema") != REPORT_SCHEMA \
            or any(report.get(key) is not expected
                   for key, expected in exact_posture.items()):
        raise ValueError("output-contract precheck posture is invalid")
    _utc_text(report.get("created_at_utc"), "precheck creation time")
    candidate = report.get("candidate")
    if not isinstance(candidate, Mapping) or set(candidate) != {
        "candidate_id", "model_name", "role_selection",
    }:
        raise ValueError("precheck candidate metadata is not exact")
    candidate_id = _candidate_text(candidate.get("candidate_id"), "candidate ID")
    model_name = _candidate_text(candidate.get("model_name"), "candidate model name")
    selection = _role(candidate.get("role_selection"))
    endpoint = _endpoint(report.get("endpoint"))
    timeout = _timeout(report.get("client_timeout_seconds"))
    if report.get("format_fixture") != FORMAT_FIXTURE \
            or report.get("format_fixture_sha256") != FORMAT_FIXTURE_SHA256:
        raise ValueError("precheck synthetic format fixture drifted")
    root = Path(os.path.abspath(source_root))
    if root.resolve(strict=False) != root:
        raise ValueError("precheck source root must not traverse symlinks")
    semantics = _requested_semantics(selection)
    if report.get("requested_openai_semantics") != semantics:
        raise ValueError("precheck request semantics drifted")
    bindings = _source_bindings(root, selection)
    if report.get("source_bindings") != bindings:
        raise ValueError("precheck source bindings drifted")
    calls_value = report.get("calls")
    expected_layers = list(ROLE_LAYERS[selection])
    if not isinstance(calls_value, list) or len(calls_value) != len(expected_layers):
        raise ValueError("precheck calls do not cover the selected layers")
    calls: list[Mapping[str, Any]] = []
    semantic_runner, thought_runner = _runner_modules()
    with hold_judge_source_authority(root) as source_authority:
        if report.get("source_contracts") != _source_contracts(
                selection, source_authority):
            raise ValueError("precheck source contracts drifted")
        for index, (raw_call, layer) in enumerate(zip(calls_value, expected_layers)):
            if not isinstance(raw_call, Mapping) or set(raw_call) != {
                    "layer", "result"} or raw_call.get("layer") != layer:
                raise ValueError(f"precheck call {index} layer is not exact")
            result = raw_call.get("result")
            if layer in {"semantic", "adversarial"}:
                semantic_runner._validate_result(
                    result,
                    case=FORMAT_FIXTURE,
                    layer=layer,
                    endpoint=endpoint,
                    model_name=model_name,
                    request_semantics=semantics[SEMANTIC_ROLE],
                    source_authority=source_authority,
                )
            else:
                if not isinstance(result, Mapping):
                    raise ValueError("thought precheck result must be an object")
                thought_runner._validate_result(
                    result,
                    case=FORMAT_FIXTURE,
                    endpoint=endpoint,
                    model_name=model_name,
                    request_semantics=semantics[THOUGHT_ROLE],
                    source_authority=source_authority,
                )
            calls.append(raw_call)
        source_authority.assert_unchanged()
    if report.get("calls_sha256") != canonical_sha256(calls):
        raise ValueError("precheck call digest mismatch")
    metrics = _metrics(calls)
    if report.get("metrics") != metrics:
        raise ValueError("precheck metrics disagree with replayed calls")
    passed = metrics["judged_count"] == metrics["call_count"]
    if report.get("format_contract_passed") is not passed \
            or report.get("development_screen_allowed") is not passed:
        raise ValueError("precheck pass posture disagrees with replayed calls")
    report["candidate"] = {
        "candidate_id": candidate_id,
        "model_name": model_name,
        "role_selection": selection,
    }
    report["endpoint"] = endpoint
    report["client_timeout_seconds"] = timeout
    return report


def _validate_sealed_publication(
    path: Path, created: os.stat_result, expected_links: int = 1,
) -> None:
    observed = os.lstat(path)
    if (observed.st_dev, observed.st_ino) != (created.st_dev, created.st_ino):
        raise ValueError("published precheck changed identity")
    if not stat.S_ISREG(observed.st_mode) \
            or observed.st_nlink != expected_links \
            or stat.S_IMODE(observed.st_mode) != 0o444:
        raise ValueError("published precheck is not sealed mode 0444")


def _unlink_private_staging(
    path: Path, created: os.stat_result,
) -> None:
    try:
        observed = os.lstat(path)
    except FileNotFoundError:
        return
    if (observed.st_dev, observed.st_ino) == (created.st_dev, created.st_ino):
        path.unlink()


def _publish_sealed(path: Path, value: Any) -> Path:
    output = Path(os.path.abspath(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".judge-publish-", suffix=".tmp", dir=output.parent)
    temporary = Path(temporary_name)
    created: os.stat_result | None = None
    handle = None
    try:
        created = os.fstat(descriptor)
        handle = os.fdopen(descriptor, "w", encoding="utf-8")
        descriptor = -1
        with handle:
            handle.write(body)
            handle.flush()
            os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
            _validate_sealed_publication(temporary, created)
            os.link(temporary, output, follow_symlinks=False)
            _validate_sealed_publication(output, created, 2)
            temporary.unlink()
            _validate_sealed_publication(output, created)
            directory = os.open(
                output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except BaseException as error:
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except BaseException as close_error:
                error.add_note(
                    f"staging descriptor cleanup also failed: {close_error}")
        elif handle is not None and not handle.closed:
            try:
                handle.close()
            except BaseException as close_error:
                error.add_note(
                    f"staging handle cleanup also failed: {close_error}")
        if created is None:
            error.add_note(
                f"private staging identity unavailable; left in place: "
                f"{temporary}")
        else:
            try:
                _unlink_private_staging(temporary, created)
            except BaseException as cleanup_error:
                error.add_note(
                    f"private staging cleanup also failed: {cleanup_error}")
        raise
    return output


def read_sealed_report(
    path: Path,
    *,
    source_root: Path = REPO_ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    value, binding = _read_sealed_json(path)
    report = validate_report(value, source_root=source_root)
    return report, binding


def require_passing_precheck(
    path: Path,
    *,
    required_role: str,
    endpoint: str,
    model_name: str,
    source_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Validate a sealed pass and bind it to one full-screen invocation."""
    if required_role not in {SEMANTIC_ROLE, THOUGHT_ROLE}:
        raise ValueError("required precheck role is invalid")
    report, binding = read_sealed_report(path, source_root=source_root)
    candidate = report["candidate"]
    if candidate["role_selection"] != required_role:
        raise ValueError("format precheck does not exactly match the required role")
    if report["endpoint"] != _endpoint(endpoint):
        raise ValueError("format precheck endpoint does not match full screen")
    if candidate["model_name"] != _candidate_text(
            model_name, "candidate model name"):
        raise ValueError("format precheck model does not match full screen")
    if report["format_contract_passed"] is not True \
            or report["development_screen_allowed"] is not True:
        raise ValueError("format precheck did not pass")
    return binding


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run and seal a format precheck")
    run.add_argument("--candidate-id", required=True)
    run.add_argument("--model-name", required=True)
    run.add_argument("--role", choices=ROLE_SELECTIONS, required=True)
    run.add_argument("--endpoint", required=True)
    run.add_argument("--timeout", type=float, default=660.0)
    run.add_argument("--output", required=True)
    validate = commands.add_parser("validate", help="replay a sealed precheck")
    validate.add_argument("--artifact", required=True)
    validate.add_argument("--source-root", default=str(REPO_ROOT))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        report = build_report(
            candidate_id=args.candidate_id,
            model_name=args.model_name,
            role_selection=args.role,
            endpoint=args.endpoint,
            timeout=args.timeout,
        )
        output = _publish_sealed(Path(args.output), report)
        print(json.dumps({
            "artifact": str(output),
            "format_contract_passed": report["format_contract_passed"],
            "metrics": report["metrics"],
        }, sort_keys=True))
        return 0 if report["format_contract_passed"] else 2
    report, binding = read_sealed_report(
        Path(args.artifact), source_root=Path(args.source_root))
    print(json.dumps({
        "binding": binding,
        "format_contract_passed": report["format_contract_passed"],
        "valid": True,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
