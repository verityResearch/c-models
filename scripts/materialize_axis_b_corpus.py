#!/usr/bin/env python3
"""Materialize admitted family negatives into a bound Axis-B corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, redirect_stdout
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from axis_b_manifest import (
    ADMISSION_CONTRACT,
    MANIFEST_SCHEMA_VERSION,
    REFERENCE_RECONCILIATION_PROFILE,
    REFERENCE_RETRYABLE_FAILURE_KINDS,
    REQUIRED_GCC_FLAGS,
    REQUIRED_SANITIZERS,
    WORKER_QUAD_PRECOMMIT_PROFILE,
    build_reference_admission_binding,
    canonical_sha256,
    validate_manifest_authority,
)
from python_source_closure import (
    axis_b_source_bindings,
    axis_b_source_paths,
    canonical_axis_b_tasks,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
GEM_ROOT = ROOT / "gem_pipeline"
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))
from checkpoint_metadata import snapshot_regular_file  # noqa: E402
DEFAULT_OUTPUT = ROOT / "strict_c_pipeline/data/verified/preference_pairs.valid_over_invalid.jsonl"
DEFAULT_MANIFEST = ROOT / "strict_c_pipeline/data/verified/preference_pairs.valid_over_invalid.manifest.json"
DEFAULT_TOKENIZER = ROOT / "gem_pipeline/artifacts/tokenizer.think-v1.json"
DEFAULT_SEQ_LEN = 3072
TOKEN_HEADROOM = 32
DEFAULT_CONTAINER_IMAGE = "cmodels-strict-c-verifier:ubuntu24"
_RESULT_PREFIX = "__CMODELS_AXIS_B_RESULT__="
_PRECOMMIT_PREFIX = "__CMODELS_AXIS_B_PRECOMMIT__="
_WORKER_CLEANUP_SECONDS = 20
_WORKER = r"""
import importlib, json, signal, sys
from axis_b_manifest import WORKER_QUAD_PRECOMMIT_PROFILE, canonical_sha256
from mutation_library import GenTelemetry, _activate_strict_engine

class _AxisBWorkerTermination(BaseException):
    pass

def _terminate_worker(_signum, _frame):
    raise _AxisBWorkerTermination("outer task deadline")

signal.signal(signal.SIGTERM, _terminate_worker)
topic, idx, tier = map(int, sys.argv[1:4])
container_image = sys.argv[4]
module = importlib.import_module(f"scripts.topic_families.family_topic_{topic}")
family = getattr(module, f"family_topic_{topic}")
telemetry = GenTelemetry()
quad = family(idx, tier)
print("__CMODELS_AXIS_B_PRECOMMIT__=" + json.dumps({
    "profile": WORKER_QUAD_PRECOMMIT_PROFILE,
    "topic": topic,
    "idx": idx,
    "tier": tier,
    "quad": quad,
    "quad_sha256": canonical_sha256(quad),
}, sort_keys=True), flush=True)
try:
    engine_module = _activate_strict_engine()
    verifier = engine_module.VerificationEngine(
        container_mode=True, container_image=container_image)
    reference_admission = engine_module.admit_c_quad(
        verifier, quad, require_citation=False)
except Exception as exc:
    reference_admission = {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "reference_admission_exception",
            "errors": [f"{type(exc).__name__}: {exc}"],
        },
    }
verification = (reference_admission.get("verification")
                if isinstance(reference_admission, dict) else None)
reference_ok = (
    isinstance(reference_admission, dict)
    and reference_admission.get("admitted") is True
    and isinstance(verification, dict)
    and verification.get("success") is True
)
negatives = (
    family.gen_negatives(idx=idx, complexity=tier, telemetry=telemetry,
                         require_admit_c_quad=True)
    if reference_ok else []
)
print("__CMODELS_AXIS_B_RESULT__=" + json.dumps({
    "topic": topic, "idx": idx, "tier": tier, "quad": quad,
    "reference_admission": reference_admission,
    "negatives": negatives, "emitted_by_mode": telemetry.emitted_by_mode,
    "skipped": [[mode, reason, count] for (mode, reason), count in
                sorted(telemetry.skipped_by_mode_and_reason.items())],
}, sort_keys=True))
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _source_bindings(tasks: list[tuple[int, int, int]]) -> dict[str, Any]:
    return axis_b_source_bindings(
        ROOT, {topic for topic, _idx, _tier in tasks})


def _resolve_verifier_posture(container_image: str) -> tuple[dict[str, Any], str]:
    """Resolve the mutable image reference to the calibrated immutable lane."""
    inspect = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", container_image],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    image_digest = inspect.stdout.strip()
    if inspect.returncode or re.fullmatch(r"sha256:[0-9a-f]{64}", image_digest) is None:
        raise RuntimeError(
            "Axis-B materialization cannot resolve the sandbox image: "
            + (inspect.stderr.strip() or image_digest or "no image digest"))
    compiler = subprocess.run(
        ["docker", "run", "--rm", "--pull=never", image_digest,
         "gcc", "-dumpfullversion", "-dumpversion"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    version = compiler.stdout.strip()
    if compiler.returncode or not version or not version.split(".", 1)[0].isdigit():
        raise RuntimeError(
            "Axis-B materialization cannot authenticate sandbox GCC: "
            + (compiler.stderr.strip() or version or "no compiler version"))
    gcc_major = int(version.split(".", 1)[0])
    if gcc_major != 13:
        raise RuntimeError("Axis-B materialization requires the GCC-13 Docker lane")
    return ({
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": image_digest,
        "gcc_major": gcc_major,
        "c_standard": "c11",
        "compile_flags": list(REQUIRED_GCC_FLAGS),
        "sanitizers": list(REQUIRED_SANITIZERS),
        "bound_execution_checks": True,
    }, image_digest)


def _captured_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _merge_capture(partial: Any, final: Any) -> str:
    """Prefer the complete communicate result without duplicating timeout bytes."""
    prefix = _captured_text(partial)
    complete = _captured_text(final)
    if not prefix:
        return complete
    if not complete or prefix.startswith(complete):
        return prefix
    if complete.startswith(prefix):
        return complete
    return prefix + complete


def _process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _force_reap_process_group(process_group: int, timeout: float = 5.0) -> bool:
    """Kill any worker descendants left after parent-side deadline cleanup."""
    if not _process_group_exists(process_group):
        return True
    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_group_exists(process_group):
            return True
        time.sleep(0.01)
    return not _process_group_exists(process_group)


def _invoke_worker(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
) -> tuple[int, str, str, bool, str | None]:
    """Run one worker and return bounded outer-timeout cleanup evidence."""
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout, stderr, False, None
    except subprocess.TimeoutExpired as timeout_error:
        partial_stdout = timeout_error.output
        partial_stderr = timeout_error.stderr
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        cleanup = "graceful"
        try:
            stdout, stderr = process.communicate(
                timeout=_WORKER_CLEANUP_SECONDS)
        except subprocess.TimeoutExpired as cleanup_error:
            partial_stdout = _merge_capture(
                partial_stdout, cleanup_error.output)
            partial_stderr = _merge_capture(
                partial_stderr, cleanup_error.stderr)
            cleanup = "forced"
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                return (
                    process.returncode if process.returncode is not None else -1,
                    _captured_text(partial_stdout),
                    _captured_text(partial_stderr),
                    True,
                    "failed",
                )
            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired as final_error:
                return (
                    process.returncode if process.returncode is not None else -1,
                    _merge_capture(partial_stdout, final_error.output),
                    _merge_capture(partial_stderr, final_error.stderr),
                    True,
                    "failed",
                )
        group_was_clean = not _process_group_exists(process.pid)
        group_reaped = group_was_clean or _force_reap_process_group(process.pid)
        return (
            process.returncode if process.returncode is not None else -1,
            _merge_capture(partial_stdout, stdout),
            _merge_capture(partial_stderr, stderr),
            True,
            cleanup if group_was_clean and group_reaped else "failed",
        )


def _worker_precommit(
    stdout: str,
    task: tuple[int, int, int],
) -> dict[str, Any]:
    topic, idx, tier = task
    payloads = [
        line[len(_PRECOMMIT_PREFIX):]
        for line in stdout.splitlines()
        if line.startswith(_PRECOMMIT_PREFIX)
    ]
    if len(payloads) != 1:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} emitted "
            f"{len(payloads)} quad precommits")
    try:
        precommit = json.loads(payloads[0])
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} emitted malformed precommit"
        ) from exc
    expected_keys = {
        "profile", "topic", "idx", "tier", "quad", "quad_sha256",
    }
    if not isinstance(precommit, dict) or set(precommit) != expected_keys:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} emitted malformed precommit")
    coordinates = (
        precommit.get("topic"), precommit.get("idx"), precommit.get("tier"))
    if any(type(value) is not int for value in coordinates) \
            or precommit.get("profile") != WORKER_QUAD_PRECOMMIT_PROFILE \
            or (precommit.get("topic"), precommit.get("idx"),
                precommit.get("tier")) != task:
        raise RuntimeError(f"worker precommit binding mismatch for {task}")
    quad = precommit.get("quad")
    if not isinstance(quad, dict) \
            or precommit.get("quad_sha256") != canonical_sha256(quad):
        raise RuntimeError(f"worker precommit digest mismatch for {task}")
    return precommit


def _outer_timeout_result(
    task: tuple[int, int, int],
    timeout: int,
    precommit: dict[str, Any],
    cleanup: str,
) -> dict[str, Any]:
    topic, idx, tier = task
    return {
        "topic": topic,
        "idx": idx,
        "tier": tier,
        "quad": precommit["quad"],
        "reference_admission": {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "infrastructure_timeout",
                "errors": [
                    f"Axis-B worker exceeded outer task deadline: {timeout}s"
                ],
                "outer_task_timeout": {
                    "profile": WORKER_QUAD_PRECOMMIT_PROFILE,
                    "task": [topic, idx, tier],
                    "timeout_seconds": timeout,
                    "quad_sha256": precommit["quad_sha256"],
                    "cleanup": cleanup,
                },
            },
        },
        "negatives": [],
        "emitted_by_mode": {},
        "skipped": [],
    }


def _run_task(
    task: tuple[int, int, int],
    timeout: int,
    verifier_image: str = DEFAULT_CONTAINER_IMAGE,
) -> dict[str, Any]:
    topic, idx, tier = task
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("Axis-B task timeout must be a positive integer")
    env = os.environ.copy()
    env["STRICT_C_SANDBOX"] = "on"
    env["STRICT_C_SANDBOX_IMAGE"] = verifier_image
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SCRIPTS), str(ROOT), env.get("PYTHONPATH", "")])
    argv = [
        sys.executable, "-c", _WORKER, str(topic), str(idx), str(tier),
        verifier_image,
    ]
    try:
        returncode, stdout, stderr, timed_out, cleanup = _invoke_worker(
            argv, cwd=ROOT, env=env, timeout=timeout)
    except OSError as exc:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} worker spawn failed: {exc}"
        ) from exc
    if timed_out:
        if cleanup != "graceful":
            raise RuntimeError(
                f"topic {topic} idx {idx} tier {tier} timeout cleanup failed")
        precommit = _worker_precommit(stdout, task)
        return _outer_timeout_result(task, timeout, precommit, cleanup)
    if returncode:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} failed: "
            f"{stderr.strip() or stdout.strip()}")
    precommit = _worker_precommit(stdout, task)
    payloads = [line[len(_RESULT_PREFIX):] for line in stdout.splitlines()
                if line.startswith(_RESULT_PREFIX)]
    if len(payloads) != 1:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} emitted {len(payloads)} results")
    try:
        payload = json.loads(payloads[0])
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} emitted malformed result"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"topic {topic} idx {idx} tier {tier} emitted malformed result")
    if (payload.get("topic"), payload.get("idx"), payload.get("tier")) != task:
        raise RuntimeError(f"worker result binding mismatch for {task}")
    if canonical_sha256(payload.get("quad")) != precommit["quad_sha256"]:
        raise RuntimeError(f"worker result changed quad precommit for {task}")
    return payload


def _collect_task_results(
    tasks: list[tuple[int, int, int]],
    *,
    workers: int,
    timeout: int,
    verifier_image: str,
) -> list[dict[str, Any]]:
    """Keep only a bounded active window and stop submission on first fault."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("Axis-B workers must be a positive integer")
    task_iterator = iter(tasks)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {}

    def submit_next() -> bool:
        try:
            task = next(task_iterator)
        except StopIteration:
            return False
        future = pool.submit(_run_task, task, timeout, verifier_image)
        pending[future] = task
        return True

    for _ in range(min(workers, len(tasks))):
        submit_next()
    results: list[dict[str, Any]] = []
    try:
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            failed = [future for future in completed
                      if future.exception() is not None]
            if failed:
                failed.sort(key=lambda future: pending[future])
                failure = failed[0].exception()
                if failure is None:
                    raise RuntimeError("Axis-B worker future failed without error")
                raise failure
            for future in sorted(completed, key=lambda item: pending[item]):
                pending.pop(future)
                results.append(future.result())
                submit_next()
    except BaseException:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return results


def _reference_admission_evidence(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Require full positive admission for every result before output exists."""
    evidence: list[dict[str, Any]] = []
    failures: Counter[str] = Counter()
    failed_coordinates: list[tuple[int, int, int]] = []
    for result in results:
        coordinate = (result["topic"], result["idx"], result["tier"])
        admission = result.get("reference_admission")
        verification = (
            admission.get("verification") if isinstance(admission, dict) else None
        )
        admitted, failure_kind = _reference_verdict(result)
        if not admitted:
            failures[str(failure_kind or "malformed_reference_admission")] += 1
            failed_coordinates.append(coordinate)
            continue
        quad = result.get("quad")
        if not isinstance(quad, dict):
            failures["malformed_reference_quad"] += 1
            failed_coordinates.append(coordinate)
            continue
        evidence.append({
            "topic": coordinate[0],
            "idx": coordinate[1],
            "tier": coordinate[2],
            "quad_sha256": canonical_sha256(quad),
            "admission_result_sha256": canonical_sha256(admission),
            "verification_sha256": canonical_sha256(verification),
            "admitted": True,
            "verification_success": True,
        })
    if failures:
        preview = ", ".join(
            f"{topic}:{idx}:{tier}"
            for topic, idx, tier in failed_coordinates[:12]
        )
        if len(failed_coordinates) > 12:
            preview += f", ... (+{len(failed_coordinates) - 12})"
        counts = ", ".join(
            f"{kind}={count}" for kind, count in sorted(failures.items())
        )
        raise RuntimeError(
            "Axis-B reference admission failed closed for "
            f"{len(failed_coordinates)}/{len(results)} requested tasks "
            f"({counts}); coordinates: {preview}; no corpus was published"
        )
    return evidence


def _reference_verdict(result: dict[str, Any]) -> tuple[bool, str | None]:
    """Return only exact admitted or exact rejected verifier verdicts.

    A missing or contradictory admission field is malformed, even if a nested
    object happens to carry an infrastructure-looking ``failure_kind``.
    """
    admission = result.get("reference_admission")
    verification = (
        admission.get("verification") if isinstance(admission, dict) else None
    )
    if not isinstance(admission, dict) or not isinstance(verification, dict):
        return False, None
    if admission.get("admitted") is True \
            and verification.get("success") is True \
            and verification.get("failure_kind") is None:
        return True, None
    failure_kind = verification.get("failure_kind")
    if admission.get("admitted") is False \
            and verification.get("success") is False \
            and isinstance(failure_kind, str) \
            and failure_kind:
        return False, failure_kind
    return False, None


def _reconcile_reference_infrastructure(
    results: list[dict[str, Any]],
    timeout: int,
    verifier_image: str,
    max_rounds: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Serially retry exact verifier infrastructure failures under a fixed cap."""
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) \
            or max_rounds < 0:
        raise ValueError("Axis-B infrastructure retry cap must be nonnegative")
    reconciled = list(results)
    entries: list[dict[str, Any]] = []
    for result_index, initial in enumerate(reconciled):
        admitted, failure_kind = _reference_verdict(initial)
        if admitted or failure_kind not in REFERENCE_RETRYABLE_FAILURE_KINDS:
            continue
        task = (initial["topic"], initial["idx"], initial["tier"])
        initial_quad = initial.get("quad")
        initial_quad_sha256 = canonical_sha256(initial_quad)
        initial_admission = initial.get("reference_admission")
        initial_verification = (
            initial_admission.get("verification")
            if isinstance(initial_admission, dict) else None
        )
        entry = {
            "topic": task[0],
            "idx": task[1],
            "tier": task[2],
            "quad": initial_quad,
            "quad_sha256": initial_quad_sha256,
            "initial_failure_kind": failure_kind,
            "initial_admitted": False,
            "initial_verification_success": False,
            "initial_admission": initial_admission,
            "initial_admission_result_sha256":
                canonical_sha256(initial_admission),
            "initial_verification_sha256":
                canonical_sha256(initial_verification),
            "attempts": [],
        }
        replacement = initial
        for round_index in range(1, max_rounds + 1):
            replacement = _run_task(task, timeout, verifier_image)
            replacement_quad = replacement.get("quad")
            replacement_quad_sha256 = canonical_sha256(replacement_quad)
            if replacement_quad_sha256 != initial_quad_sha256:
                raise RuntimeError(
                    "Axis-B infrastructure retry changed reference quad for "
                    f"{task[0]}:{task[1]}:{task[2]}")
            retry_admission = replacement.get("reference_admission")
            retry_verification = (
                retry_admission.get("verification")
                if isinstance(retry_admission, dict) else None
            )
            retry_admitted, retry_failure = _reference_verdict(replacement)
            entry["attempts"].append({
                "round": round_index,
                "quad": replacement_quad,
                "quad_sha256": replacement_quad_sha256,
                "failure_kind": retry_failure,
                "admitted": retry_admitted,
                "verification_success": (
                    isinstance(retry_verification, dict)
                    and retry_verification.get("success") is True
                ),
                "admission": retry_admission,
                "admission_result_sha256": canonical_sha256(retry_admission),
                "verification_sha256": canonical_sha256(retry_verification),
            })
            if retry_admitted or retry_failure not in \
                    REFERENCE_RETRYABLE_FAILURE_KINDS:
                break
        reconciled[result_index] = replacement
        entries.append(entry)
    retried_coordinates = {
        (entry["topic"], entry["idx"], entry["tier"])
        for entry in entries
    }
    evidence = {
        "profile": REFERENCE_RECONCILIATION_PROFILE,
        "max_rounds": max_rounds,
        "serial": True,
        "initial_failure_count": len(entries),
        "reconciled_count": sum(
            _reference_verdict(result)[0]
            for result in reconciled
            if (result["topic"], result["idx"], result["tier"])
            in retried_coordinates
        ),
        "entries": entries,
        "evidence_sha256": canonical_sha256(entries),
    }
    return reconciled, evidence


def _normalized_pair(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        " ".join(row["prompt"].split()),
        " ".join(row["chosen"].split()),
        " ".join(row["rejected"].split()),
    )


def _deduplicate_jsonl(path: Path) -> dict[str, int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    exact_seen: set[str] = set()
    normalized_seen: set[tuple[str, str, str]] = set()
    kept: list[dict[str, Any]] = []
    exact_drops = normalized_drops = 0
    for row in rows:
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
        if canonical in exact_seen:
            exact_drops += 1
            continue
        exact_seen.add(canonical)
        normalized = _normalized_pair(row)
        if normalized in normalized_seen:
            normalized_drops += 1
            continue
        normalized_seen.add(normalized)
        kept.append(row)
    tmp = path.with_suffix(path.suffix + ".dedup.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return {"converter_rows": len(rows), "exact_duplicate_drops": exact_drops,
            "normalized_duplicate_drops": normalized_drops, "pair_count": len(kept)}


def _distribution(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    dimensions = {"family": "topic", "tier": "tier", "failure_mode": "mode"}
    return {
        label: dict(sorted(Counter(str(row[key]) for row in rows).items()))
        for label, key in dimensions.items()
    }


def _audit_provenance(
    output: Path,
    contrasts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind each emitted pair back to one exact source contrast."""
    remaining = list(contrasts)
    accepted = []
    for line_number, line in enumerate(
            output.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        candidates = [contrast for contrast in remaining
                      if row.get("prompt") == contrast["prompt"]
                      and isinstance(row.get("rejected"), str)
                      and row["rejected"].endswith("\n" + contrast["code"])]
        if len(candidates) != 1:
            raise RuntimeError(
                f"pair {line_number} has {len(candidates)} source provenance matches")
        match = candidates[0]
        remaining.remove(match)
        accepted.append({key: match[key] for key in ("topic", "idx", "tier", "mode")})
    dropped = [{key: row[key] for key in ("topic", "idx", "tier", "mode")}
               for row in remaining]
    return accepted, dropped


def _audit_token_budget(path: Path, tokenizer, max_tokens: int) -> int:
    """Fail closed if an emitted preference can cross the training boundary."""
    largest = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt")
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if not all(isinstance(value, str) for value in (prompt, chosen, rejected)):
            raise RuntimeError(f"pair {line_number} has malformed preference text")
        pair_max = max(
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(chosen)),
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(rejected)),
        )
        if pair_max > max_tokens:
            raise RuntimeError(
                f"pair {line_number} exceeds exact token budget: {pair_max}>{max_tokens}")
        largest = max(largest, pair_max)
    return largest


def _load_converter():
    scripts = str(SCRIPTS)
    strict_c = str(ROOT / "strict_c_pipeline")
    for path in (scripts, strict_c):
        while path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    for name in tuple(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]
    return importlib.import_module(
        "src.generation.converter").convert_negatives_to_preference_jsonl


def _load_tokenizer(path: Path):
    """Load the held GEM tokenizer without importing either pipeline package."""
    spec = importlib.util.spec_from_file_location(
        "_axis_b_reasoning_tokenizer", ROOT / "gem_pipeline/tokenizer.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the Axis-B tokenizer implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ReasoningTokenizer.from_bytes(
        path.read_bytes(), source=str(path))


def _load_carry_spec_markers():
    """Load the strict-C marker carrier without activating a shared ``src``."""
    path = ROOT / "strict_c_pipeline/src/verification/spec_markers.py"
    spec = importlib.util.spec_from_file_location(
        "_axis_b_spec_markers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the strict-C marker carrier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.carry_spec_markers


def _materialize_held(
    tasks: list[tuple[int, int, int]],
    output: Path,
    workers: int,
    timeout: int,
    tokenizer_path: Path,
    seq_len: int,
    container_image: str,
    infrastructure_retries: int = 1,
    *,
    source_bindings: dict[str, Any],
    tokenizer_sha256: str,
) -> dict[str, Any]:
    tokenizer = _load_tokenizer(tokenizer_path)
    carry_spec_markers = _load_carry_spec_markers()
    verifier_posture, verifier_image = _resolve_verifier_posture(container_image)
    results = _collect_task_results(
        tasks,
        workers=workers,
        timeout=timeout,
        verifier_image=verifier_image,
    )
    results.sort(key=lambda row: (row["topic"], row["idx"], row["tier"]))
    results, reference_reconciliation = _reconcile_reference_infrastructure(
        results, timeout, verifier_image, infrastructure_retries)
    reference_evidence = _reference_admission_evidence(results)
    reference_admission = build_reference_admission_binding(
        reference_evidence, verifier_posture)

    source_rows = []
    source_contrasts = []
    raw_negatives = 0
    source_duplicate_drops = 0
    modes: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    families: Counter[str] = Counter()
    skips: Counter[str] = Counter()
    for result in results:
        unique = {}
        for negative in result["negatives"]:
            raw_negatives += 1
            key = json.dumps({k: negative.get(k) for k in
                              ("code", "spec_failure_mode", "verified_admitted")},
                             sort_keys=True, separators=(",", ":"))
            unique.setdefault(key, negative)
        source_duplicate_drops += len(result["negatives"]) - len(unique)
        quad = dict(result["quad"])
        quad["negatives"] = list(unique.values())
        source_rows.append({
            "quadruplet": quad,
            "verification": carry_spec_markers(
                dict(result["reference_admission"]["verification"]),
                result["reference_admission"],
            ),
        })
        families[str(result["topic"])] += len(unique)
        tiers[str(result["tier"])] += len(unique)
        for negative in unique.values():
            modes[str(negative["spec_failure_mode"])] += 1
            source_contrasts.append({
                "topic": result["topic"], "idx": result["idx"],
                "tier": result["tier"], "mode": negative["spec_failure_mode"],
                "prompt": quad["instruction"], "code": negative["code"],
            })
        for mode, reason, count in result["skipped"]:
            skips[f"{mode}|{reason}"] += count

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=output.parent,
                                     encoding="utf-8", delete=False) as handle:
        json.dump(source_rows, handle)
        source_path = Path(handle.name)
    try:
        converter_log = io.StringIO()
        with redirect_stdout(converter_log):
            converter_rows = _load_converter()(
                str(source_path), str(output), require_verification=True,
                tokenizer=tokenizer,
                token_budget=seq_len - TOKEN_HEADROOM)
    finally:
        source_path.unlink(missing_ok=True)
    converter_text = converter_log.getvalue()
    print(converter_text, end="")
    dedup = _deduplicate_jsonl(output)
    if converter_rows != dedup["converter_rows"]:
        raise RuntimeError("converter row count disagrees with emitted JSONL")
    accepted_provenance, dropped_provenance = _audit_provenance(
        output, source_contrasts)
    max_accepted_tokens = _audit_token_budget(
        output, tokenizer, seq_len - TOKEN_HEADROOM)

    unique_source_negatives = sum(
        len(row["quadruplet"]["negatives"]) for row in source_rows)
    budget_match = re.search(r"BUDGET: DROPPED (\d+) pair", converter_text)
    token_budget_drops = int(budget_match.group(1)) if budget_match else 0
    other_converter_drops = unique_source_negatives - dedup["converter_rows"] - token_budget_drops
    if other_converter_drops < 0:
        raise RuntimeError("converter drop accounting is inconsistent")
    if len(dropped_provenance) != token_budget_drops + other_converter_drops:
        raise RuntimeError("source provenance drop count disagrees with converter accounting")
    drop_reason = ("token_budget" if other_converter_drops == 0
                   else "converter_gate_unclassified")
    for row in dropped_provenance:
        row["reason"] = drop_reason
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "admission": dict(ADMISSION_CONTRACT),
        "scope": {"tasks": [list(task) for task in tasks], "task_count": len(tasks)},
        "reference_admission": reference_admission,
        "reference_reconciliation": reference_reconciliation,
        "token_budget_binding": {
            "tokenizer": _display_path(tokenizer_path),
            "tokenizer_sha256": tokenizer_sha256,
            "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
            "seq_len": seq_len,
            "headroom": TOKEN_HEADROOM,
            "max_tokens": seq_len - TOKEN_HEADROOM,
            "max_accepted_tokens": max_accepted_tokens,
        },
        "source_bindings": source_bindings,
        "positive_sample_count": len(source_rows),
        "raw_negative_count": raw_negatives,
        "source_duplicate_drops": source_duplicate_drops,
        **dedup,
        "token_budget_drops": token_budget_drops,
        "other_converter_gate_drops": other_converter_drops,
        "distribution": {"family": dict(sorted(families.items())),
                         "tier": dict(sorted(tiers.items())),
                         "failure_mode": dict(sorted(modes.items()))},
        "accepted_distribution": _distribution(accepted_provenance),
        "accepted_provenance": accepted_provenance,
        "converter_drop_distribution": _distribution(dropped_provenance),
        "converter_drops": dropped_provenance,
        "generator_skips": dict(sorted(skips.items())),
        "output": _display_path(output),
        "output_sha256": _sha256(output),
    }
    validate_manifest_authority(manifest, tasks)
    return manifest


def _require_singly_linked_snapshot(snapshot: Any, label: str) -> None:
    try:
        link_count = os.lstat(snapshot.source_path).st_nlink
    except OSError as exc:
        raise ValueError(f"{label} link identity could not be inspected") from exc
    if link_count != 1:
        raise ValueError(f"{label} must be a singly-linked regular file")
    snapshot.assert_unchanged()


def materialize(tasks: list[tuple[int, int, int]], output: Path,
                manifest_path: Path, workers: int, timeout: int,
                tokenizer_path: Path = DEFAULT_TOKENIZER,
                seq_len: int = DEFAULT_SEQ_LEN,
                container_image: str = DEFAULT_CONTAINER_IMAGE,
                infrastructure_retries: int = 1) -> dict[str, Any]:
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) \
            or seq_len <= TOKEN_HEADROOM:
        raise ValueError("Axis-B seq_len must be an integer above tokenizer headroom")
    canonical_tasks = list(canonical_axis_b_tasks(tasks))
    tokenizer_path = tokenizer_path.resolve()
    topics = {topic for topic, _idx, _tier in canonical_tasks}
    source_bindings = _source_bindings(canonical_tasks)
    with ExitStack() as stack:
        source_snapshots = []
        for path in axis_b_source_paths(ROOT, topics):
            relative = str(path.relative_to(ROOT))
            snapshot = stack.enter_context(snapshot_regular_file(
                path, label=f"Axis-B source {relative}"))
            _require_singly_linked_snapshot(snapshot, f"Axis-B source {relative}")
            if snapshot.sha256 != source_bindings["files"][relative]:
                raise ValueError(f"Axis-B source changed before capture: {relative}")
            source_snapshots.append(snapshot)
        tokenizer_snapshot = stack.enter_context(snapshot_regular_file(
            tokenizer_path, label="Axis-B tokenizer"))
        _require_singly_linked_snapshot(tokenizer_snapshot, "Axis-B tokenizer")
        manifest = _materialize_held(
            canonical_tasks,
            output,
            workers,
            timeout,
            tokenizer_path,
            seq_len,
            container_image,
            infrastructure_retries,
            source_bindings=source_bindings,
            tokenizer_sha256=tokenizer_snapshot.sha256,
        )
        if _source_bindings(canonical_tasks) != source_bindings:
            raise ValueError("Axis-B source closure changed during materialization")
        tokenizer_snapshot.assert_unchanged()
        for snapshot in source_snapshots:
            snapshot.assert_unchanged()

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic-start", type=int, default=56)
    parser.add_argument("--topic-end", type=int, default=103)
    parser.add_argument("--idx", type=int, action="append", default=None)
    parser.add_argument("--tier", type=int, action="append", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--infrastructure-retries", type=int, default=1,
        help="Serial retry rounds for exact verifier infrastructure failures.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument(
        "--container-image",
        default=os.getenv("STRICT_C_SANDBOX_IMAGE", DEFAULT_CONTAINER_IMAGE),
    )
    args = parser.parse_args()
    if args.topic_start > args.topic_end or args.workers < 1 \
            or args.timeout < 1 \
            or args.infrastructure_retries < 0:
        parser.error(
            "topic range must be ordered, workers and timeout positive, "
            "and retries nonnegative")
    indices = args.idx or [0]
    tiers = args.tier or list(range(4))
    if any(tier not in range(4) for tier in tiers):
        parser.error("tiers must be in 0..3")
    tasks = [(topic, idx, tier) for topic in range(args.topic_start, args.topic_end + 1)
             for idx in indices for tier in tiers]
    manifest = materialize(tasks, args.output.resolve(), args.manifest.resolve(),
                           args.workers, args.timeout,
                           args.tokenizer, args.seq_len, args.container_image,
                           args.infrastructure_retries)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
