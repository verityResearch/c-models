#!/usr/bin/env python3
"""Derive and certify the D68 repair-ready Axis-B holdout bundle."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
GEM_ROOT = ROOT / "gem_pipeline"
STRICT_C_ROOT = ROOT / "strict_c_pipeline"
for path in (ROOT, STRICT_C_ROOT, SCRIPTS, GEM_ROOT):
    while str(path) in sys.path:
        sys.path.remove(str(path))
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src_root_loader import activate_src_root  # noqa: E402
import axis_b_phase5_ab as axis_split  # noqa: E402
from checkpoint_metadata import snapshot_regular_file  # noqa: E402
import holdout_v2 as holdout  # noqa: E402
import materialize_validity_breadth_repairs as repairs  # noqa: E402
from tokenizer import ReasoningTokenizer  # noqa: E402
import validity_breadth_matrix as matrix  # noqa: E402

activate_src_root(str(STRICT_C_ROOT))

from src.verification.engine import (  # noqa: E402
    DEFAULT_CONTAINER_IMAGE,
    VerificationEngine,
    _distinct_expected_outputs,
    admit_c_quad,
)


BUNDLE_SCHEMA = "validity-breadth-axis-b-certificate-bundle-v2"
_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value: Any, *, indent: int | None = None) -> bytes:
    return (json.dumps(
        value,
        indent=indent,
        sort_keys=True,
        ensure_ascii=False,
    ) + "\n").encode("utf-8")


def _snapshot_bytes(snapshot: Any) -> bytes:
    with snapshot.open_binary() as handle:
        return handle.read()


def _inside_root(path: Path, *, label: str) -> Path:
    resolved = path.resolve(strict=False)
    try:
        if os.path.commonpath((str(ROOT.resolve()), str(resolved))) != str(ROOT.resolve()):
            raise ValueError(f"{label} must be inside the repository")
    except ValueError as exc:
        raise ValueError(f"{label} must be inside the repository") from exc
    return resolved


def _publish_directory(output_dir: Path, payloads: Mapping[str, bytes]) -> None:
    output_dir = _inside_root(output_dir, label="Axis-B certificate output")
    if not payloads or "manifest.json" not in payloads:
        raise ValueError("Axis-B certificate publication requires a completion manifest")
    if os.path.lexists(output_dir):
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        for name, payload in payloads.items():
            if Path(name).name != name or not name or not isinstance(payload, bytes):
                raise ValueError("Axis-B certificate publication entry is malformed")
            with (staging / name).open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        try:
            os.mkdir(output_dir, mode=0o700)
        except FileExistsError as exc:
            raise FileExistsError(
                f"output directory already exists: {output_dir}") from exc
        ordered = [name for name in payloads if name != "manifest.json"]
        ordered.append("manifest.json")
        for name in ordered:
            os.rename(staging / name, output_dir / name)
        directory_fd = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _resolve_verifier_posture(container_image: str) -> tuple[dict[str, Any], str]:
    inspect = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", container_image],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    image_digest = inspect.stdout.strip()
    if inspect.returncode or _IMAGE_RE.fullmatch(image_digest) is None:
        raise RuntimeError(
            "Axis-B certification cannot resolve the sandbox image: "
            + (inspect.stderr.strip() or image_digest or "no image digest"))
    compiler = subprocess.run(
        ["docker", "run", "--rm", "--pull=never", image_digest,
         "gcc", "-dumpfullversion", "-dumpversion"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    version = compiler.stdout.strip()
    if compiler.returncode or not version or not version.split(".", 1)[0].isdigit():
        raise RuntimeError(
            "Axis-B certification cannot authenticate sandbox GCC: "
            + (compiler.stderr.strip() or version or "no compiler version"))
    gcc_major = int(version.split(".", 1)[0])
    probe = VerificationEngine(container_mode=True, container_image=image_digest)
    mode, _host_cc = probe._verdict_toolchain()
    if mode != "container" or gcc_major != 13:
        raise RuntimeError("Axis-B certification requires the GCC-13 Docker lane")
    return ({
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": image_digest,
        "gcc_major": gcc_major,
        "c_standard": "c11",
        "compile_flags": list(matrix.REQUIRED_GCC_FLAGS),
        "sanitizers": ["address", "undefined"],
        "bound_execution_checks": True,
    }, image_digest)


def _retryable_infrastructure_kind(result: Mapping[str, Any]) -> str | None:
    """Return an exact retryable kind only from a coherent failed verdict."""
    verification = result.get("verification")
    if not isinstance(verification, Mapping) \
            or result.get("admitted") is not False \
            or verification.get("success") is not False:
        return None
    failure_kind = verification.get("failure_kind")
    if failure_kind in repairs.CERTIFICATION_RETRYABLE_FAILURE_KINDS:
        repairs._validate_admission_payload(
            result,
            outcome="retryable_reference_infrastructure",
            label="Axis-B retryable reference result",
        )
        return str(failure_kind)
    return None


def _json_mapping_snapshot(value: Any, *, label: str) -> dict[str, Any]:
    """Take an immutable JSON-value snapshot of verifier-controlled evidence."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    try:
        payload = json.dumps(
            dict(value), ensure_ascii=False, allow_nan=False,
            separators=(",", ":"), sort_keys=True,
        )
        snapshot = json.loads(payload)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not canonical JSON evidence") from exc
    if not isinstance(snapshot, dict):
        raise ValueError(f"{label} must be an object")
    return snapshot


def _attempt_quads(
    row: Mapping[str, Any],
    quad: Mapping[str, Any],
    precommit_entry: Mapping[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Open one sealed precommit and return detached exact admission inputs."""
    provenance = dict(row["provenance"])
    case_id = repairs._case_id(provenance)
    expected_reference, expected_rejected = repairs._case_quads(row, quad)
    expected = {
        "case_id": case_id,
        "provenance": provenance,
        "reference_quad": expected_reference,
        "reference_quad_sha256": repairs._quad_sha256(expected_reference),
        "rejected_quad": expected_rejected,
        "rejected_quad_sha256": repairs._quad_sha256(expected_rejected),
    }
    if dict(precommit_entry) != expected:
        raise ValueError(f"Axis-B case {case_id} precommit is stale")
    reference_quad = _json_mapping_snapshot(
        expected_reference, label=f"Axis-B case {case_id} reference quad")
    rejected_quad = _json_mapping_snapshot(
        expected_rejected, label=f"Axis-B case {case_id} rejected quad")
    return case_id, reference_quad, rejected_quad


def _attempt_evidence(
    *,
    round_index: int,
    retry_sequence: int | None,
    case_id: str,
    certification_context_sha256: str,
    reference_quad: Mapping[str, Any],
    rejected_quad: Mapping[str, Any],
    reference_result: Mapping[str, Any],
    rejected_result: Mapping[str, Any],
    outcome: str,
    reference_failure_kind: str | None,
) -> dict[str, Any]:
    """Bind both raw admission results for one complete two-sided attempt."""
    reference_snapshot = dict(reference_result)
    rejected_snapshot = dict(rejected_result)
    reference_verification = holdout._object(
        reference_snapshot.get("verification"),
        f"Axis-B case {case_id} reference verification",
    )
    rejected_verification = holdout._object(
        rejected_snapshot.get("verification"),
        f"Axis-B case {case_id} rejected verification",
    )
    return {
        "round": round_index,
        "retry_sequence": retry_sequence,
        "case_id": case_id,
        "certification_context_sha256": holdout._sha256(
            certification_context_sha256,
            "Axis-B attempt certification context",
        ),
        "reference_quad_sha256": repairs._quad_sha256(reference_quad),
        "rejected_quad_sha256": repairs._quad_sha256(rejected_quad),
        "reference_result": reference_snapshot,
        "reference_result_sha256": holdout._canonical_sha256(
            reference_snapshot),
        "reference_verification_sha256": holdout._canonical_sha256(
            reference_verification),
        "rejected_result": rejected_snapshot,
        "rejected_result_sha256": holdout._canonical_sha256(
            rejected_snapshot),
        "rejected_verification_sha256": holdout._canonical_sha256(
            rejected_verification),
        "outcome": outcome,
        "reference_failure_kind": reference_failure_kind,
    }


def _run_certification_attempt(
    row: Mapping[str, Any],
    quad: Mapping[str, Any],
    *,
    precommit_entry: Mapping[str, Any],
    certification_context_sha256: str,
    verifier_factory: Callable[[], Any],
    admission_fn: Callable[..., Mapping[str, Any]] = admit_c_quad,
    round_index: int = 0,
    retry_sequence: int | None = None,
) -> dict[str, Any]:
    """Run one atomic reference-plus-negative D68 certification attempt."""
    if isinstance(round_index, bool) or not isinstance(round_index, int) \
            or round_index < 0:
        raise ValueError("Axis-B certification round must be nonnegative")
    if round_index == 0:
        if retry_sequence is not None:
            raise ValueError("Axis-B initial attempt cannot have a retry sequence")
    elif isinstance(retry_sequence, bool) \
            or not isinstance(retry_sequence, int) or retry_sequence < 1:
        raise ValueError("Axis-B retry attempt requires a positive sequence")

    case_id, reference_quad, rejected_quad = _attempt_quads(
        row, quad, precommit_entry)
    certification_context_sha256 = holdout._sha256(
        certification_context_sha256,
        f"Axis-B case {case_id} attempt certification context",
    )
    reference_quad_sha256 = repairs._quad_sha256(reference_quad)
    rejected_quad_sha256 = repairs._quad_sha256(rejected_quad)
    verifier = verifier_factory()
    reference_result = _json_mapping_snapshot(
        admission_fn(verifier, reference_quad, require_citation=False),
        label=f"Axis-B case {case_id} reference result",
    )
    if repairs._quad_sha256(reference_quad) != reference_quad_sha256 \
            or repairs._quad_sha256(rejected_quad) != rejected_quad_sha256:
        raise RuntimeError(
            f"Axis-B case {case_id} admission mutated its sealed quad")
    rejected_result = _json_mapping_snapshot(
        admission_fn(verifier, rejected_quad, require_citation=False),
        label=f"Axis-B case {case_id} rejected result",
    )
    if repairs._quad_sha256(reference_quad) != reference_quad_sha256 \
            or repairs._quad_sha256(rejected_quad) != rejected_quad_sha256:
        raise RuntimeError(
            f"Axis-B case {case_id} admission mutated its sealed quad")

    repairs._validate_admission_payload(
        rejected_result,
        outcome="negative_success",
        label=f"Axis-B case {case_id} rejected result",
    )

    reference_verification = holdout._object(
        reference_result.get("verification"),
        f"Axis-B case {case_id} reference verification")
    reference_failure = _retryable_infrastructure_kind(reference_result)
    if reference_result.get("admitted") is True:
        repairs._validate_admission_payload(
            reference_result,
            outcome="reference_success",
            label=f"Axis-B case {case_id} reference result",
            expected_discrimination_strength=_distinct_expected_outputs(
                str(reference_quad["testbench"])),
        )
        outcome = "success"
        reference_failure = None
    elif reference_failure is not None:
        outcome = "retryable_reference_infrastructure"
    else:
        raise ValueError(
            f"Axis-B case {case_id} reference was not admitted "
            f"(failure_kind={reference_verification.get('failure_kind')!r})")

    return _attempt_evidence(
        round_index=round_index,
        retry_sequence=retry_sequence,
        case_id=case_id,
        certification_context_sha256=certification_context_sha256,
        reference_quad=reference_quad,
        rejected_quad=rejected_quad,
        reference_result=reference_result,
        rejected_result=rejected_result,
        outcome=outcome,
        reference_failure_kind=reference_failure,
    )


def _entry_from_attempt(
    row: Mapping[str, Any],
    quad: Mapping[str, Any],
    attempt: Mapping[str, Any],
    *,
    certification_context_sha256: str,
) -> dict[str, Any]:
    """Construct one final entry only from a complete successful attempt."""
    certification_context_sha256 = holdout._sha256(
        certification_context_sha256,
        "Axis-B entry certification context",
    )
    provenance = dict(row["provenance"])
    case_id = repairs._case_id(provenance)
    if attempt.get("case_id") != case_id \
            or attempt.get("certification_context_sha256") != \
                certification_context_sha256 \
            or attempt.get("outcome") != "success":
        raise ValueError(f"Axis-B case {case_id} lacks a successful final attempt")
    reference_quad, rejected_quad = repairs._case_quads(row, quad)
    reference_result = holdout._object(
        attempt.get("reference_result"),
        f"Axis-B case {case_id} final reference result",
    )
    rejected_result = holdout._object(
        attempt.get("rejected_result"),
        f"Axis-B case {case_id} final rejected result",
    )
    reference_verification = holdout._object(
        reference_result.get("verification"),
        f"Axis-B case {case_id} reference verification",
    )
    rejected_verification = holdout._object(
        rejected_result.get("verification"),
        f"Axis-B case {case_id} rejected verification",
    )
    repairs._validate_admission_payload(
        reference_result, outcome="reference_success",
        label=f"Axis-B case {case_id} final reference result",
        expected_discrimination_strength=_distinct_expected_outputs(
            str(reference_quad["testbench"])))
    repairs._validate_admission_payload(
        rejected_result, outcome="negative_success",
        label=f"Axis-B case {case_id} final rejected result")
    prompt = str(row["prompt"])
    reference = str(row["reference_code"])
    rejected = str(row["rejected_code"])
    testbench = str(quad["testbench"])

    oracle_evidence = {
        "case_id": case_id,
        "certification_context_sha256": certification_context_sha256,
        "testbench_sha256": repairs._sha256_text(testbench),
        "testbench_byte_length": len(testbench.encode("utf-8")),
        "model_visible_fields": ["prompt"],
    }
    admitted_evidence = {
        "case_id": case_id,
        "certification_context_sha256": certification_context_sha256,
        "quad_sha256": repairs._quad_sha256(reference_quad),
        "admitted": True,
        "verification": dict(reference_verification),
        "verification_sha256": attempt["reference_verification_sha256"],
        "admission_result_sha256": attempt["reference_result_sha256"],
    }
    rejected_evidence = {
        "case_id": case_id,
        "certification_context_sha256": certification_context_sha256,
        "quad_sha256": repairs._quad_sha256(rejected_quad),
        "admitted": False,
        "verification": dict(rejected_verification),
        "verification_sha256": attempt["rejected_verification_sha256"],
        "admission_result_sha256": attempt["rejected_result_sha256"],
    }
    entry = {
        "case_id": case_id,
        "certification_context_sha256": certification_context_sha256,
        "provenance": provenance,
        "prompt_sha256": repairs._sha256_text(prompt),
        "reference_code_sha256": repairs._sha256_text(reference),
        "rejected_code_sha256": repairs._sha256_text(rejected),
        "testbench_sha256": oracle_evidence["testbench_sha256"],
        "oracle": {
            "kind": "hidden_deterministic",
            "evidence": oracle_evidence,
            "evidence_sha256": holdout._canonical_sha256(oracle_evidence),
        },
        "reference_admission": {
            "admitted": True,
            "contract": "admit_c_quad_current",
            "evidence": admitted_evidence,
            "evidence_sha256": holdout._canonical_sha256(admitted_evidence),
        },
        "rejected_verification": {
            "admitted": False,
            "conclusive": True,
            "contract": "admit_c_quad_current",
            "failure_kind": repairs.CONCLUSIVE_REPAIR_FAILURE_KIND,
            "evidence": rejected_evidence,
            "evidence_sha256": holdout._canonical_sha256(rejected_evidence),
        },
    }
    return entry


def _certify_entry(
    row: Mapping[str, Any],
    quad: Mapping[str, Any],
    *,
    certification_context_sha256: str,
    verifier_factory: Callable[[], Any],
    admission_fn: Callable[..., Mapping[str, Any]] = admit_c_quad,
) -> dict[str, Any]:
    """Certify one case without retry; retained as the focused unit boundary."""
    precommit = repairs._certification_precommit(
        [row], {(
            int(row["provenance"]["topic"]),
            int(row["provenance"]["idx"]),
            int(row["provenance"]["tier"]),
        ): quad})
    attempt = _run_certification_attempt(
        row, quad, precommit_entry=precommit["entries"][0],
        certification_context_sha256=certification_context_sha256,
        verifier_factory=verifier_factory,
        admission_fn=admission_fn,
    )
    return _entry_from_attempt(
        row, quad, attempt,
        certification_context_sha256=certification_context_sha256)


def _certify_rows(
    rows: Sequence[Mapping[str, Any]],
    quads: Mapping[tuple[int, int, int], Mapping[str, Any]],
    *,
    certification_context_sha256: str,
    verifier_factory: Callable[[], Any],
    admission_fn: Callable[..., Mapping[str, Any]],
    workers: int,
    precommit: Mapping[str, Any],
    progress_fn: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Certify all initial cases, then complete bounded two-sided retries."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("Axis-B certificate workers must be a positive integer")
    expected_precommit = repairs._certification_precommit(rows, quads)
    if dict(precommit) != expected_precommit:
        raise ValueError("Axis-B certificate precommit is stale")
    precommit_entries = holdout._array(
        precommit.get("entries"), "Axis-B certificate precommit entries")

    initial_attempts: list[dict[str, Any] | None] = [None] * len(rows)
    terminal_failures: list[tuple[int, Exception]] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _run_certification_attempt,
                row,
                quads[(
                    int(row["provenance"]["topic"]),
                    int(row["provenance"]["idx"]),
                    int(row["provenance"]["tier"]),
                )],
                precommit_entry=precommit_entries[index],
                certification_context_sha256=certification_context_sha256,
                verifier_factory=verifier_factory,
                admission_fn=admission_fn,
                round_index=0,
            ): index
            for index, row in enumerate(rows)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                attempt = future.result()
            except Exception as exc:
                terminal_failures.append((index, exc))
                continue
            initial_attempts[index] = attempt
            if attempt["outcome"] == "success":
                completed += 1
                if progress_fn is not None:
                    progress_fn(completed, len(rows))

    if terminal_failures:
        terminal_failures.sort(key=lambda item: item[0])
        raise terminal_failures[0][1]
    if any(attempt is None for attempt in initial_attempts):
        raise RuntimeError("Axis-B certification lost an initial attempt")
    initial = [
        attempt for attempt in initial_attempts if attempt is not None]
    pending = [
        index for index, attempt in enumerate(initial)
        if attempt["outcome"] == "retryable_reference_infrastructure"
    ]

    retries: list[dict[str, Any]] = []
    final_attempts = list(initial)
    global_sequence = 0
    for index in pending:
        row = rows[index]
        provenance = dict(row["provenance"])
        group = (
            int(provenance["topic"]),
            int(provenance["idx"]),
            int(provenance["tier"]),
        )
        for round_index in range(
                1, repairs.CERTIFICATION_MAX_RETRIES_AFTER_INITIAL + 1):
            global_sequence += 1
            attempt = _run_certification_attempt(
                row, quads[group],
                precommit_entry=precommit_entries[index],
                certification_context_sha256=certification_context_sha256,
                verifier_factory=verifier_factory,
                admission_fn=admission_fn,
                round_index=round_index,
                retry_sequence=global_sequence,
            )
            retries.append(attempt)
            final_attempts[index] = attempt
            if attempt["outcome"] == "success":
                completed += 1
                if progress_fn is not None:
                    progress_fn(completed, len(rows))
                break
        if final_attempts[index]["outcome"] != "success":
            last = final_attempts[index]
            raise RuntimeError(
                "Axis-B case "
                f"{last['case_id']} exhausted "
                f"{repairs.CERTIFICATION_MAX_RETRIES_AFTER_INITIAL} "
                "complete two-sided infrastructure retries "
                f"({last['reference_failure_kind']})")

    entries = []
    final_joins = []
    for index, (row, attempt) in enumerate(zip(rows, final_attempts)):
        provenance = dict(row["provenance"])
        group = (
            int(provenance["topic"]), int(provenance["idx"]),
            int(provenance["tier"]),
        )
        entry = _entry_from_attempt(
            row, quads[group], attempt,
            certification_context_sha256=certification_context_sha256)
        entries.append(entry)
        final_joins.append({
            "case_id": attempt["case_id"],
            "source": "initial" if attempt["round"] == 0 else "retry",
            "round": attempt["round"],
            "retry_sequence": attempt["retry_sequence"],
            "attempt_sha256": holdout._canonical_sha256(attempt),
            "reference_result_sha256": attempt["reference_result_sha256"],
            "rejected_result_sha256": attempt["rejected_result_sha256"],
            "reference_admission_evidence_sha256":
                entry["reference_admission"]["evidence_sha256"],
            "rejected_verification_evidence_sha256":
                entry["rejected_verification"]["evidence_sha256"],
        })

    reconciliation_payload = {
        "profile": repairs.CERTIFICATION_RECONCILIATION_PROFILE,
        "allowed_reference_failure_kinds": sorted(
            repairs.CERTIFICATION_RETRYABLE_FAILURE_KINDS),
        "max_retries_after_initial":
            repairs.CERTIFICATION_MAX_RETRIES_AFTER_INITIAL,
        "serial_retries": True,
        "initial_case_count": len(rows),
        "precommit": dict(precommit),
        "initial_attempts": initial,
        "retried_case_ids": [initial[index]["case_id"] for index in pending],
        "retries": retries,
        "final_joins": final_joins,
    }
    reconciliation = {
        **reconciliation_payload,
        "evidence_sha256": holdout._canonical_sha256(
            reconciliation_payload),
    }
    return entries, reconciliation


def build_bundle(
    *,
    parent_output_path: Path,
    parent_manifest_path: Path,
    output_dir: Path,
    workers: int = 4,
    container_image: str = DEFAULT_CONTAINER_IMAGE,
    progress_fn: Callable[[int, int], None] | None = None,
    reconstruct: Callable[[tuple[int, int, int]], Mapping[str, Any]] =
        repairs._reconstruct_quad,
    admission_fn: Callable[..., Mapping[str, Any]] = admit_c_quad,
    verifier_posture_fn: Callable[[str], tuple[dict[str, Any], str]] =
        _resolve_verifier_posture,
) -> dict[str, Any]:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("Axis-B certificate workers must be a positive integer")
    parent_output_path = parent_output_path.resolve(strict=False)
    parent_manifest_path = parent_manifest_path.resolve(strict=False)
    if parent_output_path == parent_manifest_path:
        raise ValueError("Axis-B parent output and manifest must be distinct")
    output_dir = _inside_root(output_dir, label="Axis-B certificate output")

    with ExitStack() as stack:
        parent_snapshot = stack.enter_context(snapshot_regular_file(
            parent_output_path, label="Axis-B certificate parent output"))
        manifest_snapshot = stack.enter_context(snapshot_regular_file(
            parent_manifest_path, label="Axis-B certificate parent manifest"))
        holdout._require_singly_linked(parent_snapshot, "Axis-B certificate parent output")
        holdout._require_singly_linked(
            manifest_snapshot, "Axis-B certificate parent manifest")
        parent_bytes = _snapshot_bytes(parent_snapshot)
        parent_manifest = holdout._object(
            holdout._json(manifest_snapshot, "Axis-B certificate parent manifest"),
            "Axis-B certificate parent manifest",
        )
        parent_rows = repairs._jsonl_records(
            parent_bytes, "Axis-B certificate parent output")
        budget = repairs._token_budget_binding(
            parent_manifest.get("token_budget_binding"),
            "Axis-B certificate parent token budget",
        )
        tokenizer_path = _inside_root(
            ROOT / str(budget["tokenizer"]), label="Axis-B certificate tokenizer")
        if tokenizer_path in {parent_output_path, parent_manifest_path}:
            raise ValueError("Axis-B certificate tokenizer aliases a parent input")
        tokenizer_snapshot = stack.enter_context(snapshot_regular_file(
            tokenizer_path, label="Axis-B certificate tokenizer"))
        holdout._require_singly_linked(tokenizer_snapshot, "Axis-B certificate tokenizer")
        if tokenizer_snapshot.sha256 != budget["tokenizer_sha256"]:
            raise ValueError("Axis-B certificate tokenizer digest is stale")
        tokenizer = ReasoningTokenizer.from_bytes(
            _snapshot_bytes(tokenizer_snapshot), source=tokenizer_snapshot.source_path)
        axis_split._validate_prebuilt_axis_b_manifest(
            io.StringIO(json.dumps(parent_manifest)),
            preference_sha256=parent_snapshot.sha256,
            pair_count=len(parent_rows),
            tokenizer_sha256=tokenizer_snapshot.sha256,
            token_budget=int(budget["max_tokens"]),
            preference_pairs=[dict(row) for row in parent_rows],
            tokenizer=tokenizer,
        )

        snapshots = [parent_snapshot, manifest_snapshot, tokenizer_snapshot]
        snapshots.extend(repairs._validate_source_bindings(
            parent_manifest, stack=stack))
        implementation_paths = repairs._certificate_implementation_paths()
        if implementation_paths.get("certificate_builder_sha256") != \
                Path(__file__).absolute():
            raise ValueError("Axis-B certificate builder identity is stale")
        implementation_sha256: dict[str, str] = {}
        for field, path in implementation_paths.items():
            snapshot = stack.enter_context(snapshot_regular_file(
                path, label=f"Axis-B certificate implementation {field}"))
            holdout._require_singly_linked(
                snapshot, f"Axis-B certificate implementation {field}")
            implementation_sha256[field] = snapshot.sha256
            snapshots.append(snapshot)

        derived = axis_split.derive_grouped_artifacts(
            [dict(row) for row in parent_rows],
            parent_manifest,
            parent_manifest_sha256=manifest_snapshot.sha256,
            tokenizer=tokenizer,
            fraction=0.2,
            seed=0,
            repair_ready=True,
            tokenizer_sha256=tokenizer_snapshot.sha256,
            seq_len=int(budget["seq_len"]),
        )
        train_bytes = bytes(derived["train_bytes"])
        holdout_bytes = bytes(derived["holdout_bytes"])
        train_manifest_bytes = _json_bytes(derived["train_manifest"])
        holdout_manifest_bytes = _json_bytes(derived["holdout_manifest"])
        held_rows = repairs._holdout_rows(
            holdout_bytes,
            holdout._object(
                json.loads(holdout_manifest_bytes), "Axis-B derived holdout manifest"),
            require_repair_ready=True,
        )
        groups = sorted({
            (int(row["provenance"]["topic"]),
             int(row["provenance"]["idx"]),
             int(row["provenance"]["tier"]))
            for row in held_rows
        })
        quads = {group: dict(reconstruct(group)) for group in groups}
        precommit = repairs._certification_precommit(held_rows, quads)
        reconciliation_policy = repairs._certification_reconciliation_policy(
            str(precommit["aggregate_sha256"]))
        verifier, image_digest = verifier_posture_fn(container_image)
        repairs._validate_verifier(verifier)
        certification_context = repairs._certification_context(
            parent_output_sha256=parent_snapshot.sha256,
            parent_manifest_sha256=manifest_snapshot.sha256,
            holdout_sha256=_sha256_bytes(holdout_bytes),
            holdout_manifest_sha256=_sha256_bytes(holdout_manifest_bytes),
            implementation=implementation_sha256,
            verifier=verifier,
            reconciliation_policy=reconciliation_policy,
        )
        certification_context_sha256 = holdout._canonical_sha256(
            certification_context)
        entries, infrastructure_reconciliation = _certify_rows(
            held_rows,
            quads,
            certification_context_sha256=certification_context_sha256,
            verifier_factory=lambda: VerificationEngine(
                container_mode=True, container_image=image_digest),
            admission_fn=admission_fn,
            workers=workers,
            precommit=precommit,
            progress_fn=progress_fn,
        )
        certificate = {
            "schema": repairs.CERTIFICATE_SCHEMA,
            "holdout_sha256": _sha256_bytes(holdout_bytes),
            "holdout_manifest_sha256": _sha256_bytes(holdout_manifest_bytes),
            "parent_output_sha256": parent_snapshot.sha256,
            "parent_manifest_sha256": manifest_snapshot.sha256,
            "implementation": implementation_sha256,
            "verifier": verifier,
            "certification_context": certification_context,
            "certification_context_sha256": certification_context_sha256,
            "infrastructure_reconciliation": infrastructure_reconciliation,
            "entries": entries,
        }
        repairs._validate_certification_context(
            certificate, certification_context)
        validated_entries = repairs._certificate_entries(
            certificate,
            held_rows,
            quads,
            certification_context_sha256=certification_context_sha256,
        )
        repairs._validate_certificate_reconciliation(
            certificate.get("infrastructure_reconciliation"),
            held_rows,
            quads,
            validated_entries,
            certification_context_sha256=certification_context_sha256,
        )
        certificate_bytes = _json_bytes(certificate, indent=2)
        split = holdout._object(derived["split"], "Axis-B derived repair-ready split")
        selection = holdout._object(
            split.get("repair_selection"), "Axis-B derived repair selection")
        bundle_manifest = {
            "schema": BUNDLE_SCHEMA,
            "source": {
                "parent_output_sha256": parent_snapshot.sha256,
                "parent_manifest_sha256": manifest_snapshot.sha256,
                "tokenizer_sha256": tokenizer_snapshot.sha256,
                "source_binding_profile": repairs.SOURCE_BINDING_PROFILE,
                "source_binding_aggregate_sha256": parent_manifest[
                    "source_bindings"]["aggregate_sha256"],
                **implementation_sha256,
                "certification_context_sha256": certification_context_sha256,
                "certificate_schema": repairs.CERTIFICATE_SCHEMA,
                "certification_reconciliation_profile":
                    repairs.CERTIFICATION_RECONCILIATION_PROFILE,
                "certification_precommit_aggregate_sha256":
                    precommit["aggregate_sha256"],
            },
            "verifier": verifier,
            "split": {
                "schema": split["schema"],
                "train_rows": split["train_rows"],
                "train_groups": split["train_groups"],
                "holdout_rows": split["holdout_rows"],
                "holdout_groups": split["holdout_groups"],
                "churn_initial_lower_bound":
                    selection["churn_initial_lower_bound"],
                "infeasible_churn_levels":
                    selection["infeasible_churn_levels"],
                "churn_proved_minimum": selection["churn_proved_minimum"],
                "churn_optimal": selection["churn_optimal"],
                "selected_case_ids_sha256": holdout._canonical_sha256(
                    selection["selected_case_ids"]),
            },
            "artifacts": {
                "axis_b.train.jsonl": {
                    "sha256": _sha256_bytes(train_bytes),
                    "rows": split["train_rows"],
                },
                "axis_b.train.manifest.json": {
                    "sha256": _sha256_bytes(train_manifest_bytes),
                },
                "axis_b.holdout.jsonl": {
                    "sha256": _sha256_bytes(holdout_bytes),
                    "rows": split["holdout_rows"],
                },
                "axis_b.holdout.manifest.json": {
                    "sha256": _sha256_bytes(holdout_manifest_bytes),
                },
                "certificate.json": {
                    "sha256": _sha256_bytes(certificate_bytes),
                    "entries": len(held_rows),
                    "schema": repairs.CERTIFICATE_SCHEMA,
                    "reconciliation_profile":
                        repairs.CERTIFICATION_RECONCILIATION_PROFILE,
                    "reconciliation_evidence_sha256":
                        infrastructure_reconciliation["evidence_sha256"],
                    "precommit_aggregate_sha256":
                        precommit["aggregate_sha256"],
                },
            },
        }
        manifest_bytes = _json_bytes(bundle_manifest, indent=2)
        for snapshot in snapshots:
            snapshot.assert_unchanged()
        _publish_directory(output_dir, {
            "axis_b.train.jsonl": train_bytes,
            "axis_b.train.manifest.json": train_manifest_bytes,
            "axis_b.holdout.jsonl": holdout_bytes,
            "axis_b.holdout.manifest.json": holdout_manifest_bytes,
            "certificate.json": certificate_bytes,
            "manifest.json": manifest_bytes,
        })
    return bundle_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-output", type=Path, required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--container-image",
        default=os.getenv("STRICT_C_SANDBOX_IMAGE", DEFAULT_CONTAINER_IMAGE),
    )
    args = parser.parse_args(argv)
    result = build_bundle(
        parent_output_path=args.parent_output,
        parent_manifest_path=args.parent_manifest,
        output_dir=args.output_dir,
        workers=args.workers,
        container_image=args.container_image,
        progress_fn=lambda completed, total: print(
            f"certified {completed}/{total}", flush=True),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
