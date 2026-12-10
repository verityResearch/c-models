"""Phase 0 baseline harness for execution-conditioned test evolution.

This module measures today's admit/reject behavior before any iterative
test-evolution enforcement is added. It is intentionally a read-only harness:
it records which samples the current gate rejects and why, giving later phases a
fixed denominator for yield-delta measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import json
import os
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Sequence


REPORT_SCHEMA = "strict-c-current-verifier-baseline-v2"
CHECKPOINT_SCHEMA = "strict-c-current-verifier-baseline-checkpoint-v3"
DEFAULT_CHECKPOINT_EVERY = 25
_SELECTION_SEED = "current-verifier-prefix-v1"
_F6_INFRA_FAILURE_KINDS = frozenset({"forced_edge_infrastructure_error"})
_NARROWING_FAILURE_KINDS = frozenset({"spec_overflow_narrowing_quarantined"})
_AUDIT_QUAD_FIELDS = ("instruction", "reasoning", "code", "testbench")


def _sample_id(sample: Dict[str, Any], index: int) -> str:
    value = sample.get("id") or sample.get("topic") or sample.get("name")
    return str(value) if value else f"sample_{index}"


def _quad(sample: Dict[str, Any]) -> Dict[str, Any]:
    quad = sample.get("quadruplet", sample)
    return quad if isinstance(quad, dict) else {}


def curated_phase0_corpus() -> List[Dict[str, Any]]:
    """Small known-good / known-weak corpus for the Phase 0 yield baseline."""
    return [
        {
            "id": "known_good_add",
            "quadruplet": {
                "instruction": "Implement add.",
                "reasoning": "The function returns the sum for each tested input.",
                "code": "int add(int a, int b) { return a + b; }",
                "testbench": (
                    "#include <assert.h>\n"
                    "int add(int,int);\n"
                    "int main(void) { assert(add(2,3)==5); "
                    "assert(add(-1,1)==0); return 0; }\n"
                ),
            },
        },
        {
            "id": "known_weak_constant",
            "quadruplet": {
                "instruction": "Implement add.",
                "reasoning": "The function is claimed to add, but ignores inputs.",
                "code": "int add(int a, int b) { (void)a; (void)b; return 5; }",
                "testbench": (
                    "#include <assert.h>\n"
                    "int add(int,int);\n"
                    "int main(void) { assert(add(2,3)==5); return 0; }\n"
                ),
            },
        },
    ]


def run_baseline(
    samples: Iterable[Dict[str, Any]],
    admit_fn: Callable[[Any, Dict[str, Any]], Dict[str, Any]],
    *,
    verifier: Any,
) -> Dict[str, Any]:
    """Run the current admit gate over samples and record the reject set."""
    rejects: List[Dict[str, Any]] = []
    total = admitted = 0
    for index, sample in enumerate(samples):
        total += 1
        sid = _sample_id(sample, index)
        result = admit_fn(verifier, _quad(sample))
        if result.get("admitted"):
            admitted += 1
            continue
        details = _reject_details(result)
        rejects.append({
            "id": sid,
            "failure_kind": details["failure_kind"],
            "errors": details["errors"],
        })
    return {
        "total": total,
        "admitted": admitted,
        "rejected": len(rejects),
        "reject_ids": [item["id"] for item in rejects],
        "rejects": rejects,
    }


def _reject_details(result: Dict[str, Any]) -> Dict[str, Any]:
    verification = result.get("verification")
    reasoning = result.get("reasoning")
    adequacy = result.get("adequacy")
    for source in (verification, reasoning, adequacy):
        if not isinstance(source, dict):
            continue
        errors = source.get("errors")
        if errors:
            return {
                "failure_kind": source.get("failure_kind", "rejected"),
                "errors": list(errors),
            }
    return {
        "failure_kind": result.get("failure_kind", "rejected"),
        "errors": list(result.get("errors") or []),
    }


def _load_samples(path: str) -> List[Dict[str, Any]]:
    """Load and exclude protected identities before either audit selects rows."""
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    scripts = os.path.join(repo, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    if TYPE_CHECKING:
        from scripts.verified_dataset_io import load_verified_dataset
        from scripts.strict_c_holdout_guard import assert_strict_c_holdout_disjoint
    else:
        from verified_dataset_io import load_verified_dataset
        from strict_c_holdout_guard import assert_strict_c_holdout_disjoint

    samples = load_verified_dataset(path)
    # Admission envelopes check this themselves; legacy arrays/wrappers do not.
    # Guard the entire input before a prefix/hash selection can hide overlap.
    assert_strict_c_holdout_disjoint(samples, source=f"audit corpus {path}")
    return samples


def _verifier_for(trusted: bool, engine_cls: Callable[..., Any]) -> Any:
    """Build the gate verifier for the baseline replay, keyed by trust.

    The curated Phase-0 corpus is hand-written trusted fixtures, so it runs on the host
    (``container_mode=False``) -- this is what makes the "hermetic" baseline runnable in a
    non-Docker CI lane. A replayed ``--dataset`` is untrusted LLM output, so it MUST stay
    sandboxed (``container_mode=True``): its code is compiled + executed and a malicious
    ``#include``/exec would otherwise run on the host. Never host-run untrusted input.
    """
    return engine_cls(container_mode=not trusted)


def _yield_helpers() -> Any:
    """Import the hardened audit helpers only after this module is initialized.

    ``evolvecoder_yield_delta`` imports the small Phase-0 APIs above through its
    worker harness.  A module-level import here would therefore create a cycle.
    Keeping this boundary lazy also leaves ``run_baseline`` usable on its own.
    """
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    scripts = os.path.join(repo, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module("audits.evolvecoder_yield_delta")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _select_baseline_rows(
    samples: Sequence[Dict[str, Any]],
    *,
    limit: int | None,
    yd: Any,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select a stable prefix while retaining content-bound helper identities."""
    selected, base = yd._select_rows(
        samples,
        sample_size=None,
        sample_seed=_SELECTION_SEED,
    )
    normalized_limit = None if limit in (None, 0) else limit
    if normalized_limit is not None:
        selected = selected[:normalized_limit]
    keys = [item["key"] for item in selected]
    selection = {
        **base,
        "algorithm": (
            "all-rows-v1"
            if len(selected) == len(samples)
            else "prefix-content-bound-v1"
        ),
        "requested_limit": normalized_limit,
        "selected_rows": len(selected),
        "selected_indices": [item["index"] for item in selected],
        "selected_keys_sha256": yd._digest_value(keys),
        "full_corpus": len(selected) == len(samples),
    }
    return selected, selection


def _invalid_result(message: str) -> Dict[str, Any]:
    return {
        "admitted": False,
        "verification_success": None,
        "failure_kind": "measurement_worker_error",
        "errors": [message],
        "valid_shape": False,
    }


def _valid_audit_quad(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == set(_AUDIT_QUAD_FIELDS)
        and all(
            isinstance(value.get(key), str)
            for key in _AUDIT_QUAD_FIELDS
        )
    )


def _baseline_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]],
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Project paired-run worker records into the baseline-only report shape."""
    errors: List[str] = []
    by_key: Dict[str, Mapping[str, Any]] = {}
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            errors.append("collector returned a non-object row")
            continue
        key = raw.get("key")
        if not isinstance(key, str):
            errors.append("collector returned a row without a string key")
            continue
        if key in by_key:
            errors.append(f"collector returned duplicate row identity: {key}")
            continue
        by_key[key] = raw

    expected_keys = {str(task["key"]) for task in tasks}
    foreign = sorted(set(by_key) - expected_keys)
    if foreign:
        errors.append(
            "collector returned rows outside selection: " + ", ".join(foreign[:3])
        )

    rows: List[Dict[str, Any]] = []
    for task in tasks:
        key = str(task["key"])
        raw = by_key.get(key)
        shape_errors: List[str] = []
        if raw is None:
            message = f"collector omitted selected row: {key}"
            errors.append(message)
            raw = {}
            result = _invalid_result(message)
            worker_error: Any = message
        else:
            candidate = raw.get("off")
            if not isinstance(candidate, dict):
                message = f"row {key} has no object baseline result"
                shape_errors.append(message)
                result = _invalid_result(message)
            else:
                result = dict(candidate)
            worker_error = raw.get("worker_error")

        if raw.get("index") != task["index"]:
            shape_errors.append(f"row {key} index does not match selection")
        if raw.get("sample_sha256") != task["sample_sha256"]:
            shape_errors.append(f"row {key} content digest does not match selection")
        if (
            not isinstance(raw.get("thread_capable"), bool)
            or raw.get("thread_capable") is not task["thread_capable"]
        ):
            shape_errors.append(
                f"row {key} thread capability does not match selection"
            )
        if result.get("valid_shape") is not True:
            shape_errors.append(f"row {key} admission result shape is invalid")
        admitted = result.get("admitted") is True
        audit_quad = raw.get("audit_quad")
        sample = task.get("sample")
        sample = sample if isinstance(sample, dict) else {}
        sample_quad = _quad(sample)
        expected_audit_quad = {
            field: sample_quad.get(field, "") for field in _AUDIT_QUAD_FIELDS
        }
        if not admitted:
            if not _valid_audit_quad(audit_quad):
                shape_errors.append(
                    f"row {key} rejected without a complete audit quad"
                )
            elif audit_quad != expected_audit_quad:
                shape_errors.append(
                    f"row {key} audit quad does not match selected sample"
                )
        if shape_errors:
            errors.extend(shape_errors)
        topic = sample_quad.get("topic")
        rows.append({
            "index": task["index"],
            "key": key,
            "sample_sha256": task["sample_sha256"],
            "thread_capable": task["thread_capable"],
            "sample_id": _sample_id(sample, int(task["index"])),
            "topic": str(topic) if topic is not None else None,
            "result": result,
            "audit_quad": audit_quad if not admitted else None,
            "worker_error": worker_error,
            "shape_errors": shape_errors,
            "timing_seconds": raw.get("timing_seconds", {}),
        })
    return rows, errors


def summarize_baseline_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    corpus_rows: int,
    collection_errors: Sequence[str] = (),
) -> Dict[str, Any]:
    """Summarize current-gate rejects without treating them as runner faults."""
    validity_errors = list(collection_errors)
    rejected = [row for row in rows if not row["result"].get("admitted")]
    worker_rows = [row for row in rows if row.get("worker_error") is not None]
    shape_rows = [row for row in rows if row.get("shape_errors")]
    histogram = Counter(
        str(row["result"].get("failure_kind") or "unknown") for row in rejected
    )
    f6_rows = [
        row for row in rejected
        if row["result"].get("failure_kind") in _F6_INFRA_FAILURE_KINDS
    ]
    narrowing_rows = [
        row for row in rejected
        if row["result"].get("failure_kind") in _NARROWING_FAILURE_KINDS
    ]
    if worker_rows:
        validity_errors.append(
            f"{len(worker_rows)} row(s) had measurement worker errors"
        )
    # Per-row shape messages are already retained in collection_errors.  This
    # aggregate is useful when callers supply prebuilt rows directly.
    if shape_rows and not any("shape" in error for error in validity_errors):
        validity_errors.append(
            f"{len(shape_rows)} row(s) had invalid result or audit shapes"
        )
    validity_errors = list(dict.fromkeys(validity_errors))
    return {
        "measurement_valid": not validity_errors,
        "validity_errors": validity_errors,
        "total": len(rows),
        "corpus_rows": corpus_rows,
        "full_corpus": len(rows) == corpus_rows,
        "admitted": len(rows) - len(rejected),
        "rejected": len(rejected),
        "reject_ids": [str(row["key"]) for row in rejected],
        "failure_kinds": dict(sorted(histogram.items())),
        "f6_infrastructure_failure_count": len(f6_rows),
        "f6_infrastructure_failure_rows": [str(row["key"]) for row in f6_rows],
        "narrowing_quarantine_count": len(narrowing_rows),
        "narrowing_quarantine_rows": [str(row["key"]) for row in narrowing_rows],
        "worker_error_count": len(worker_rows),
        "worker_error_rows": [str(row["key"]) for row in worker_rows],
        "invalid_shape_count": len(shape_rows),
        "invalid_shape_rows": [str(row["key"]) for row in shape_rows],
        "rebuild_required": bool(rejected),
    }


def _retryable_checkpoint_row(row: Mapping[str, Any]) -> bool:
    baseline = row.get("off")
    return (
        row.get("worker_error") is not None
        or not isinstance(baseline, Mapping)
        or baseline.get("valid_shape") is not True
    )


def run_hardened_baseline(
    dataset: str | None = None,
    *,
    limit: int | None = None,
    workers: int = 1,
    checkpoint: str | None = None,
    resume: bool = False,
    retry_worker_errors: bool = False,
    progress_every: int = 1,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    expected_dataset_sha256: str | None = None,
    expected_image_id: str | None = None,
    allow_dirty_sources: bool = False,
    _checkpoint_reserved: bool = False,
) -> Dict[str, Any]:
    """Replay the current verifier with bound provenance and resumable workers."""
    if isinstance(limit, bool) or (limit is not None and limit < 0):
        raise ValueError("limit must be non-negative")
    if workers < 1 or progress_every < 1 or checkpoint_every < 1:
        raise ValueError(
            "workers, progress_every, and checkpoint_every must be positive"
        )
    if resume and checkpoint is None:
        raise ValueError("--resume requires --checkpoint")
    if retry_worker_errors and not resume:
        raise ValueError("--retry-worker-errors requires --resume")
    if dataset is None and (
        expected_dataset_sha256 is not None or expected_image_id is not None
    ):
        raise ValueError("dataset/image anchors require --dataset")

    if checkpoint is not None and not _checkpoint_reserved:
        yd = _yield_helpers()
        with yd._destination_reservations([checkpoint]):
            _, locked_checkpoint = yd._validate_destinations(
                dataset=dataset,
                output=None,
                checkpoint=checkpoint,
                resume=resume,
                overwrite_output=False,
            )
            return run_hardened_baseline(
                dataset=dataset,
                limit=limit,
                workers=workers,
                checkpoint=locked_checkpoint,
                resume=resume,
                retry_worker_errors=retry_worker_errors,
                progress_every=progress_every,
                checkpoint_every=checkpoint_every,
                expected_dataset_sha256=expected_dataset_sha256,
                expected_image_id=expected_image_id,
                allow_dirty_sources=allow_dirty_sources,
                _checkpoint_reserved=True,
            )

    started = time.monotonic()
    yd = _yield_helpers()
    provenance = yd._runtime_provenance(
        dataset=dataset,
        expected_dataset_sha256=expected_dataset_sha256,
        expected_image_id=expected_image_id,
        allow_dirty_sources=allow_dirty_sources,
    )
    trusted = dataset is None
    dataset_path = (
        provenance["dataset"]["path"]
        if provenance.get("dataset") is not None
        else None
    )
    samples = _load_samples(dataset_path) if dataset_path else curated_phase0_corpus()
    selected, selection = _select_baseline_rows(samples, limit=limit, yd=yd)
    harness = yd._load_harness()
    blank_noncode = harness.get("blank_noncode")
    if not callable(blank_noncode):
        raise RuntimeError("yield harness lacks engine blank_noncode")
    thread_capable_keys: List[str] = []
    for item in selected:
        sample = item.get("sample")
        sample_quad = _quad(sample if isinstance(sample, dict) else {})
        thread_capable = yd._thread_capable_code(
            str(sample_quad.get("code", "")), blank_noncode
        )
        item["thread_capable"] = thread_capable
        if thread_capable:
            thread_capable_keys.append(str(item["key"]))
    selection["thread_capability_algorithm"] = (
        yd.THREAD_CAPABILITY_ALGORITHM
    )
    selection["thread_capable_rows"] = len(thread_capable_keys)
    selection["thread_capable_keys_sha256"] = yd._digest_value(
        thread_capable_keys
    )
    verifier_config = provenance["verifier"]
    tasks = [
        {
            **item,
            "rounds": 1,
            "trusted": trusted,
            "container_image": provenance["worker_container_image"],
            "exec_timeout": verifier_config["exec_timeout_seconds"],
            "docker_timeout": verifier_config["docker_timeout_seconds"],
            "exec_cpus": verifier_config["exec_cpus"],
            "exec_memory": verifier_config["exec_memory"],
            "run_evolution": False,
            "capture_rejected_quad": True,
        }
        for item in selected
    ]
    run_config = {
        "schema": REPORT_SCHEMA,
        "git_head": provenance["git_head"],
        "source_sha256": provenance["source_sha256"],
        "dataset": provenance["dataset"],
        "expected_anchors": provenance["expected_anchors"],
        "verifier": provenance["verifier"],
        "selection": selection,
        "selected_row_keys": [item["key"] for item in selected],
        "current_gate_only": True,
        "test_evolution": False,
    }
    run_key = yd._digest_value(run_config)
    expected_rows = {
        str(task["key"]): {
            "index": task["index"],
            "sample_sha256": task["sample_sha256"],
            "thread_capable": task["thread_capable"],
        }
        for task in tasks
    }
    completed: Dict[str, Dict[str, Any]] = {}
    retry_count = 0
    if checkpoint:
        if resume:
            completed = yd._load_checkpoint(
                checkpoint,
                run_key,
                expected_rows,
                schema=CHECKPOINT_SCHEMA,
            )
            if retry_worker_errors:
                retry_keys = [
                    key for key, row in completed.items()
                    if _retryable_checkpoint_row(row)
                ]
                for key in retry_keys:
                    del completed[key]
                retry_count = len(retry_keys)
        elif os.path.exists(checkpoint):
            raise FileExistsError(
                f"checkpoint exists; pass --resume or choose a new path: {checkpoint}"
            )

    def save_checkpoint(current: Dict[str, Dict[str, Any]]) -> None:
        if checkpoint is None:
            return
        yd._atomic_write_json(checkpoint, {
            "schema": CHECKPOINT_SCHEMA,
            "status": "running",
            "run_key": run_key,
            "run_config": run_config,
            "rows": yd._checkpoint_records(current.values(), run_key),
        })

    raw_rows = yd._collect_rows(
        tasks,
        workers=workers,
        completed=completed,
        progress_every=progress_every,
        on_result=save_checkpoint,
        on_result_every=checkpoint_every,
        progress_label="current-baseline",
    )
    rows, collection_errors = _baseline_rows(raw_rows, tasks)
    summary = summarize_baseline_rows(
        rows,
        corpus_rows=len(samples),
        collection_errors=collection_errors,
    )

    dataset_after = None
    dataset_change_fields: List[str] = []
    if dataset_path is not None:
        try:
            dataset_after = yd._dataset_snapshot(dataset_path)
            dataset_change_fields = yd._dataset_snapshot_changes(
                provenance["dataset"], dataset_after
            )
        except OSError as exc:
            dataset_change_fields = ["unreadable"]
            summary["validity_errors"].append(
                f"dataset could not be re-read after measurement: {exc}"
            )
        if dataset_change_fields and dataset_after is not None:
            summary["validity_errors"].append(
                "dataset changed during measurement: "
                + ", ".join(dataset_change_fields)
            )

    source_sha256_after, changed_sources = yd._rehash_sources(
        yd._repo_root(), provenance["source_sha256"]
    )
    if changed_sources:
        summary["validity_errors"].append(
            "measurement sources changed during run: " + ", ".join(changed_sources)
        )
    summary["validity_errors"] = list(dict.fromkeys(summary["validity_errors"]))
    summary["measurement_valid"] = not summary["validity_errors"]

    anchors_present = (
        dataset is not None
        and expected_dataset_sha256 is not None
        and expected_image_id is not None
    )
    promotable = bool(
        summary["measurement_valid"]
        and dataset is not None
        and provenance["source_tree_clean"]
        and anchors_present
        and summary["full_corpus"]
    )
    if not summary["measurement_valid"]:
        evidence_status = "invalid"
    elif dataset is None:
        evidence_status = "curated_smoke_only"
    elif not provenance["source_tree_clean"]:
        evidence_status = "dirty_source_diagnostic_only"
    elif not anchors_present:
        evidence_status = "unanchored_dataset_diagnostic_only"
    elif not summary["full_corpus"]:
        evidence_status = "partial_current_baseline"
    else:
        evidence_status = "full_current_baseline"
    summary["evidence_status"] = evidence_status
    summary["promotable"] = promotable

    report = {
        "schema": REPORT_SCHEMA,
        "status": "valid" if summary["measurement_valid"] else "invalid",
        "promotable": promotable,
        "run_key": run_key,
        "provenance": provenance,
        "configuration": {
            "workers": workers,
            "progress_every": progress_every,
            "checkpoint_every": checkpoint_every,
            "retry_worker_errors": retry_worker_errors,
            "retried_checkpoint_rows": retry_count,
            "current_gate_only": True,
            "test_evolution": False,
            "capture_rejected_quad": True,
            "selection": selection,
        },
        "dataset_after": dataset_after,
        "dataset_sha256_after": (
            dataset_after.get("sha256")
            if isinstance(dataset_after, Mapping)
            else None
        ),
        "dataset_change_fields": dataset_change_fields,
        "source_sha256_after": source_sha256_after,
        "source_changed_during_measurement": changed_sources,
        "elapsed_seconds": time.monotonic() - started,
        "summary": summary,
        "rows": rows,
    }
    if checkpoint:
        yd._atomic_write_json(checkpoint, {
            "schema": CHECKPOINT_SCHEMA,
            "status": "complete",
            "run_key": run_key,
            "run_config": run_config,
            "report_status": report["status"],
            "rows": yd._checkpoint_records(raw_rows, run_key),
        })
    return report


# Descriptive alias for callers that name the evidence rather than the hardening.
run_current_verifier_baseline = run_hardened_baseline


def _compact_display(report: Mapping[str, Any], output: str) -> Dict[str, Any]:
    summary = report["summary"]
    keys = (
        "measurement_valid",
        "evidence_status",
        "promotable",
        "total",
        "corpus_rows",
        "full_corpus",
        "admitted",
        "rejected",
        "failure_kinds",
        "f6_infrastructure_failure_count",
        "narrowing_quarantine_count",
        "worker_error_count",
        "invalid_shape_count",
        "rebuild_required",
        "validity_errors",
    )
    return {
        "schema": report["schema"],
        "status": report["status"],
        "out": output,
        "run_key": report["run_key"],
        "elapsed_seconds": report["elapsed_seconds"],
        "summary": {key: summary[key] for key in keys},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record the current strict-C gate reject set for the "
                    "test-evolution Phase 0 baseline.")
    parser.add_argument("--dataset", default=None,
                        help="Dataset to replay. Omit to use the curated "
                             "known-good/known-weak Phase 0 corpus.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=_non_negative_int, default=0)
    parser.add_argument("--workers", type=_positive_int, default=1)
    parser.add_argument("--progress-every", type=_positive_int, default=1)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--checkpoint-every", type=_positive_int, default=DEFAULT_CHECKPOINT_EVERY
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-worker-errors", action="store_true")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--expect-dataset-sha256", default=None)
    parser.add_argument("--expect-image-id", default=None)
    parser.add_argument(
        "--allow-dirty",
        "--allow-dirty-sources",
        dest="allow_dirty_sources",
        action="store_true",
        help="Allow a dirty-source diagnostic; it cannot be promoted.",
    )
    args = parser.parse_args()
    if args.retry_worker_errors and not args.resume:
        parser.error("--retry-worker-errors requires --resume")

    yd = _yield_helpers()
    with yd._destination_reservations([args.out, args.checkpoint]):
        output, checkpoint = yd._validate_destinations(
            dataset=args.dataset,
            output=args.out,
            checkpoint=args.checkpoint,
            resume=args.resume,
            overwrite_output=args.overwrite_output,
        )
        if output is None:  # --out is required; retain a fail-closed invariant.
            parser.error("--out is required")
        report = run_hardened_baseline(
            dataset=args.dataset,
            limit=args.limit,
            workers=args.workers,
            checkpoint=checkpoint,
            resume=args.resume,
            retry_worker_errors=args.retry_worker_errors,
            progress_every=args.progress_every,
            checkpoint_every=args.checkpoint_every,
            expected_dataset_sha256=args.expect_dataset_sha256,
            expected_image_id=args.expect_image_id,
            allow_dirty_sources=args.allow_dirty_sources,
            _checkpoint_reserved=True,
        )
        yd._atomic_write_json(output, report)
    print(json.dumps(_compact_display(report, output), indent=2, sort_keys=True))
    if report["status"] != "valid":
        raise SystemExit(
            "INVALID BASELINE: " + "; ".join(report["summary"]["validity_errors"])
        )


if __name__ == "__main__":
    main()
