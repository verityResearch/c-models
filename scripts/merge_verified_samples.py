#!/usr/bin/env python3
"""Merge verified strict-C datasets by exact sample fingerprint.

The generation workers run in isolated checkouts, so their local target counts
are not the final checkpoint count. This script makes the merge arithmetic
explicit: main count + exact-new worker rows, in worker order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

# Ensure scripts/ is on sys.path so the shared SSOT IO module is importable
# regardless of caller CWD (matches the strict_c_pipeline-root pattern used
# in admit_output_candidates' path setup).
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

# Phase-1d centralization (codex F2 HIGH escalation): this file used to carry
# its own load_dataset (which RAISED on non-list, incompatible with v2
# admission output) + duplicate write_dataset_atomic. Migrated to the shared
# SSOT (lead's scripts/verified_dataset_io.py) so the schema contract can't
# drift across tools. Closes the worker→merge break on v2 admission output
# (codex F2: "v2 worker dataset fails merge with 'does not contain a JSON
# array'; would DOWNGRADE the main dataset back to legacy even if fed v2").
from verified_dataset_io import (
    load_verified_dataset,
    write_verified_dataset_atomic,
)


FINGERPRINT_FIELDS = ("instruction", "code", "testbench")


def sample_key(item: Dict[str, Any]) -> str:
    # F5 (codex audit): unwrap with `item` as the fallback, NOT {}. A FLAT verified row (instruction/code/
    # testbench at top level, no "quadruplet" wrapper) otherwise yielded quad={} -> every fingerprint field
    # empty -> ALL distinct flat rows collapsed to the same SHA-256 key, so merge silently dropped good rows
    # as "duplicates". With `item` as fallback, flat rows fingerprint on their own fields.
    quad = item.get("quadruplet", item)
    joined = "\x1f".join(
        str(quad.get(field, "")).strip() for field in FINGERPRINT_FIELDS
    )
    return hashlib.sha256(joined.encode()).hexdigest()


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """Thin wrapper around the shared SSOT for Path-typed call-sites in this
    file. The SSOT accepts BOTH legacy bare-array (iter-1/iter-2 corpora) AND
    v2 {schema_version, samples} wrapper (iter-3 axis-C admission output);
    LOUD-rejects unknown-newer. Closes the prior 'does not contain a JSON
    array' break on v2 worker datasets per codex F2."""
    return load_verified_dataset(str(path))


def write_dataset_atomic(path: Path, data: List[Dict[str, Any]]) -> None:
    """Thin wrapper around the shared SSOT. Writes the versioned
    {schema_version=EXPECTED, samples=[...]} wrapper; no longer DOWNGRADES
    v2 to legacy bare-array (codex F2)."""
    write_verified_dataset_atomic(str(path), data)


def parse_worker(spec: str) -> Tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
    else:
        raw_path = spec
        label = Path(raw_path).parent.name or Path(raw_path).stem
    return label, Path(raw_path)


def count_duplicate_keys(keys: Iterable[str]) -> int:
    seen = set()
    duplicates = set()
    for key in keys:
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return len(duplicates)


def has_verification_marker(item: Dict[str, Any]) -> bool:
    """Canonical merge-admission marker: a successful verification.

    ``verification.success is True`` is the load-bearing proof a row was gate-verified.
    A top-level ``verified: true`` is accepted as *optional* supporting metadata but is
    NOT required: the established strict-C worker schema (PipelineOrchestrator /
    strict_c_pipeline/main.py) emits success-only rows without it, and requiring the
    top-level flag blocked those legitimate merges (audit 2026-06-15 integration
    regression, Finding 1). Fails closed when verification is absent or not successful
    (so ``verified: true`` alone, without a successful verification, does NOT merge).
    """
    verification = item.get("verification")
    return isinstance(verification, dict) and verification.get("success") is True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge isolated verified datasets into a main checkpoint."
    )
    parser.add_argument("--main", required=True, help="Main dataset JSON path.")
    parser.add_argument(
        "--worker",
        action="append",
        default=[],
        help="Worker dataset path, optionally label=path. Repeatable.",
    )
    parser.add_argument("--log", help="Append a JSONL merge summary here.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute merge summary without writing the main dataset or log.",
    )
    args = parser.parse_args()

    main_path = Path(args.main)
    main_data = load_dataset(main_path)
    main_keys = {sample_key(item) for item in main_data}
    seen = set(main_keys)
    merged = list(main_data)

    summary: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "main_path": str(main_path),
        "main_start_count": len(main_data),
        "main_start_exact_keys": len(main_keys),
        "workers": [],
        "dry_run": args.dry_run,
    }

    for spec in args.worker:
        label, worker_path = parse_worker(spec)
        worker_data = load_dataset(worker_path)
        worker_keys = [sample_key(item) for item in worker_data]
        added = 0
        skipped_existing_or_prior = 0
        missing_verification = []
        for idx, item in enumerate(worker_data, 1):
            key = sample_key(item)
            if key in seen:
                skipped_existing_or_prior += 1
                continue
            if not has_verification_marker(item):
                missing_verification.append(idx)
                continue
            merged.append(item)
            seen.add(key)
            added += 1
        if missing_verification:
            preview = ", ".join(str(idx) for idx in missing_verification[:5])
            raise ValueError(
                f"{worker_path} has {len(missing_verification)} new item(s) "
                f"without a successful verification marker; first line(s): "
                f"{preview}"
            )
        summary["workers"].append(
            {
                "label": label,
                "path": str(worker_path),
                "worker_count": len(worker_data),
                "worker_exact_keys": len(set(worker_keys)),
                "worker_duplicate_keys": count_duplicate_keys(worker_keys),
                "added": added,
                "skipped_existing_or_prior": skipped_existing_or_prior,
            }
        )

    summary["main_final_count"] = len(merged)
    summary["main_final_exact_keys"] = len(seen)
    summary["added_total"] = len(merged) - len(main_data)

    if not args.dry_run:
        write_dataset_atomic(main_path, merged)
        if args.log:
            log_path = Path(args.log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary, sort_keys=True) + "\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
