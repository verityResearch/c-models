#!/usr/bin/env python3
"""Validate and preview portable CI halves; never execute or activate them."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

import swan_ci_shards as staged


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / ".github/ci/trusted-two-host-shards.json"
HALF_IDS = ("half-a", "half-b")
EXTRA_GATES = ("pyright", "gem-smoke", "strict-parity")
MAX_BYTES = 2 * 1024 * 1024
MAX_DURATION_MS = 86_400_000
GROUPS = ("scripts-core", "scripts-family", "gem_pipeline",
          "strict_c_pipeline", "english_meaning_pipeline")


class ShardPlanError(ValueError):
    """Invalid source inventory, timing input or portable file plan."""


def _git(repo: Path, *args: str) -> str:
    try:
        return staged._git(repo, *args).strip()
    except staged.ShardError as exc:
        raise ShardPlanError(str(exc)) from exc


def _keys(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ShardPlanError(f"{label} keys mismatch")


def _sha(value: Any, length: int, label: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", value):
        raise ShardPlanError(f"invalid {label}")


def _path(value: Any) -> str:
    if (not staged._test_path(value)
            or not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                       for part in value.split("/"))):
        raise ShardPlanError(f"unsafe test path: {value!r}")
    return value


def _reject_visible_specials(repo: Path, sources: set[str]) -> None:
    """Check visible test-path entries Git does not list, without entering caches."""
    parents = {str(parent) for raw in sources
               for parent in Path(raw).parents if str(parent) != "."}
    pending = sorted(staged.COMPONENTS)
    visited = 0
    while pending:
        directories = []
        candidates: dict[str, bool] = {}
        try:
            for relative in pending:
                with os.scandir(repo / relative) as entries:
                    for entry in entries:
                        visited += 1
                        if visited > 100_000:
                            raise ShardPlanError("source directory census exceeds limit")
                        raw = f"{relative}/{entry.name}"
                        if entry.is_dir(follow_symlinks=False):
                            directories.append(raw)
                            candidates[raw] = True
                        elif staged._test_path(raw):
                            candidates[raw] = False
            if not candidates:
                break
            result = subprocess.run(
                ["git", "-C", str(repo), "check-ignore", "-z", "--stdin"],
                input="\0".join(candidates) + "\0", text=True,
                capture_output=True, timeout=15)
            if result.returncode not in (0, 1):
                raise ShardPlanError("Git ignore census failed")
            ignored = set(result.stdout.split("\0"))
            pending = [raw for raw in directories if raw not in ignored or raw in parents]
            for raw, is_directory in candidates.items():
                if raw in ignored and raw not in sources:
                    continue
                if is_directory and not staged._test_path(raw):
                    continue
                _path(raw)
                if not stat.S_ISREG((repo / raw).lstat().st_mode):
                    raise ShardPlanError(f"visible nonregular test source: {raw}")
        except (OSError, subprocess.SubprocessError) as exc:
            raise ShardPlanError(f"source directory census unavailable: {exc}") from exc


def _inventory(repo: Path) -> set[str]:
    root = _git(repo, "rev-parse", "--show-toplevel")
    if Path(root).resolve() != repo.resolve():
        raise ShardPlanError("Git root does not match requested repository")
    raw_paths = _git(repo, "ls-files", "-z", "--cached", "--others",
                     "--exclude-standard", "--", *sorted(staged.COMPONENTS))
    result = set()
    for raw in raw_paths.split("\0"):
        if not staged._test_path(raw):
            continue
        path = repo / _path(raw)
        try:
            for parent in (path, *path.parents):
                if parent == repo:
                    break
                if parent.is_symlink():
                    raise ShardPlanError(f"symlink test path: {raw}")
            if not stat.S_ISREG(path.stat().st_mode):
                raise ShardPlanError(f"nonregular test source: {raw}")
        except OSError as exc:
            raise ShardPlanError(f"test source unavailable: {raw}: {exc}") from exc
        result.add(raw)
    if {path.split("/", 1)[0] for path in result} != staged.COMPONENTS:
        raise ShardPlanError("all four component test surfaces are required")
    if not {"strict_c_pipeline/test_bootstrap.py",
            "gem_pipeline/tests/test_cstrict_verify.py"} <= result:
        raise ShardPlanError("bootstrap and ordinary parity coverage are required")
    _reject_visible_specials(repo, result)
    return result


def _duration(value: Any, *, reserve: bool = False) -> None:
    if value is None and not reserve:
        return
    if type(value) is not int or not (int(reserve) <= value <= MAX_DURATION_MS):
        raise ShardPlanError("duration must be bounded integer milliseconds")


def _timing(value: Any, repo: Path) -> None:
    _keys(value, {"source_commit", "run_id", "artifact_sha256", "method", "rounding_ms"},
          "timing")
    _sha(value["source_commit"], 40, "timing source")
    _sha(value["artifact_sha256"], 64, "timing artifact")
    if type(value["run_id"]) is not int or not 0 < value["run_id"] < 2**63:
        raise ShardPlanError("invalid timing run")
    if value["method"] != "pytest-display-phase-sums":
        raise ShardPlanError("unsupported timing method")
    if type(value["rounding_ms"]) is not int or value["rounding_ms"] != 10:
        raise ShardPlanError("expected historical 10ms display rounding")
    _git(repo, "merge-base", "--is-ancestor", value["source_commit"], "HEAD")


def partition(
    files: dict[str, int | None],
    gates: dict[str, int | None],
    reserve_ms: int,
) -> dict[str, str]:
    """Assign indivisible work longest-first; ties use bytewise IDs then half ID."""
    _duration(reserve_ms, reserve=True)
    if set(gates) != set(EXTRA_GATES) or len(files) < 2:
        raise ShardPlanError("need all extra gates and at least two files")
    work: dict[str, int] = {}
    for path, duration in files.items():
        _path(path)
        _duration(duration)
        work[f"file:{path}"] = reserve_ms if duration is None else duration
    for gate, duration in gates.items():
        _duration(duration)
        work[f"gate:{gate}"] = reserve_ms if duration is None else duration
    totals = dict.fromkeys(HALF_IDS, 0)
    result = {}
    for item in sorted(work, key=lambda key: (-work[key], key.encode("utf-8"))):
        half = min(HALF_IDS, key=lambda key: (totals[key], key))
        result[item] = half
        totals[half] += work[item]
    if {result[f"file:{path}"] for path in files} != set(HALF_IDS):
        raise ShardPlanError("deterministic assignment leaves an empty file half")
    return result


def draft_manifest(
    repo: Path, timing: dict[str, Any], weights: dict[str, int],
    *, reserve_ms: int = 30_000,
) -> dict[str, Any]:
    """Build an explicit staged candidate from historical phase sums.

    Timing metadata and weights are operator inputs, not authenticated runtime
    evidence. Missing weights reserve declared uncertainty, never implicit zero.
    """
    paths = _inventory(repo)
    _timing(timing, repo)
    if not set(weights) <= paths:
        raise ShardPlanError("timing weights name unknown source files")
    durations = {path: weights.get(path) for path in sorted(paths)}
    gates: dict[str, int | None] = dict.fromkeys(EXTRA_GATES, None)
    assignments = partition(durations, gates, reserve_ms)
    data = {
        "schema_version": 1, "status": "staged",
        "inventory_base_commit": _git(repo, "rev-parse", "HEAD"),
        "timing": dict(timing), "untimed_reserve_ms": reserve_ms,
        "untimed_files": [path for path, value in durations.items() if value is None],
        "files": [
            {"path": path, "duration_ms": value, "half": assignments[f"file:{path}"]}
            for path, value in durations.items()
        ],
        "extra_gates": {
            gate: {"duration_ms": value, "half": assignments[f"gate:{gate}"]}
            for gate, value in gates.items()
        },
    }
    _validate_data(data, repo)
    return data


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ShardPlanError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value: str) -> Any:
    raise ShardPlanError(f"nonfinite JSON number: {value}")


def _read(path: Path) -> tuple[dict[str, Any], str]:
    try:
        for parent in (path, *path.parents):
            if parent.is_symlink():
                raise ShardPlanError(f"symlink manifest path: {path}")
        if not stat.S_ISREG(path.stat().st_mode):
            raise ShardPlanError("manifest is not a regular file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ShardPlanError("manifest exceeds size limit")
        data = json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)
        if not isinstance(data, dict):
            raise ShardPlanError("manifest root must be an object")
        return data, hashlib.sha256(raw).hexdigest()
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ShardPlanError(f"cannot read manifest: {exc}") from exc


def _validate_data(data: dict[str, Any], repo: Path) -> None:
    _keys(data, {"schema_version", "status", "inventory_base_commit", "timing",
                 "untimed_reserve_ms", "untimed_files", "files", "extra_gates"},
          "manifest")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ShardPlanError("schema_version must be integer 1")
    if data["status"] != "staged":
        raise ShardPlanError("portable manifest must remain staged")
    _sha(data["inventory_base_commit"], 40, "inventory base")
    _git(repo, "merge-base", "--is-ancestor", data["inventory_base_commit"], "HEAD")
    _timing(data["timing"], repo)
    _git(repo, "merge-base", "--is-ancestor", data["timing"]["source_commit"],
         data["inventory_base_commit"])
    _duration(data["untimed_reserve_ms"], reserve=True)
    rows = data["files"]
    if not isinstance(rows, list) or not rows:
        raise ShardPlanError("files must be a nonempty list")
    names = []
    durations = {}
    assigned = {}
    for row in rows:
        _keys(row, {"path", "duration_ms", "half"}, "file")
        path = _path(row["path"])
        _duration(row["duration_ms"])
        if row["half"] not in HALF_IDS:
            raise ShardPlanError("unknown file half")
        names.append(path)
        durations[path] = row["duration_ms"]
        assigned[f"file:{path}"] = row["half"]
    if any(count != 1 for count in Counter(names).values()):
        raise ShardPlanError("duplicate file assignments")
    if names != sorted(names, key=lambda path: path.encode("utf-8")):
        raise ShardPlanError("file rows must use canonical bytewise order")
    paths = _inventory(repo)
    if set(names) != paths:
        raise ShardPlanError(
            f"coverage drift: unknown={sorted(set(names) - paths)}; "
            f"unassigned={sorted(paths - set(names))}")
    untimed = data["untimed_files"]
    if (not isinstance(untimed, list)
            or untimed != [name for name in names if durations[name] is None]):
        raise ShardPlanError("untimed_files must exactly match absent measurements")
    gates = data["extra_gates"]
    _keys(gates, set(EXTRA_GATES), "extra gates")
    gate_durations = {}
    for gate, entry in gates.items():
        _keys(entry, {"duration_ms", "half"}, "extra gate")
        _duration(entry["duration_ms"])
        if entry["half"] not in HALF_IDS:
            raise ShardPlanError("unknown extra-gate half")
        gate_durations[gate] = entry["duration_ms"]
        assigned[f"gate:{gate}"] = entry["half"]
    expected = partition(durations, gate_durations, data["untimed_reserve_ms"])
    if assigned != expected:
        raise ShardPlanError("assignment differs from deterministic longest-first plan")


def validate_manifest(manifest: Path = MANIFEST, repo: Path = REPO) -> dict[str, Any]:
    """Check exact live file accounting, declared weights and staged assignments."""
    data, _ = _read(manifest)
    _validate_data(data, repo)
    return data


def _group(path: str) -> str:
    component = path.split("/", 1)[0]
    if component == "scripts":
        return "scripts-family" if staged._family(path) else "scripts-core"
    return component


def build_plan(manifest: Path = MANIFEST, repo: Path = REPO) -> dict[str, Any]:
    """Emit source-bound command arrays as a preview, never execution permission."""
    repo = repo.resolve()
    before = (_git(repo, "rev-parse", "HEAD"), _git(repo, "status", "--porcelain"))
    data, digest = _read(manifest)
    _validate_data(data, repo)
    halves: dict[str, Any] = {}
    python = str(repo / ".ci-venv/bin/python")
    reserve = data["untimed_reserve_ms"]
    for half_id in HALF_IDS:
        files = [row for row in data["files"] if row["half"] == half_id]
        gates = {gate: row for gate, row in data["extra_gates"].items()
                 if row["half"] == half_id}
        work = files + list(gates.values())
        measured = sum(row["duration_ms"] for row in work if row["duration_ms"] is not None)
        reserved = sum(reserve for row in work if row["duration_ms"] is None)
        commands = []
        for group in GROUPS:
            selected = [row["path"] for row in files if _group(row["path"]) == group]
            if not selected:
                continue
            component = "scripts" if group.startswith("scripts-") else group
            relative = [path[len(component) + 1:] for path in selected]
            commands.append({
                "group": group, "cwd": str(repo / component),
                "env": {"PYTHONPATH": ".:.." if component == "scripts"
                        else ".." if component == "tests" else "."},
                "argv": [python, "-m", "pytest", "-q", "--durations=0",
                         "--durations-min=0", "--", *relative],
                "files": selected,
            })
        halves[half_id] = {
            "pytest": commands, "extra_gates": sorted(gates),
            "measured_phase_ms": measured, "reserved_ms": reserved,
            "estimated_ms": measured + reserved,
        }
    after = (_git(repo, "rev-parse", "HEAD"), _git(repo, "status", "--porcelain"))
    if after != before:
        raise ShardPlanError("source state changed while planning")
    return {
        "schema_version": 1, "status": "staged-preview",
        "source_commit": before[0], "worktree_dirty": bool(before[1]),
        "manifest_sha256": digest, "execution_authorized": False,
        "calibrated_balance": False, "halves": halves,
        "remaining_gates": [
            "execution-adapter", "collected-node-and-terminal-receipts",
            "real-worker-profile-and-work-exclusion", "coordinated-routing-cutover",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--emit", choices=HALF_IDS)
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.manifest, args.repo)
    except ShardPlanError as exc:
        print(f"portable CI shards invalid: {exc}", file=sys.stderr)
        return 1
    if args.emit:
        print(json.dumps({key: value for key, value in plan.items() if key != "halves"}
                         | {"halves": {args.emit: plan["halves"][args.emit]}}, indent=2))
    else:
        for half, row in plan["halves"].items():
            count = sum(len(command["files"]) for command in row["pytest"])
            print(f"{half}: {count} files; historical phases={row['measured_phase_ms']}ms; "
                  f"uncertainty reserve={row['reserved_ms']}ms; extra gates={row['extra_gates']}")
        print("staged file plan only; execution disabled; balance not calibrated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
