#!/usr/bin/env python3
"""Partition ordinary PR test files into isolated, complete hosted-runner lanes."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess

from trusted_ci_family_shards import validate_family_shards
from trusted_ci_shards import validate_manifest

LANES = ("family-a", "family-b", "core", "gem", "strict-c")


def build_plan() -> dict[str, list[str]]:
    """Reuse validated inventories; refuse missing, extra or duplicate coverage."""
    inventory = {row["path"] for row in validate_manifest()["files"]}
    families = validate_family_shards()
    plan: dict[str, list[str]] = {lane: [] for lane in LANES}
    for shard in ("a", "b"):
        plan[f"family-{shard}"] = [
            f"scripts/{path}" for path in families[shard]
        ]
    assigned = plan["family-a"] + plan["family-b"]
    if len(assigned) != len(set(assigned)):
        raise ValueError("PR family file assigned more than once")
    if not set(assigned) <= inventory:
        raise ValueError("PR family file absent from complete inventory")
    for path in sorted(inventory - set(assigned)):
        component = path.split("/", 1)[0]
        if component == "gem_pipeline":
            lane = "gem"
        elif component == "strict_c_pipeline":
            lane = "strict-c"
        elif component in {"scripts", "english_meaning_pipeline"}:
            lane = "core"
        else:
            raise ValueError(f"Unknown PR test component: {component}")
        plan[lane].append(path)
    counts = Counter(path for paths in plan.values() for path in paths)
    if set(counts) != inventory or any(count != 1 for count in counts.values()):
        raise ValueError("PR partition is not complete and disjoint")
    if any(not paths for paths in plan.values()):
        raise ValueError("PR partition contains an empty lane")
    return plan



def _identity() -> dict[str, str]:
    identity = {
        "sha": os.environ.get("GITHUB_SHA", ""),
        "run": os.environ.get("GITHUB_RUN_ID", ""),
        "attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
    }
    if (not re.fullmatch(r"[0-9a-f]{40}", identity["sha"])
            or any(not re.fullmatch(r"[1-9][0-9]*", identity[key])
                   for key in ("run", "attempt"))):
        raise ValueError("Missing PR receipt run identity")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, timeout=10).strip()
    if head != identity["sha"]:
        raise ValueError("PR receipt checkout differs from run")
    return identity


def receipt(lane: str) -> dict[str, object]:
    """Bind ordinary coverage to this source and workflow attempt."""
    return {"schema": 1, **_identity(), "lane": lane, "files": build_plan()[lane]}


def verify_receipts(directory: Path) -> None:
    """Require exactly one matching coverage receipt from every successful lane."""
    expected_names = {f"{lane}.json" for lane in LANES}
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != expected_names:
        raise ValueError("Incomplete or extra PR receipt inventory")
    for lane in LANES:
        path = directory / f"{lane}.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
            raise ValueError("Invalid PR receipt file")
        try:
            actual = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError("Unreadable PR receipt") from exc
        if actual != receipt(lane):
            raise ValueError(f"PR receipt differs for {lane}")


def main() -> None:
    """Emit a lane selection, create its success receipt, or verify all receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--emit", choices=LANES)
    modes.add_argument("--receipt", choices=LANES)
    modes.add_argument("--verify-receipts", type=Path)
    parser.add_argument("--component", choices=(
        "scripts", "gem_pipeline", "strict_c_pipeline",
        "english_meaning_pipeline"))
    args = parser.parse_args()
    if args.component and not args.emit:
        parser.error("--component requires --emit")
    if args.verify_receipts:
        verify_receipts(args.verify_receipts)
    elif args.receipt:
        print(json.dumps(receipt(args.receipt), sort_keys=True))
    else:
        plan = build_plan()
        if args.emit:
            paths = plan[args.emit]
            if args.component:
                prefix = args.component + "/"
                paths = [path[len(prefix):] for path in paths if path.startswith(prefix)]
                if not paths:
                    raise ValueError("Selected PR lane has no files for component")
            print("\n".join(paths))
        else:
            print(json.dumps(plan, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
