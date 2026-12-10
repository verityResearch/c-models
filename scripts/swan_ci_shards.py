#!/usr/bin/env python3
"""Check staged Swan file coverage; this command never activates runners."""

from __future__ import annotations

from collections import Counter
import fnmatch
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / ".github/ci/swan-staged-shards.json"
ROLES = {
    "oracle-a": "swan-oracle-a", "oracle-b": "swan-oracle-b",
    "oracle-c": "swan-oracle-c", "model": "swan-heavy",
    "contracts": "swan-contracts",
}
COMPONENTS = {"scripts", "strict_c_pipeline", "gem_pipeline",
              "english_meaning_pipeline"}
PARITY = {"lane": "model", "file": "gem_pipeline/tests/test_cstrict_verify.py"}


class ShardError(ValueError):
    """Malformed manifest or source coverage drift."""


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ShardError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True,
            text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ShardError(f"git inventory unavailable: {exc}") from exc


def _test_path(raw: object) -> bool:
    if not isinstance(raw, str):
        return False
    path = PurePosixPath(raw)
    return (
        len(path.parts) >= 2 and path.parts[0] in COMPONENTS
        and str(path) == raw and ".." not in path.parts
        and not any(part.startswith(".") for part in path.parts)
        and (path.name.startswith("test_") or path.name.endswith("_test.py"))
        and path.suffix == ".py"
    )


def _family(path: str) -> bool:
    # Match the workflow's scripts-core ignore-glob, including future named
    # topics. A file omitted from core must never be classified as core here.
    return fnmatch.fnmatchcase(path, "scripts/tests/test_family_topic_*_gen_negatives.py")


def _inventory(repo: Path) -> set[str]:
    root = _git(repo, "rev-parse", "--show-toplevel").strip()
    if Path(root).resolve() != repo.resolve():
        raise ShardError("git root does not match requested repository")
    paths = _git(repo, "ls-files", "-z", "--cached", "--others",
                 "--exclude-standard", "--", *sorted(COMPONENTS)).split("\0")
    result = set()
    for raw in paths:
        if not _test_path(raw):
            continue
        path = repo / raw
        for parent in (path, *path.parents):
            if parent == repo:
                break
            if parent.is_symlink():
                raise ShardError(f"symlink test path: {raw}")
        if path.is_file():
            result.add(raw)
    if not result:
        raise ShardError("git test inventory is empty")
    return result


def validate_manifest(manifest: Path = MANIFEST, repo: Path = REPO) -> dict:
    """Return staged lanes only when every source test is assigned once.

    Uses tracked and non-ignored untracked test files. This is file accounting,
    not proof of runtime pytest collection or of safe concurrent execution.
    """
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_object)
    except (OSError, json.JSONDecodeError) as exc:
        raise ShardError(f"manifest unavailable: {exc}") from exc
    keys = {"schema_version", "status", "timing_source_commit",
            "timing_evidence_sha256", "untimed_files", "parity", "lanes"}
    if not isinstance(data, dict) or set(data) != keys:
        raise ShardError("manifest root keys mismatch")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ShardError("schema_version must be integer 1")
    if data["status"] != "staged":
        raise ShardError("manifest must remain staged")
    for key, size in (("timing_source_commit", 40), ("timing_evidence_sha256", 64)):
        if not isinstance(data[key], str) or not re.fullmatch(r"[0-9a-f]{%d}" % size, data[key]):
            raise ShardError(f"invalid {key}")
    if data["parity"] != PARITY:
        raise ShardError("explicit model strict-parity repeat must be preserved")
    lanes = data["lanes"]
    if not isinstance(lanes, dict) or set(lanes) != set(ROLES):
        raise ShardError("exactly five compute lanes required")
    assigned = []
    for role, runner in ROLES.items():
        lane = lanes[role]
        if not isinstance(lane, dict) or set(lane) != {"runner", "core_files", "family_files"}:
            raise ShardError(f"invalid lane keys: {role}")
        if lane["runner"] != runner:
            raise ShardError(f"wrong runner for {role}")
        for group in ("core_files", "family_files"):
            files = lane[group]
            if not isinstance(files, list) or not files:
                raise ShardError(f"empty or malformed {role}/{group}")
            for path in files:
                if not _test_path(path):
                    raise ShardError(f"invalid test path: {path!r}")
                if _family(path) != (group == "family_files"):
                    raise ShardError(f"family/core misclassification: {path}")
                component = path.split("/", 1)[0]
                allowed = ({"strict_c_pipeline"} if role.startswith("oracle-")
                           else {"gem_pipeline", "english_meaning_pipeline"}
                           if role == "model" else {"scripts"})
                if group == "core_files" and component not in allowed:
                    raise ShardError(f"wrong core role for {path}")
                assigned.append(path)
    duplicates = sorted(path for path, count in Counter(assigned).items() if count != 1)
    if duplicates:
        raise ShardError(f"duplicate test assignments: {duplicates}")
    untimed = data["untimed_files"]
    if (not isinstance(untimed, list) or not all(_test_path(p) for p in untimed)
            or len(untimed) != len(set(untimed)) or not set(untimed) <= set(assigned)):
        raise ShardError("invalid untimed_files")
    discovered = _inventory(repo)
    unknown = sorted(set(assigned) - discovered)
    unassigned = sorted(discovered - set(assigned))
    if unknown or unassigned:
        raise ShardError(f"coverage drift: unknown={unknown}; unassigned={unassigned}")
    return lanes


def main() -> int:
    try:
        lanes = validate_manifest()
    except ShardError as exc:
        print(f"staged Swan shards invalid: {exc}", file=sys.stderr)
        return 1
    count = sum(len(lane["core_files"]) + len(lane["family_files"]) for lane in lanes.values())
    print(f"staged Swan shards: {len(lanes)} lanes, {count} files; activation disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
