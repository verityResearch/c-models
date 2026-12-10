"""Export an allowlisted source candidate from exact local Git objects."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
from typing import Any


INVENTORY_PATH = "scripts/standalone_runtime/source-files.tsv"
MANIFEST_PATH = "SOURCE_MANIFEST.json"
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_FILES = 256


def _git(repo: Path, *args: str) -> bytes:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                       GIT_TERMINAL_PROMPT="0")
    result = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), *args],
        env=environment, capture_output=True, timeout=30, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def _blob(repo: Path, identity: str, limit: int = MAX_FILE_BYTES) -> bytes:
    size = int(_git(repo, "cat-file", "-s", identity))
    if size < 0 or size > limit:
        raise ValueError(f"source blob exceeds byte limit: {identity}")
    raw = _git(repo, "cat-file", "blob", identity)
    if len(raw) != size:
        raise ValueError(f"source blob size changed: {identity}")
    return raw


def _path(value: str) -> None:
    if (not value or len(value) > 240
            or re.fullmatch(r"[A-Za-z0-9_./-]+", value) is None
            or value.startswith("/")
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"invalid source inventory path: {value!r}")


def _inventory(raw: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t")
    if reader.fieldnames != ["role", "source", "path"]:
        raise ValueError("source inventory header must be role, source, path")
    rows = list(reader)
    if not rows or len(rows) > MAX_FILES:
        raise ValueError("source inventory must contain 1 through 256 files")
    destinations = {MANIFEST_PATH}
    for row in rows:
        if set(row) != {"role", "source", "path"} or any(
                not isinstance(value, str) for value in row.values()):
            raise ValueError("malformed source inventory row")
        if row["role"] not in {"runtime", "maintenance"}:
            raise ValueError("unknown source inventory role")
        _path(row["source"])
        _path(row["path"])
        if row["path"] in destinations:
            raise ValueError("duplicate or reserved source destination")
        destinations.add(row["path"])
    for destination in destinations:
        if any(str(parent) in destinations
               for parent in PurePosixPath(destination).parents):
            raise ValueError("source destinations have a file/directory collision")
    return sorted(rows, key=lambda row: row["path"])


def export_source(repo: Path, revision: str, output: Path) -> dict[str, Any]:
    """Write one deterministic private source tar; never select a release model.

    The caller reviews the exact commit and its inventory. This exports regular
    Git blobs without importing source, applying filters, reading working files,
    fetching history, or modifying the repository. The output directory must
    already exist and be controlled by the caller.
    """
    repo, output = Path(repo).resolve(), Path(output).absolute()
    if not isinstance(revision, str) or re.fullmatch(
            r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision) is None:
        raise ValueError("revision must be an exact full lowercase commit id")
    if os.path.lexists(output):
        raise FileExistsError(output)
    resolved = _git(repo, "rev-parse", "--verify", revision + "^{commit}").decode().strip()
    if resolved != revision:
        raise ValueError("revision must name the commit itself, not a tag")
    inventory_entry = _git(repo, "ls-tree", "-z", revision, "--", INVENTORY_PATH)
    if not inventory_entry.startswith((b"100644 blob ", b"100755 blob ")):
        raise ValueError("source inventory must be a regular committed file")
    inventory_raw = _blob(repo, revision + ":" + INVENTORY_PATH, 128 * 1024)
    rows = _inventory(inventory_raw)
    entries = _git(repo, "ls-tree", "-rz", "--full-tree", revision, "--",
                   *sorted({row["source"] for row in rows}))
    blobs: dict[str, tuple[str, str]] = {}
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode("ascii").split()
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise ValueError("source inventory requires regular Git blobs")
        blobs[name.decode("utf-8")] = (mode, oid)
    if set(blobs) != {row["source"] for row in rows}:
        raise ValueError("source inventory contains missing files or directories")

    files: list[tuple[str, int, bytes]] = []
    records = []
    total = 0
    for row in rows:
        mode, oid = blobs[row["source"]]
        raw = _blob(repo, oid)
        total += len(raw)
        if total > MAX_TOTAL_BYTES:
            raise ValueError("source inventory exceeds total byte limit")
        files.append((row["path"], int(mode, 8) & 0o777, raw))
        records.append({
            **row, "git_blob": oid, "mode": mode, "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    manifest = {
        "schema_version": 1, "kind": "private-source-candidate",
        "source_commit": revision,
        "source_tree": _git(repo, "rev-parse", revision + "^{tree}").decode().strip(),
        "source_inventory_sha256": hashlib.sha256(inventory_raw).hexdigest(),
        "release_model": None, "release_ready": False, "files": records,
    }
    manifest_raw = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    files.append((MANIFEST_PATH, 0o644, manifest_raw))

    # Complete the tar before linking it into its no-clobber destination.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                prefix="." + output.name + ".", dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            with tarfile.open(fileobj=handle, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for name, mode, raw in sorted(files):
                    member = tarfile.TarInfo(name)
                    member.mode, member.size = mode, len(raw)
                    archive.addfile(member, io.BytesIO(raw))
            handle.flush()
            os.fsync(handle.fileno())
        with temporary.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        size = temporary.stat().st_size
        os.link(temporary, output, follow_symlinks=False)
    finally:
        if temporary is not None:
            temporary.unlink()
    return {"path": str(output), "bytes": size, "sha256": digest,
            "source_commit": revision, "source_files": len(records),
            "release_ready": False}


def main() -> int:
    """Export an exact committed source candidate without external services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = export_source(args.repo, args.revision, args.output)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"source export refused: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
