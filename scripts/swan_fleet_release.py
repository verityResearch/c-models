#!/usr/bin/env python3
"""Non-installing broker release authoring from reviewed mainline Git objects."""

from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import tarfile
import time
from typing import Any

from bounded_diagnostic_process import run_bounded_diagnostic
from build_english_judge_conversion_review_source_closure import OfflineGitObjects
import swan_fleet_broker as broker

MAX_COMMITS = 4096
MAX_COMMIT_BYTES = 256 * 1024
MAX_TREE_BYTES = 2 * 1024 * 1024
MAX_GIT_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_BYTES = 5 * 1024 * 1024
BUILD_SECONDS = 90.0
_OID = re.compile(r"[0-9a-f]{40}")
_SHA = re.compile(r"[0-9a-f]{64}")


class ReleaseUnavailable(ValueError):
    """No release/publication claim; late output may exist and must be inspected."""


@dataclass(frozen=True)
class Release:
    """Exact artifact bytes, not permission to install or execute them."""

    archive: bytes
    manifest: bytes
    source_commit: str
    mainline_commit: str
    source_bytes: int
    python_profile: str


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result: raise ReleaseUnavailable("duplicate response key")
        result[key] = value
    return result


def _published_mainline() -> str:
    # Authoring account's existing GitHub profile, not a new broker credential.
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        "GH_PROMPT_DISABLED": "1", "GH_PAGER": "cat"}
    for name in ("HOME", "XDG_CONFIG_HOME", "GH_CONFIG_DIR", "GH_TOKEN", "GITHUB_TOKEN"):
        if name in os.environ: env[name] = os.environ[name]
    result = run_bounded_diagnostic(["/usr/bin/gh", "api", "--hostname", "github.com",
        "--method", "GET", "-H", "X-GitHub-Api-Version: 2022-11-28",
        "repos/TonyRHouston/c-models/git/ref/heads/main"], timeout=15, env=env)
    if result.returncode or result.stderr:
        raise ReleaseUnavailable("published mainline unavailable")
    value = json.loads(result.stdout, object_pairs_hook=_unique)
    if (type(value) is not dict or value.get("ref") != "refs/heads/main"
            or type(value.get("object")) is not dict or value["object"].get("type") != "commit"
            or type(value["object"].get("sha")) is not str
            or _OID.fullmatch(value["object"]["sha"]) is None):
        raise ReleaseUnavailable("published mainline malformed")
    return value["object"]["sha"]


def _tree(raw: bytes) -> dict[bytes, tuple[bytes, str]]:
    """Parse authenticated SHA1 tree bytes without trusting a separate listing."""
    entries: dict[bytes, tuple[bytes, str]] = {}
    position = 0
    while position < len(raw):
        end = raw.index(b"\0", position)
        mode, name = raw[position:end].split(b" ", 1)
        if (not name or b"/" in name or name in {b".", b".."} or name in entries
                or mode not in {b"40000", b"100644", b"100755", b"120000", b"160000"}
                or end + 21 > len(raw) or len(entries) >= 16384):
            raise ReleaseUnavailable("malformed source tree")
        entries[name] = mode, raw[end + 1:end + 21].hex()
        position = end + 21
    return entries


def _commit(raw: bytes) -> tuple[str, tuple[str, ...]]:
    header = raw.split(b"\n\n", 1)[0].split(b"\n")
    if not header or re.fullmatch(rb"tree [0-9a-f]{40}", header[0]) is None:
        raise ReleaseUnavailable("commit tree unavailable")
    trees = [line for line in header if line.startswith(b"tree ")]
    parents = [line[7:].decode("ascii") for line in header if line.startswith(b"parent ")]
    if (len(trees) != 1 or len(parents) > 64 or len(set(parents)) != len(parents)
            or any(_OID.fullmatch(parent) is None for parent in parents)):
        raise ReleaseUnavailable("commit ancestry malformed")
    return header[0][5:].decode("ascii"), tuple(parents)


def _profile(raw: bytes) -> None:
    """Require declared current profile; this does not prove candidate code safety."""
    wanted = {"BROKER_ROOT", "MANIFEST_PATH", "PYTHON_PATH", "STDLIB_PATH", "PYTHON_PREFIXES", "MODULES", "FILES"}
    definitions: dict[str, ast.expr] = {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in wanted:
                if name in definitions: raise ReleaseUnavailable("duplicate bootstrap profile")
                definitions[name] = node.value
    if set(definitions) != wanted:
        raise ReleaseUnavailable("bootstrap profile incomplete")
    for name in ("BROKER_ROOT", "MANIFEST_PATH", "PYTHON_PATH", "STDLIB_PATH", "PYTHON_PREFIXES"):
        if ast.literal_eval(definitions[name]) != getattr(broker, name):
            raise ReleaseUnavailable("bootstrap paths differ from release profile")
    modules = definitions["MODULES"]
    if (not isinstance(modules, ast.Call) or not isinstance(modules.func, ast.Name)
            or modules.func.id != "frozenset" or len(modules.args) != 1 or modules.keywords
            or ast.literal_eval(modules.args[0]) != set(broker.MODULES)):
        raise ReleaseUnavailable("bootstrap module profile changed")
    expected = ast.parse('frozenset({"swan_fleet_broker.py", *(name + ".py" for name in MODULES)})', mode="eval").body
    if ast.dump(definitions["FILES"]) != ast.dump(expected):
        raise ReleaseUnavailable("bootstrap file declaration changed")


def build_release(repo: Path, *, source_commit: str, mainline_commit: str,
        policy_sha256: str, python_sha256: str, python_profile: str) -> Release:
    """Build from exact reviewed objects; no fetch, source execution or installation."""
    try:
        if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
            raise ReleaseUnavailable("Linux Python 3.12 authoring context required")
        if (any(type(value) is not str or _OID.fullmatch(value) is None
                for value in (source_commit, mainline_commit))
                or any(type(value) is not str or _SHA.fullmatch(value) is None
                    for value in (policy_sha256, python_sha256))):
            raise ReleaseUnavailable("explicit commit and independent SHA256 pins required")
        broker._python_layout(python_profile)
        deadline = time.monotonic() + BUILD_SECONDS
        def budget() -> None:
            if time.monotonic() >= deadline: raise ReleaseUnavailable("release build budget exhausted")
        budget()
        if _published_mainline() != mainline_commit:
            raise ReleaseUnavailable("reviewed mainline pin differs from publication")
        reader = OfflineGitObjects(repo)
        total = 0
        def read(oid: str, kind: str, maximum: int) -> bytes:
            nonlocal total
            budget()
            raw = reader.object_bytes(oid, kind, maximum)
            total += len(raw)
            budget()
            if total > MAX_GIT_BYTES: raise ReleaseUnavailable("Git byte budget exhausted")
            return raw
        pending, seen = deque([mainline_commit]), set()
        tree_oid = None
        while pending:
            oid = pending.popleft()
            if oid in seen: continue
            if len(seen) >= MAX_COMMITS: raise ReleaseUnavailable("ancestry budget exhausted")
            seen.add(oid)
            tree, parents = _commit(read(oid, "commit", MAX_COMMIT_BYTES))
            if oid == source_commit:
                tree_oid = tree
                break
            pending.extend(parents)
        if tree_oid is None: raise ReleaseUnavailable("source is not in reviewed mainline ancestry")
        root = _tree(read(tree_oid, "tree", MAX_TREE_BYTES))
        mode, scripts_oid = root[b"scripts"]
        if mode != b"40000": raise ReleaseUnavailable("scripts is not a tree")
        entries = _tree(read(scripts_oid, "tree", MAX_TREE_BYTES))
        sources: dict[str, bytes] = {}
        for name in sorted(broker.FILES):
            mode, oid = entries[name.encode("ascii")]
            if mode not in {b"100644", b"100755"}:
                raise ReleaseUnavailable("source is not a regular blob")
            data = read(oid, "blob", broker.MAX_FILE_BYTES)
            if not data: raise ReleaseUnavailable("empty source blob")
            ast.parse(data)  # Syntax only; never import or execute candidate source.
            sources[name] = data
        source_bytes = sum(map(len, sources.values()))
        if source_bytes > broker.MAX_SOURCE_BYTES: raise ReleaseUnavailable("source budget exhausted")
        _profile(sources["swan_fleet_broker.py"])
        manifest = (json.dumps({"schema_version": 2, "source_commit": source_commit,
            "policy_sha256": policy_sha256, "python_sha256": python_sha256, "python_profile": python_profile,
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}},
            sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        if len(manifest) > broker.MAX_MANIFEST_BYTES: raise ReleaseUnavailable("manifest budget exhausted")
        payload = {broker.BROKER_ROOT.lstrip("/") + "/" + name: data for name, data in sources.items()}
        payload[broker.MANIFEST_PATH.lstrip("/")] = manifest
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, data in sorted(payload.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o600 if name == broker.MANIFEST_PATH.lstrip("/") else 0o644
                archive.addfile(info, io.BytesIO(data))
        raw_archive = stream.getvalue()
        if len(raw_archive) > MAX_ARCHIVE_BYTES: raise ReleaseUnavailable("archive budget exhausted")
        budget()
        if _published_mainline() != mainline_commit:
            raise ReleaseUnavailable("published mainline changed during build")
        budget()
        return Release(raw_archive, manifest, source_commit, mainline_commit, source_bytes, python_profile)
    except Exception:
        raise ReleaseUnavailable("fleet release unavailable; no artifact returned") from None


def publish_release(release: Release, output: Path) -> None:
    """Publish one new owned inode; never replace/delete a pre-existing output."""
    try:
        _publish_release(release, output)
    except Exception:
        raise ReleaseUnavailable("artifact publication unavailable; preserve and inspect any output") from None


def _publish_release(release: Release, output: Path) -> None:
    parent_fd = held = None
    temporary = None
    try:
        output = Path(os.path.abspath(output))
        parent = output.parent
        if parent.resolve(strict=True) != parent or not 0 < len(release.archive) <= MAX_ARCHIVE_BYTES:
            raise ReleaseUnavailable("direct output directory and bounded artifact required")
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
        original_parent = os.fstat(parent_fd)
        def parent_check() -> None:
            named = os.stat(parent, follow_symlinks=False)
            current = os.fstat(parent_fd)
            if (parent.resolve(strict=True) != parent or not stat.S_ISDIR(named.st_mode) or (named.st_dev, named.st_ino) !=
                    (current.st_dev, current.st_ino) or (current.st_dev, current.st_ino) !=
                    (original_parent.st_dev, original_parent.st_ino)):
                raise ReleaseUnavailable("output directory changed")
        parent_check()
        temporary = ".fleet-release-" + secrets.token_hex(12) + ".tmp"
        held = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600, dir_fd=parent_fd)
        position = 0
        while position < len(release.archive):
            wrote = os.write(held, release.archive[position:])
            if wrote <= 0: raise ReleaseUnavailable("artifact write incomplete")
            position += wrote
        os.fsync(held)
        identity = os.fstat(held)
        parent_check()
        named = os.stat(temporary, dir_fd=parent_fd, follow_symlinks=False)
        if (named.st_dev, named.st_ino) != (identity.st_dev, identity.st_ino):
            raise ReleaseUnavailable("temporary artifact displaced")
        os.link(temporary, output.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
        published = os.stat(output.name, dir_fd=parent_fd, follow_symlinks=False)
        if (published.st_dev, published.st_ino) != (identity.st_dev, identity.st_ino):
            raise ReleaseUnavailable("published artifact displaced")
        parent_check()
        os.fsync(parent_fd)
        named = os.stat(temporary, dir_fd=parent_fd, follow_symlinks=False)
        if (named.st_dev, named.st_ino) != (identity.st_dev, identity.st_ino):
            raise ReleaseUnavailable("temporary artifact displaced before cleanup")
        os.unlink(temporary, dir_fd=parent_fd)
        temporary = None
        os.fsync(parent_fd)
        parent_check()
        published = os.stat(output.name, dir_fd=parent_fd, follow_symlinks=False)
        if ((published.st_dev, published.st_ino) != (identity.st_dev, identity.st_ino)
                or published.st_nlink != 1 or published.st_size != len(release.archive)):
            raise ReleaseUnavailable("published artifact displaced during completion")
    finally:
        try:
            if temporary is not None and held is not None and parent_fd is not None:
                try:
                    named = os.stat(temporary, dir_fd=parent_fd, follow_symlinks=False)
                    original = os.fstat(held)
                    if (named.st_dev, named.st_ino) == (original.st_dev, original.st_ino):
                        os.unlink(temporary, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
        finally:
            try:
                if held is not None: os.close(held)
            finally:
                if parent_fd is not None: os.close(parent_fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    for name in ("source-commit", "mainline-commit", "policy-sha256", "python-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--python-profile", choices=tuple(broker.PYTHON_PREFIXES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        artifact = build_release(args.repo, source_commit=args.source_commit, mainline_commit=args.mainline_commit,
            policy_sha256=args.policy_sha256, python_sha256=args.python_sha256, python_profile=args.python_profile)
        publish_release(artifact, args.output)
        print(json.dumps({"source_commit": artifact.source_commit, "mainline_commit": artifact.mainline_commit,
            "archive_sha256": hashlib.sha256(artifact.archive).hexdigest(), "archive_bytes": len(artifact.archive),
            "source_files": len(broker.FILES), "source_bytes": artifact.source_bytes,
            "python_profile": artifact.python_profile,
            "native_installed": False, "production_authority": False}, sort_keys=True))
        return 0
    except Exception:
        print("c-models: release unavailable; preserve and inspect any output", file=sys.stderr)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
