"""Bounded selected-path Git replay; no source designation or execution."""

from __future__ import annotations

import hashlib
from typing import Any, NoReturn

from english_judge_conversion_review_v2_source_bytes import bind_source_bytes
from validate_english_judge_conversion_review import ConversionReviewValidationError, canonical_json_bytes

MAX_COMMIT_BYTES = 1024 * 1024
MAX_TREE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_TREE_BYTES = 32 * 1024 * 1024
MAX_TREE_ENTRIES = 65536


def derive_selected_source_manifest(
    *, commit_oid: str, commit_bytes: bytes, trees: tuple[tuple[str, bytes], ...],
    sources: tuple[tuple[str, bytes], ...],
) -> bytes:
    """Derive exact synthetic manifest bytes; never accept a caller receipt."""
    replay = replay_selected_source_tree(
        commit_oid=commit_oid, commit_bytes=commit_bytes, trees=trees, sources=sources)
    return canonical_json_bytes({
        **replay, "kind": "synthetic_selected_source_manifest_v2", "schema_version": 2,
        "production_activation_authorized": False, "downstream_authority": False,
    })


def _fail(message: str) -> NoReturn:
    raise ConversionReviewValidationError(message)


def _valid_oid(value: object) -> bool:
    return type(value) is str and len(value) == 40 and all(c in "0123456789abcdef" for c in value)


def _oid(kind: str, payload: bytes) -> str:
    return hashlib.sha1(f"{kind} {len(payload)}\0".encode("ascii") + payload,
                        usedforsecurity=False).hexdigest()


def _parse_tree(raw: bytes, remaining_entries: int) -> dict[bytes, tuple[str, str]]:
    result: dict[bytes, tuple[str, str]] = {}
    offset = 0
    previous = b""
    while offset < len(raw):
        if len(result) >= remaining_entries:
            _fail("aggregate tree entry budget exceeded")
        space = raw.find(b" ", offset)
        end = raw.find(b"\0", space + 1)
        if space < offset or end < space or end + 21 > len(raw):
            _fail("truncated Git tree record")
        mode = raw[offset:space]
        name = raw[space + 1:end]
        if mode not in {b"40000", b"100644", b"100755", b"120000", b"160000"} \
                or name in {b"", b".", b".."} or b"/" in name or name in result:
            _fail("invalid Git tree mode or name")
        order = name + (b"/" if mode == b"40000" else b"\0")
        if order <= previous:
            _fail("Git tree ordering differs")
        previous = order
        result[name] = (mode.decode("ascii"), raw[end + 1:end + 21].hex())
        offset = end + 21
    return result


def replay_selected_source_tree(
    *, commit_oid: str, commit_bytes: bytes, trees: tuple[tuple[str, bytes], ...],
    sources: tuple[tuple[str, bytes], ...],
) -> dict[str, Any]:
    """Derive selected membership from objects, without trusting their origin."""
    if not _valid_oid(commit_oid) or type(commit_bytes) is not bytes \
            or not 0 < len(commit_bytes) <= MAX_COMMIT_BYTES:
        _fail("bounded exact commit required")
    if type(trees) is not tuple or not 1 <= len(trees) <= 128:
        _fail("bounded exact tree inventory required")
    objects: dict[str, bytes] = {}
    total = 0
    for item in trees:
        if type(item) is not tuple or len(item) != 2:
            _fail("exact tree tuple required")
        key, data = item
        if not _valid_oid(key) or key in objects or type(data) is not bytes \
                or len(data) > MAX_TREE_BYTES:
            _fail("invalid or duplicate tree object")
        total += len(data)
        if total > MAX_TOTAL_TREE_BYTES:
            _fail("aggregate tree budget exceeded")
        objects[key] = data
    if type(sources) is not tuple or not 1 <= len(sources) <= 128:
        _fail("bounded exact source inventory required")
    previous = ""
    total = 0
    for member in sources:
        if type(member) is not tuple or len(member) != 2:
            _fail("exact source tuple required")
        path, data = member
        if type(path) is not str or not path.isascii() or len(path) > 4096 \
                or not path.endswith(".py") or path <= previous \
                or "\\" in path or "\0" in path \
                or any(part in {"", ".", ".."} for part in path.split("/")) \
                or len(path.split("/")) > 32:
            _fail("sorted canonical bounded source path required")
        if type(data) is not bytes or len(data) > 1024 * 1024:
            _fail("bounded exact source bytes required")
        previous = path
        total += len(data)
        if total > 32 * 1024 * 1024:
            _fail("aggregate source budget exceeded")
    # All caller-controlled bounds pass before any hashing or parsing.
    if _oid("commit", commit_bytes) != commit_oid:
        _fail("commit object digest differs")
    headers, separator, _ = commit_bytes.partition(b"\n\n")
    lines = headers.split(b"\n")
    if not separator or not lines[0].startswith(b"tree ") \
            or sum(line.startswith(b"tree ") for line in lines) != 1:
        _fail("commit root-tree header malformed")
    root = lines[0][5:].decode("ascii", errors="replace")
    if not _valid_oid(root):
        _fail("commit root tree malformed")
    parsed = {}
    remaining_entries = MAX_TREE_ENTRIES
    for key, data in objects.items():
        if _oid("tree", data) != key:
            _fail("tree object digest differs")
        parsed[key] = _parse_tree(data, remaining_entries)
        remaining_entries -= len(parsed[key])
    used: set[str] = set()
    bindings = []
    members = []
    for path, data in sources:
        current = root
        parts = path.encode("ascii").split(b"/")
        for index, part in enumerate(parts):
            if current not in parsed:
                _fail("required source tree missing")
            used.add(current)
            record = parsed[current].get(part)
            if record is None:
                _fail("selected source path absent")
            mode, target = record
            if index < len(parts) - 1:
                if mode != "40000":
                    _fail("selected ancestor is not a directory")
                current = target
            else:
                if mode not in {"100644", "100755"}:
                    _fail("selected source is not a regular blob")
                digest = hashlib.sha256(data).hexdigest()
                bindings.append((path, target, digest))
                members.append({"path": path, "mode": mode, "git_blob_sha1": target,
                                "source_sha256": digest, "byte_length": len(data)})
    if used != set(objects):
        _fail("unused supplied tree objects")
    bind_source_bytes(sources=sources, bindings=tuple(bindings))
    return {
        "kind": "synthetic_selected_source_tree_replay_v2", "commit_oid": commit_oid,
        "commit_sha256": hashlib.sha256(commit_bytes).hexdigest(), "root_tree_oid": root,
        "members": members, "selected_path_membership_matched": True,
        "source_designation_authenticated": False, "complete_import_closure_proved": False,
        "source_executed": False, "runtime_closure_validated": False,
        "conversion_review_authority": False,
    }
