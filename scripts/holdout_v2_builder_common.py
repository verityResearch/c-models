"""Snapshot, digest, and immutable-publication helpers for holdout-v2 builders."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
from typing import Any


STRICT_C_MUTATION_CATALOG = (
    "collapse_trap_all_targets",
    "off_by_one",
    "wrong_arithmetic_op",
)


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"artifact contains duplicate JSON key: {key}")
        value[key] = item
    return value


def _strict_json_loads(payload: str) -> Any:
    return json.loads(
        payload,
        object_pairs_hook=_reject_duplicate_object_pairs,
        parse_constant=_reject_nonfinite_json_constant,
        parse_float=_parse_finite_json_float,
    )


def _reject_nonfinite_json_constant(value: str) -> Any:
    raise ValueError(f"artifact contains non-finite JSON number: {value}")


def _parse_finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"artifact contains non-finite JSON number: {value}")
    return parsed


def _read_regular_bytes(path: str | os.PathLike[str]) -> tuple[bytes, str]:
    absolute = os.path.abspath(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(absolute, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("dataset must be a singly-linked regular file")
        with os.fdopen(os.dup(descriptor), "rb") as handle:
            payload = handle.read()
        after = os.fstat(descriptor)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("dataset changed while being snapshotted")
    finally:
        os.close(descriptor)
    return payload, hashlib.sha256(payload).hexdigest()


def read_regular_json(path: str | os.PathLike[str]) -> tuple[Any, str]:
    payload, digest = _read_regular_bytes(path)
    try:
        return _strict_json_loads(payload.decode("utf-8")), digest
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("dataset must be valid UTF-8 JSON") from exc


def read_regular_json_binding(
    path: str | os.PathLike[str],
) -> tuple[Any, dict[str, Any]]:
    payload, digest = _read_regular_bytes(path)
    try:
        value = _strict_json_loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("artifact must be valid UTF-8 JSON") from exc
    return value, {"sha256": digest, "byte_length": len(payload)}


def read_regular_records(path: str | os.PathLike[str]) -> tuple[list[Any], str]:
    payload, digest = _read_regular_bytes(path)
    try:
        text = payload.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError("training corpus must be valid UTF-8") from exc
    try:
        value = _strict_json_loads(text)
    except json.JSONDecodeError:
        rows = []
        try:
            for line in text.splitlines():
                if line.strip():
                    rows.append(_strict_json_loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError("training corpus must be JSON or JSONL") from exc
        return rows, digest
    if isinstance(value, list):
        return value, digest
    if isinstance(value, dict):
        for key in ("samples", "data", "rows"):
            rows = value.get(key)
            if isinstance(rows, list):
                return rows, digest
    raise ValueError("training corpus must contain a record array")


def read_regular_records_binding(
    path: str | os.PathLike[str],
) -> tuple[list[Any], dict[str, Any]]:
    """Snapshot a JSON/JSONL record corpus and return its manifest binding."""
    payload, digest = _read_regular_bytes(path)
    try:
        text = payload.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError("training corpus must be valid UTF-8") from exc
    try:
        value = _strict_json_loads(text)
    except json.JSONDecodeError:
        rows = []
        try:
            for line in text.splitlines():
                if line.strip():
                    rows.append(_strict_json_loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError("training corpus must be JSON or JSONL") from exc
    else:
        if isinstance(value, list):
            rows = value
        elif isinstance(value, dict):
            rows = next((value[key] for key in ("samples", "data", "rows")
                         if isinstance(value.get(key), list)), None)
            if rows is None:
                raise ValueError("training corpus must contain a record array")
        else:
            raise ValueError("training corpus must contain a record array")
    return rows, {"sha256": digest, "byte_length": len(payload)}


def publish_json_exclusive(path: str | os.PathLike[str], value: Any) -> str:
    output = os.path.abspath(path)
    directory = os.path.dirname(output)
    os.makedirs(directory, exist_ok=True)
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite certificate: {output}")
    descriptor, temporary = tempfile.mkstemp(
        prefix=".holdout-v2-certificate-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise FileExistsError(
                f"refusing to overwrite certificate: {output}") from exc
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return output
