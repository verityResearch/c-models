"""Pure source-byte bindings; no diagnostic or runtime loading helpers."""

from __future__ import annotations

import hashlib
from typing import Any

from validate_english_judge_conversion_review import ConversionReviewValidationError

MAX_SOURCE_BYTES = 1024 * 1024
MAX_SOURCE_GRAPH_BYTES = 32 * 1024 * 1024


def bind_source_bytes(
    *, sources: tuple[tuple[str, bytes], ...],
    bindings: tuple[tuple[str, str, str], ...],
) -> dict[str, Any]:
    """Match original bytes to Git/SHA-256 identifiers, not trusted provenance."""
    if type(sources) is not tuple or not 1 <= len(sources) <= 128 \
            or type(bindings) is not tuple or len(bindings) != len(sources):
        raise ConversionReviewValidationError("bounded exact source inventories required")
    previous = ""
    total = 0
    for member, binding in zip(sources, bindings, strict=True):
        if type(member) is not tuple or len(member) != 2 \
                or type(binding) is not tuple or len(binding) != 3:
            raise ConversionReviewValidationError("exact source and binding tuples required")
        path, data = member
        if type(path) is not str or not path.isascii() or not path.endswith(".py") \
                or len(path) > 4096 or any(c in path for c in ("\\", "\0")) \
                or any(part in {"", ".", ".."} for part in path.split("/")) \
                or path <= previous:
            raise ConversionReviewValidationError("sorted canonical source paths required")
        previous = path
        if type(data) is not bytes or len(data) > MAX_SOURCE_BYTES:
            raise ConversionReviewValidationError("bounded exact source bytes required")
        total += len(data)
        if total > MAX_SOURCE_GRAPH_BYTES:
            raise ConversionReviewValidationError("aggregate source byte budget exceeded")
        if type(binding[0]) is not str or binding[0] != path:
            raise ConversionReviewValidationError("source inventory paths differ")
        for value, length in zip(binding[1:], (40, 64), strict=True):
            if type(value) is not str or len(value) != length \
                    or any(c not in "0123456789abcdef" for c in value):
                raise ConversionReviewValidationError("canonical source digests required")
    # No hashing until the complete input inventory passes type and size checks.
    for (path, data), (_, oid, digest) in zip(sources, bindings, strict=True):
        framed = f"blob {len(data)}\0".encode("ascii") + data
        if hashlib.sha1(framed, usedforsecurity=False).hexdigest() != oid \
                or hashlib.sha256(data).hexdigest() != digest:
            raise ConversionReviewValidationError("original source digests differ: " + path)
    return {
        "kind": "synthetic_source_byte_bindings_v2",
        "source_bytes_matched": True, "member_count": len(sources),
        "source_byte_length": total, "source_executed": False,
        "commit_tree_authenticated": False, "complete_import_closure_proved": False,
        "runtime_closure_validated": False, "conversion_review_authority": False,
    }

