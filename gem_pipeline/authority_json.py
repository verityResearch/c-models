"""Fail-closed JSON decoding for authority-bearing pipeline inputs."""

from __future__ import annotations

import json
import math
from typing import Any


def _reject_duplicate_pairs(
    pairs: list[tuple[str, Any]], label: str,
) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"{label} contains duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_nonfinite_constant(value: str, label: str) -> Any:
    raise ValueError(f"{label} contains non-finite JSON number: {value}")


def _parse_finite_float(value: str, label: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{label} contains non-finite JSON number: {value}")
    return parsed


def strict_json_loads(payload: str | bytes, *, label: str) -> Any:
    """Decode UTF-8 JSON while rejecting duplicate keys and non-finite numbers."""
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{label} is not valid UTF-8 JSON") from exc
    try:
        return json.loads(
            payload,
            object_pairs_hook=lambda pairs: _reject_duplicate_pairs(pairs, label),
            parse_constant=lambda value: _reject_nonfinite_constant(value, label),
            parse_float=lambda value: _parse_finite_float(value, label),
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is malformed JSON") from exc
