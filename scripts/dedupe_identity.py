"""Shared canonical identities for candidate dedupe tools.

This module is deliberately side-effect free. Domain labels are part of the
identity so English and Strict-C rows cannot alias merely because their JSON
payloads happen to match.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> bytes:
    """Return the strict, deterministic JSON representation used for hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def candidate_exact_key(domain: str, candidate: dict[str, Any]) -> str:
    """Return a domain-scoped SHA-256 identity for one candidate."""
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be a non-empty string")
    if not isinstance(candidate, dict):
        raise TypeError("candidate must be a JSON object")
    return hashlib.sha256(canonical_json({"domain": domain,
                                          "candidate": candidate})).hexdigest()
