"""Transport records for authenticated English-judge requests.

The prompt service signs the returned receipt. This client module only builds
the exact request record and preserves the raw output/receipt for independent
validation by ``gem_pipeline/judge_authority.py``.
"""

from __future__ import annotations

import json
import secrets
from typing import Any, Mapping


_CONTEXT_KEYS = {"authority_request_sha256", "case_id"}


def decode_judge_json(raw: str) -> Any:
    """Reject ambiguous object members and non-JSON numeric constants on wire."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate judge JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError(f"invalid judge JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_constant=reject_constant)


def prepare_authority_request(
    context_value: Any,
    *,
    role: str,
    layer: str,
    endpoint: str,
    payload: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    if not isinstance(context_value, Mapping):
        raise ValueError("judge authority context must be an object")
    if set(context_value) != _CONTEXT_KEYS:
        raise ValueError("judge authority context keys are not exact")
    authority_request = context_value.get("authority_request_sha256")
    if (
        not isinstance(authority_request, str)
        or len(authority_request) != 64
        or any(ch not in "0123456789abcdef" for ch in authority_request)
    ):
        raise ValueError("judge authority request must be a lowercase SHA-256")
    case_id = context_value.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("judge authority case_id must be nonempty text")
    request_nonce = secrets.token_hex(32)
    record = {
        "schema_version": 1,
        "kind": "judge_prompt_request",
        "role": role,
        "layer": layer,
        "endpoint": endpoint.rstrip("/") + "/prompt",
        "authority_request_sha256": authority_request,
        "case_id": case_id,
        "request_nonce": request_nonce,
        "payload": dict(payload),
    }
    headers = {
        "X-C-Models-Authority-Request": authority_request,
        "X-C-Models-Authority-Case": case_id,
        "X-C-Models-Judge-Role": role,
        "X-C-Models-Judge-Layer": layer,
        "X-C-Models-Request-Nonce": request_nonce,
    }
    return headers, record


def capture_authority_evidence(
    request: Mapping[str, Any], response_envelope: Any,
) -> dict[str, Any]:
    if not isinstance(response_envelope, Mapping):
        return {"request": dict(request), "output": None, "receipt": None}
    return {
        "request": dict(request),
        "output": response_envelope.get("output"),
        "receipt": response_envelope.get("authority_receipt"),
    }
