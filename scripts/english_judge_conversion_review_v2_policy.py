"""D-20260905-07's pinned V2 policy contract, not a review validator.

This module checks only supplied policy bytes. It does not load evidence,
perform signing or I/O, validate custody/runtime/history, or grant production
or conversion-review authority. All protocol operations remain unimplemented.
"""

from __future__ import annotations

import hashlib
from typing import Any

from validate_english_judge_conversion_review import (
    ConversionReviewValidationError,
    parse_canonical_json,
)


POLICY_FILE_SHA256 = "bcbad7af881a3e6282d98d756c14cf8fd72139ca80bc62a4f1ca2ce117f18676"
MAX_POLICY_BYTES = 65536


def validate_policy_contract_bytes(data: bytes) -> dict[str, Any]:
    """Check the pinned canonical policy and return only non-authority markers.

    Reject non-exact byte types before invoking any operand behavior and reject
    unknown content by the built-in digest before parsing. The size bound and
    absence of a caller-selected digest prevent this small contract check from
    becoming a general untrusted-document parser or alternate-policy gate.
    """
    if type(data) is not bytes:
        raise ConversionReviewValidationError(
            "V2 policy contract requires exact built-in bytes"
        )
    if not 0 < len(data) <= MAX_POLICY_BYTES:
        raise ConversionReviewValidationError(
            "V2 policy contract must contain 1 through 65536 bytes"
        )
    actual_digest = hashlib.sha256(data).hexdigest()
    if actual_digest != POLICY_FILE_SHA256:
        raise ConversionReviewValidationError(
            "V2 policy bytes do not match the pinned contract"
        )
    policy = parse_canonical_json(
        data, label="V2 policy contract", pretty=True
    )
    return {
        "schema_version": 2,
        "kind": "english_judge_conversion_review_policy_contract_check_v2",
        "profile": policy["profile"],
        "policy_file_sha256": actual_digest,
        "approved_design_sha256": policy["approved_design"]["sha256"],
        "proof_scope": "exact_pinned_policy_bytes_only",
        "non_authoritative": True,
        "production_activation_authorized": False,
        "conversion_review_authority": False,
        "downstream_authority": False,
        "protected_inputs_consumed": False,
    }
