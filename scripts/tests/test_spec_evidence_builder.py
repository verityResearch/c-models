"""Tests for the producer-side spec_evidence builder (axis D Phase-2).

Pins the Phase-1-shape compatibility contract (c-strict's binding recommendation:
reuse Phase-1 shape verbatim, additive-only) + the producer_claim shape
contract (sp's divergence-counter requires bound + rationale).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from spec_evidence import (
    build,
    is_phase1_compatible,
    with_producer_claim,
)


# ---- Phase-1 shape compatibility (c-strict's binding contract) ----


def test_minimal_admit_record_phase1_compatible():
    ev = build(task_justified=True, evidence=["spec explicitly bounds n <= 46340"])
    assert is_phase1_compatible(ev)
    assert ev["verdict"] == "admit"
    assert ev["errors"] == []
    assert "producer_claim" not in ev


def test_record_without_producer_claim_has_no_extra_field():
    """Absence test: a Phase-2 record with no producer_claim must NOT carry the
    field — a None value or empty dict would diverge from Phase-1 readers
    that don't expect the key at all."""
    ev = build(task_justified=False, evidence=[])
    assert "producer_claim" not in ev


def test_record_with_producer_claim_carries_three_fields():
    ev = build(
        task_justified=True,
        evidence=["domain narrowing claim follows"],
        producer_claim={
            "type": "domain_narrowing",
            "bound": "n <= 46340",
            "rationale": "INT_MAX/sqrt(2) ceiling: above this n*n overflows int32",
        },
    )
    assert "producer_claim" in ev
    claim = ev["producer_claim"]
    assert claim["type"] == "domain_narrowing"
    assert claim["bound"] == "n <= 46340"
    assert "INT_MAX" in claim["rationale"]


# ---- Validation: malformed inputs caught at construction ----


def test_admit_with_empty_evidence_raises():
    """task_justified=True with no evidence is malformed; the judge would treat
    it as inconclusive anyway, but catching here is closer to the bug."""
    with pytest.raises(ValueError, match="task_justified=True"):
        build(task_justified=True, evidence=[])


def test_non_string_evidence_raises():
    with pytest.raises(ValueError, match="evidence\\[0\\]"):
        build(task_justified=True, evidence=[None])


def test_empty_string_evidence_raises():
    with pytest.raises(ValueError, match="evidence\\[1\\]"):
        build(task_justified=True, evidence=["good evidence", "   "])


def test_invalid_verdict_raises():
    with pytest.raises(ValueError, match="verdict must be"):
        build(task_justified=True, evidence=["e"], verdict="maybe")


def test_partial_producer_claim_raises():
    """Sp's divergence-counter needs all three fields; partial claims are
    malformed because the counter can't compare a missing bound."""
    with pytest.raises(ValueError, match="missing required field 'rationale'"):
        build(
            task_justified=True, evidence=["e"],
            producer_claim={"type": "domain_narrowing", "bound": "n <= 46340"},
        )


def test_producer_claim_with_empty_field_raises():
    with pytest.raises(ValueError, match="missing required field 'bound'"):
        build(
            task_justified=True, evidence=["e"],
            producer_claim={"type": "domain_narrowing", "bound": "", "rationale": "r"},
        )


# ---- Immutable update helper ----


def test_with_producer_claim_returns_new_record():
    """Mutation-safety: callers that build the Phase-1 record first and decide
    narrowing separately should get a new dict, not a mutation of the input."""
    original = build(task_justified=True, evidence=["e"])
    augmented = with_producer_claim(
        original, type="domain_narrowing", bound="n <= 100",
        rationale="example bound",
    )
    assert "producer_claim" not in original
    assert "producer_claim" in augmented
    assert augmented["producer_claim"]["bound"] == "n <= 100"


def test_with_producer_claim_requires_all_three():
    original = build(task_justified=True, evidence=["e"])
    with pytest.raises(ValueError, match="all required"):
        with_producer_claim(original, type="", bound="b", rationale="r")


# ---- Phase-1 compatibility detector ----


def test_is_phase1_compatible_accepts_phase1_only_record():
    """A bare Phase-1 record (no producer_claim) is fully Phase-1-compatible."""
    p1 = {
        "task_justified": False,
        "evidence": [],
        "verdict": "inconclusive",
        "errors": ["judge not configured"],
    }
    assert is_phase1_compatible(p1)


def test_is_phase1_compatible_accepts_phase2_record():
    """Phase-2 record (with producer_claim) is STILL Phase-1-compatible because
    the additive field doesn't break Phase-1 consumers."""
    p2 = build(
        task_justified=True, evidence=["e"],
        producer_claim={"type": "domain_narrowing", "bound": "b", "rationale": "r"},
    )
    assert is_phase1_compatible(p2)


def test_is_phase1_compatible_rejects_missing_field():
    bad = {"task_justified": True, "evidence": [], "verdict": "admit"}
    # Missing 'errors'
    assert not is_phase1_compatible(bad)


def test_is_phase1_compatible_rejects_wrong_verdict_value():
    bad = {
        "task_justified": True, "evidence": ["e"],
        "verdict": "maybe", "errors": [],
    }
    assert not is_phase1_compatible(bad)
