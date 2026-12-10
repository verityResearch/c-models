"""Tests for TestEntry — the canonical sample-test schema for Axes A/B/D.

Pins the by-construction contracts that the rest of iter-1 builds on:
  - polarity/spec_failure_mode coupling enforced at __post_init__
  - stamp_verified raises on polarity-vs-admitted mismatch (sp's contract)
  - JSONL round-trip preserves all fields (no silent field-loss for legacy rows)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from sample_test_entry import TestEntry, from_dict, stamp_verified


def test_positive_default_polarity():
    e = TestEntry(input=3, expected=9, discriminates_because="boundary:n=3")
    assert e.polarity == "positive"
    assert e.spec_failure_mode is None
    assert e.verified_admitted is None


def test_negative_requires_failure_mode():
    # Sp's by-construction contract: a "claimed wrong" sample with no failure
    # mode is indistinguishable from a positive and would silently corrupt the
    # chosen/rejected partition. Field-level catch closer to the bug than audit.
    with pytest.raises(ValueError, match="spec_failure_mode"):
        TestEntry(input=3, expected=9, discriminates_because="off-by-one",
                  polarity="negative")


def test_positive_must_not_carry_failure_mode():
    # Inverse: a positive (spec-correct) sample naming a bug-class is malformed
    # — positives are not labeled bugs. Catch up front, not at audit time.
    with pytest.raises(ValueError, match="positive.*must not"):
        TestEntry(input=3, expected=9, discriminates_because="interior:n=3",
                  polarity="positive", spec_failure_mode="off_by_one")


def test_negative_with_failure_mode_constructs():
    e = TestEntry(input=3, expected=10, discriminates_because="off-by-one+1",
                  polarity="negative", spec_failure_mode="off_by_one")
    assert e.polarity == "negative"
    assert e.spec_failure_mode == "off_by_one"


def test_to_dict_roundtrip_positive():
    e = TestEntry(input={"a": 1, "b": 2}, expected=3,
                  discriminates_because="interior:sum")
    rt = from_dict(e.to_dict())
    assert rt == e


def test_to_dict_roundtrip_negative_with_verified_stamp():
    e = TestEntry(input=10, expected=20, discriminates_because="bound:overflow",
                  polarity="negative", spec_failure_mode="signed_overflow",
                  verified_admitted=False)
    rt = from_dict(e.to_dict())
    assert rt == e


def test_from_dict_legacy_row_defaults_polarity_positive():
    # Legacy rows pre-dating polarity field still load cleanly as positives.
    legacy = {"input": 5, "expected": 25, "discriminates_because": "interior:n=5"}
    rt = from_dict(legacy)
    assert rt.polarity == "positive"
    assert rt.spec_failure_mode is None


def test_stamp_verified_positive_admitted_ok():
    e = TestEntry(input=5, expected=25, discriminates_because="interior:n=5")
    stamped = stamp_verified(e, admitted=True)
    assert stamped.verified_admitted is True
    # Frozen dataclass: original unchanged.
    assert e.verified_admitted is None


def test_stamp_verified_negative_rejected_ok():
    e = TestEntry(input=5, expected=26, discriminates_because="off-by-one+1",
                  polarity="negative", spec_failure_mode="off_by_one")
    stamped = stamp_verified(e, admitted=False)
    assert stamped.verified_admitted is False


def test_stamp_verified_positive_rejected_raises():
    # A spec-correct case that the discrimination floor REJECTS is a contract
    # violation: producer must investigate before emitting (something about the
    # case is malformed, or the floor has a soundness bug worth surfacing).
    e = TestEntry(input=5, expected=25, discriminates_because="interior:n=5")
    with pytest.raises(ValueError, match="positive.*rejected"):
        stamp_verified(e, admitted=False)


def test_stamp_verified_negative_admitted_raises():
    # Sp's contract: a "claimed wrong" sample that admits means either the
    # failure_mode label is wrong OR the discrimination floor missed the bug.
    # Either way, do not emit — chosen/rejected partition would classify a
    # real bug as the chosen response.
    e = TestEntry(input=5, expected=26, discriminates_because="off-by-one+1",
                  polarity="negative", spec_failure_mode="off_by_one")
    with pytest.raises(ValueError, match="negative.*ADMITTED"):
        stamp_verified(e, admitted=True)
