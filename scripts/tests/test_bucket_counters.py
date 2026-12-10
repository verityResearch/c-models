"""Tests for bucket_counters — Phase 1c admit-outcome telemetry contracts."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io

import pytest

from bucket_counters import (
    emit_summary_to,
    get_bucket_counts,
    record_admit_outcome,
    reset_bucket_counters,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_bucket_counters()
    yield
    reset_bucket_counters()


def test_initial_counts_all_zero():
    counts = get_bucket_counts()
    assert all(v == 0 for v in counts.values())


def test_get_counts_returns_copy():
    snap = get_bucket_counts()
    snap["multi_test_total"] = 999
    assert get_bucket_counts()["multi_test_total"] == 0


def test_multi_test_admitted_increments_bucket_2():
    record_admit_outcome(is_multi_test=True, admitted=True)
    counts = get_bucket_counts()
    assert counts["multi_test_total"] == 1
    assert counts["multi_test_admitted"] == 1
    assert counts["multi_test_rejected_failed"] == 0


def test_multi_test_test_failure_increments_bucket_1():
    """admit_c_quad rejection with a fail-class failure_kind → bucket 1."""
    for kind in ("compilation", "execution", "testbench_rejection",
                 "spec_overflow_narrowing_quarantined", "wrong_code"):
        reset_bucket_counters()
        record_admit_outcome(is_multi_test=True, admitted=False, failure_kind=kind)
        counts = get_bucket_counts()
        assert counts["multi_test_rejected_failed"] == 1, f"kind={kind!r} not bucket-1"


def test_multi_test_inconclusive_increments_bucket_4():
    """admit_c_quad rejection with inconclusive failure_kind → bucket 4."""
    for kind in ("unprobeable_target", "discrimination_inconclusive", "inconclusive"):
        reset_bucket_counters()
        record_admit_outcome(is_multi_test=True, admitted=False, failure_kind=kind)
        counts = get_bucket_counts()
        assert counts["multi_test_rejected_inconclusive"] == 1, f"kind={kind!r} not bucket-4"


def test_multi_test_unknown_kind_increments_other():
    """Unknown / merge_failure / new-kind goes into the catch-all so the operator
    can see novel failure modes accumulate."""
    record_admit_outcome(is_multi_test=True, admitted=False, failure_kind="merge_failure")
    counts = get_bucket_counts()
    assert counts["multi_test_rejected_other"] == 1


def test_single_test_counters_independent_from_multi():
    """Single-test routing has its own admit/reject counters — operator sees
    both rates to compare multi-test admit rate vs single-test baseline."""
    record_admit_outcome(is_multi_test=False, admitted=True)
    record_admit_outcome(is_multi_test=False, admitted=False, failure_kind="execution")
    counts = get_bucket_counts()
    assert counts["single_test_total"] == 2
    assert counts["single_test_admitted"] == 1
    assert counts["single_test_rejected"] == 1
    # Multi-test counters untouched
    assert counts["multi_test_total"] == 0


def test_emit_summary_writes_to_stream():
    record_admit_outcome(is_multi_test=True, admitted=True)
    record_admit_outcome(is_multi_test=True, admitted=False, failure_kind="execution")
    record_admit_outcome(is_multi_test=False, admitted=True)
    buf = io.StringIO()
    emit_summary_to(buf)
    out = buf.getvalue()
    assert "bucket counters" in out
    assert "multi-test samples: 2" in out
    assert "admitted (bucket 2):" in out
    assert "single-test samples: 1" in out


def test_emit_summary_includes_iter_2_signal_when_inconclusive_present():
    """Sp's intent: the inconclusive-rejection rate is the iter-2 partial-admit
    signal. Surface it explicitly in the summary so operator sees it."""
    record_admit_outcome(is_multi_test=True, admitted=False, failure_kind="inconclusive")
    record_admit_outcome(is_multi_test=True, admitted=True)
    buf = io.StringIO()
    emit_summary_to(buf)
    out = buf.getvalue()
    assert "iter-2 partial-admit signal" in out


def test_emit_summary_omits_rates_when_no_samples():
    """No samples → no rate lines (avoid division by zero / empty noise)."""
    buf = io.StringIO()
    emit_summary_to(buf)
    out = buf.getvalue()
    assert "admit rate" not in out
