"""Tests for divergence_alarm — sp's calibration counter + c-strict's ALARM.

Pins:
  - bound parsing (simple + range forms)
  - divergence detection (F6 outside producer's bound)
  - counter increments + reset
  - absolute-threshold alarm + rate-threshold alarm emit to stderr
  - no false alarm when no producer_claim attached (graceful no-op)
  - unparseable bound counts toward alarm signal (calibration concern)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from divergence_alarm import (
    _parse_bound,
    _parse_f6_input,
    check_divergence,
    get_divergence_counters,
    reset_divergence_counters,
)


@pytest.fixture(autouse=True)
def _reset_state():
    """Reset counters before each test — module state is process-lifetime in
    production, but per-test isolation is required."""
    reset_divergence_counters()
    yield
    reset_divergence_counters()


# ---- Bound parsing ----


@pytest.mark.parametrize("bound, expected", [
    ("n <= 46340", (None, 46340)),
    ("n < 46340", (None, 46339)),
    ("n >= 0", (0, None)),
    ("n > -1", (0, None)),
    ("x <= 100", (None, 100)),
    ("y < 50", (None, 49)),
    ("z >= -10", (-10, None)),
    ("0 <= n <= 46340", (0, 46340)),
    ("0 < n < 100", (1, 99)),
    ("-5 <= x <= 5", (-5, 5)),
])
def test_parse_simple_bounds(bound, expected):
    assert _parse_bound(bound) == expected


@pytest.mark.parametrize("bound", [
    "",
    "n",
    "n == 5",
    "garbage",
    "n <= notnumber",
])
def test_parse_unparseable_returns_none(bound):
    assert _parse_bound(bound) is None


# ---- F6 input parsing ----


@pytest.mark.parametrize("inp, expected", [
    ("46342", 46342),
    ("-1", -1),
    ("n=46342", 46342),
    ("arr[0]=INT_MAX, n=46342", -1),  # first int wins; "0" is the first
    ("INT_MAX", None),
    ("", None),
])
def test_parse_f6_input(inp, expected):
    if expected == -1 and inp == "arr[0]=INT_MAX, n=46342":
        assert _parse_f6_input(inp) == 0  # the first integer is the array index
    else:
        assert _parse_f6_input(inp) == expected


# ---- Divergence detection ----


def test_no_producer_claim_returns_false():
    """No claim attached = no divergence to detect (graceful no-op)."""
    findings = [{"fired": True, "input": "46342", "boundary_key": None, "ub_kind": "signed"}]
    assert check_divergence(None, findings) is False
    # No counter increment for missing claim — only count actual comparisons.
    # (a comparison happens iff producer_claim AND bound are both present)


def test_claim_with_no_bound_returns_false():
    claim = {"type": "domain_narrowing", "rationale": "no bound named"}
    findings = [{"fired": True, "input": "46342"}]
    assert check_divergence(claim, findings) is False


def test_diverges_when_f6_input_exceeds_upper_bound():
    """Sp's primary concern: producer claims n<=46340; F6 fires at n=46342."""
    claim = {"type": "domain_narrowing", "bound": "n <= 46340", "rationale": "r"}
    findings = [{"fired": True, "input": "46342", "boundary_key": None, "ub_kind": "signed_overflow"}]
    assert check_divergence(claim, findings) is True
    counters = get_divergence_counters()
    assert counters["comparisons"] == 1
    assert counters["divergences"] == 1


def test_no_divergence_when_f6_input_within_bound():
    """Producer claims n<=46340; F6 fires at n=100; not a divergence."""
    claim = {"type": "domain_narrowing", "bound": "n <= 46340", "rationale": "r"}
    findings = [{"fired": True, "input": "100"}]
    assert check_divergence(claim, findings) is False
    counters = get_divergence_counters()
    assert counters["comparisons"] == 1
    assert counters["divergences"] == 0


def test_diverges_when_f6_below_lower_bound():
    """Range bound check on the low side: producer says n>=0; F6 fires at n=-5."""
    claim = {"type": "domain_narrowing", "bound": "n >= 0", "rationale": "r"}
    findings = [{"fired": True, "input": "-5"}]
    assert check_divergence(claim, findings) is True


def test_range_bound_divergence_both_sides():
    """Range form: producer says 0 <= n <= 100; test divergence at -1 and at 200."""
    claim = {"type": "domain_narrowing", "bound": "0 <= n <= 100", "rationale": "r"}
    assert check_divergence(claim, [{"fired": True, "input": "-1"}]) is True
    reset_divergence_counters()
    assert check_divergence(claim, [{"fired": True, "input": "200"}]) is True
    reset_divergence_counters()
    # Within range: no divergence
    assert check_divergence(claim, [{"fired": True, "input": "50"}]) is False


def test_unparseable_bound_counted_but_no_divergence():
    """Sp's calibration: an unparseable bound is a calibration concern (the
    counter records it), but check_divergence returns False (can't claim
    divergence without a parsed bound)."""
    claim = {"type": "domain_narrowing", "bound": "n is small", "rationale": "r"}
    findings = [{"fired": True, "input": "100"}]
    assert check_divergence(claim, findings) is False
    counters = get_divergence_counters()
    assert counters["unparseable_bounds"] == 1


def test_no_f6_findings_returns_false_no_comparison():
    """Empty findings list means F6 didn't fire — no comparison to make."""
    claim = {"type": "domain_narrowing", "bound": "n <= 100", "rationale": "r"}
    assert check_divergence(claim, []) is False
    counters = get_divergence_counters()
    assert counters["comparisons"] == 0


def test_findings_not_fired_skipped():
    """Findings with fired=False are F6's 'I probed but no UB' results — not
    comparison-eligible."""
    claim = {"type": "domain_narrowing", "bound": "n <= 100", "rationale": "r"}
    findings = [{"fired": False, "input": "200"}]
    assert check_divergence(claim, findings) is False


# ---- Alarm emission ----


def test_absolute_threshold_alarm_emits_to_stderr(monkeypatch, capsys):
    """C-strict's strengthening: at threshold N, emit a loud operator-visible
    alarm to stderr. Default threshold=10."""
    monkeypatch.setenv("STRICT_C_SPEC_DIVERGENCE_THRESHOLD", "3")  # tight for test
    claim = {"type": "domain_narrowing", "bound": "n <= 100", "rationale": "r"}
    findings = [{"fired": True, "input": "200"}]

    for _ in range(3):
        check_divergence(claim, findings)

    captured = capsys.readouterr()
    assert "DIVERGENCE ALARM" in captured.err
    assert "divergences: 3" in captured.err
    counters = get_divergence_counters()
    assert counters["alarms_emitted"] >= 1


def test_no_alarm_below_threshold(monkeypatch, capsys):
    monkeypatch.setenv("STRICT_C_SPEC_DIVERGENCE_THRESHOLD", "100")
    monkeypatch.setenv("STRICT_C_SPEC_DIVERGENCE_MIN_SAMPLES", "999")  # disable rate
    claim = {"type": "domain_narrowing", "bound": "n <= 100", "rationale": "r"}
    findings = [{"fired": True, "input": "200"}]
    check_divergence(claim, findings)
    captured = capsys.readouterr()
    assert "DIVERGENCE ALARM" not in captured.err
    counters = get_divergence_counters()
    assert counters["alarms_emitted"] == 0


def test_rate_threshold_alarm(monkeypatch, capsys):
    """Even with absolute count below abs threshold, if the rate of divergence
    crosses the rate_floor over min_samples, alarm fires. Models real-world
    'small bias on many samples' detection."""
    monkeypatch.setenv("STRICT_C_SPEC_DIVERGENCE_THRESHOLD", "1000")  # very high abs
    monkeypatch.setenv("STRICT_C_SPEC_DIVERGENCE_RATE_FLOOR", "0.10")
    monkeypatch.setenv("STRICT_C_SPEC_DIVERGENCE_MIN_SAMPLES", "10")
    claim = {"type": "domain_narrowing", "bound": "n <= 100", "rationale": "r"}
    diverge_finding = [{"fired": True, "input": "200"}]
    no_diverge_finding = [{"fired": True, "input": "50"}]
    # 2 divergences out of 10 = 20% rate, > 10% floor; min_samples 10 met.
    for _ in range(2):
        check_divergence(claim, diverge_finding)
    for _ in range(8):
        check_divergence(claim, no_diverge_finding)
    captured = capsys.readouterr()
    assert "DIVERGENCE ALARM" in captured.err


# ---- Counters API ----


def test_get_counters_returns_copy():
    """Mutating the returned dict must not affect module state."""
    snap = get_divergence_counters()
    snap["divergences"] = 999
    assert get_divergence_counters()["divergences"] == 0


def test_counters_initially_zero():
    """Fresh state after reset (autouse fixture)."""
    counters = get_divergence_counters()
    assert all(v == 0 for v in counters.values())
