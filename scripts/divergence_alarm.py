"""Producer-claim-vs-F6-finding divergence ALARM — axis D third sub-slice.

Sp's calibration insight (gen-PR Phase 1b 2026-06-28; spec.md §3.3):

  "When producer-claim and F6-finding diverge (generator narrowed-OUT-of a
  boundary that F6 fires on), emit a counter / log. Operators want to see
  'of N proactive-packed samples, K had F6 fire on boundaries the generator
  narrowed-out-of.' That's the calibration signal for whether producer-side
  narrowing is honest or convenient-dodge."

C-strict's strengthening of sp's counter (Phase 1b §2b binding):

  "ALARM (not just counter) when producer claims SYSTEMATICALLY diverge from
  F6 findings — the signature of a producer emitting false narrowings
  (calibration drift OR adversarial producer). Tie the alarm cadence to the
  H1 spot-audit."

Mirrors the H1 STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED pattern: process-lifetime
counters + a threshold that triggers a loud operator-visible alarm when systematic
divergence accumulates.

Architectural note (I-3 binding, spec.md §3.2): F6 itself NEVER reads
producer_claim. The divergence check happens DOWNSTREAM of F6, when SOMETHING
ELSE (the spec_evidence_judge wrapper, admit_c_quad post-gate, or a vet-time
audit) has both the producer_claim (from spec_evidence) AND the F6 finding
in hand. THIS module is the pure-Python divergence detector + counter; the
consumer-side wiring (where to call it from) is the integration step that
lands separately (likely lead's lane).

Module-level state is process-lifetime — alarm cadence matches the H1 admit-
rate cadence (operator-side review). Reset via reset_divergence_counters()
for tests; production should let counters accumulate."""

from __future__ import annotations

import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple


# Threshold defaults — operator-tunable via env, matches the H1 spot-audit
# convention (an env knob lets the operator widen/tighten without code change).
_DEFAULT_ALARM_THRESHOLD: int = 10
_DEFAULT_ALARM_RATE_FLOOR: float = 0.05   # 5% — divergence below this rate is noise
_DEFAULT_ALARM_MIN_SAMPLES: int = 50      # require at least N comparisons before alarming on rate


def _env_int(name: str, default: int) -> int:
    """Parse an int from env; fall back to default on missing/invalid (defensive
    parsing — a bad env value should not crash the divergence path)."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


_lock = threading.Lock()
_counters: Dict[str, int] = {
    "comparisons": 0,         # total (producer_claim, f6_finding) comparisons
    "divergences": 0,         # F6 fired on a boundary producer's claim would have excluded
    "unparseable_bounds": 0,  # producer_claim bound couldn't be parsed (alarm-eligible)
    "alarms_emitted": 0,      # alarms emitted (so the operator can see drift in alarm rate)
}


def reset_divergence_counters() -> None:
    """Test helper: reset all counters to zero. Production code should not call
    this; counters are intended to accumulate over the process lifetime so the
    operator can see drift over many samples."""
    with _lock:
        for key in _counters:
            _counters[key] = 0


def get_divergence_counters() -> Dict[str, int]:
    """Snapshot the current counters. Caller gets a copy; module state is
    untouchable from outside (thread-safety + no accidental mutation)."""
    with _lock:
        return dict(_counters)


# ----------------------------------------------------------------------------
# Bound parsing
# ----------------------------------------------------------------------------

# Supports simple integer bound expressions a family is likely to emit:
#   "n <= 46340"   "n < 46340"   "n >= 0"   "n > -1"   "0 <= n <= 46340"
# Spaces are flexible. The variable name is captured but not currently used
# (the divergence check only needs the numeric bound; future could check
# variable-name match against F6's reported parameter).
_BOUND_SIMPLE = re.compile(
    r"^\s*([A-Za-z_]\w*)\s*(<=|<|>=|>)\s*(-?\d+)\s*$"
)
_BOUND_RANGE = re.compile(
    r"^\s*(-?\d+)\s*(<=|<)\s*([A-Za-z_]\w*)\s*(<=|<)\s*(-?\d+)\s*$"
)


def _parse_bound(bound: str) -> Optional[Tuple[Optional[int], Optional[int]]]:
    """Parse a producer_claim bound into (lo, hi) inclusive-exclusive normalized.

    Returns:
      (lo, hi) where None means unbounded on that side. Both bounds are
      converted to INCLUSIVE form so the in-range check is uniform:
        "n <= K"  -> (None, K)
        "n < K"   -> (None, K - 1)
        "n >= K"  -> (K, None)
        "n > K"   -> (K + 1, None)
        "L <= n <= K"  -> (L, K)
        "L < n < K"    -> (L + 1, K - 1)

    Returns None if the bound can't be parsed (callers count this as
    'unparseable_bound' and alarm-eligible at threshold)."""
    m = _BOUND_RANGE.match(bound)
    if m:
        lo_raw, lo_op, _var, hi_op, hi_raw = m.groups()
        lo = int(lo_raw) + (1 if lo_op == "<" else 0)
        hi = int(hi_raw) - (1 if hi_op == "<" else 0)
        return (lo, hi)

    m = _BOUND_SIMPLE.match(bound)
    if m:
        _var, op, k_raw = m.groups()
        k = int(k_raw)
        if op == "<=":
            return (None, k)
        if op == "<":
            return (None, k - 1)
        if op == ">=":
            return (k, None)
        if op == ">":
            return (k + 1, None)
    return None


def _parse_f6_input(finding_input: str) -> Optional[int]:
    """F6's `input` field is a string per its Finding shape. Pull the first
    integer out of it; works for inputs like '46342', 'INT_MAX', 'n=46342',
    or 'arr[0]=INT_MAX' (the latter two return the integer portion if any)."""
    m = re.search(r"-?\d+", finding_input or "")
    if m:
        return int(m.group())
    return None


# ----------------------------------------------------------------------------
# Divergence check + alarm
# ----------------------------------------------------------------------------


def check_divergence(
    producer_claim: Optional[dict],
    f6_findings: List[dict],
) -> bool:
    """Returns True iff at least one F6 finding falls OUTSIDE the producer's
    claimed bound (producer narrowed-OUT-of a boundary F6 fires on).

    If producer_claim is None or missing the bound, returns False (no claim to
    diverge from). If the bound can't be parsed, counts as unparseable_bound
    and returns False (alarm-eligible on accumulated count, not per-call).

    Side-effect: increments comparison counter every call, divergence counter
    on True, unparseable_bound counter when parsing fails, alarms_emitted +
    stderr message when alarm thresholds cross."""
    if not f6_findings:
        return False  # nothing to compare; not a comparison

    with _lock:
        _counters["comparisons"] += 1

    if not producer_claim or not producer_claim.get("bound"):
        return False  # no claim attached; cannot diverge

    parsed = _parse_bound(producer_claim["bound"])
    if parsed is None:
        with _lock:
            _counters["unparseable_bounds"] += 1
        _maybe_emit_alarm()
        return False

    lo, hi = parsed
    diverged = False
    for finding in f6_findings:
        if not finding.get("fired"):
            continue
        val = _parse_f6_input(finding.get("input", ""))
        if val is None:
            continue  # F6 input has no parseable int — skip silently
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            diverged = True
            break

    if diverged:
        with _lock:
            _counters["divergences"] += 1
    # Always check after a real comparison (whether diverged or not), so rate-
    # based alarms can fire as non-diverging comparisons accumulate the
    # denominator. Only the divergence path increments numerator + parseable-
    # bound check counts toward comparisons (gated above).
    _maybe_emit_alarm()
    return diverged


def _maybe_emit_alarm() -> None:
    """C-strict's strengthening: an ALARM (loud operator-visible message) when
    systematic divergence accumulates. Two trigger conditions, either fires:

      (a) absolute count: divergences >= STRICT_C_SPEC_DIVERGENCE_THRESHOLD
          (default 10) — small count, fast alarm in dev
      (b) rate: divergences/comparisons >= STRICT_C_SPEC_DIVERGENCE_RATE_FLOOR
          (default 0.05) once comparisons >= STRICT_C_SPEC_DIVERGENCE_MIN_SAMPLES
          (default 50) — large sample, statistical signal in prod

    Alarms emit to stderr (operator-visible like c-strict's other alarms);
    once an alarm has fired we keep emitting at every Nth subsequent divergence
    so the alarm doesn't go silent if the divergence rate keeps rising."""
    threshold = _env_int("STRICT_C_SPEC_DIVERGENCE_THRESHOLD", _DEFAULT_ALARM_THRESHOLD)
    rate_floor = _env_float("STRICT_C_SPEC_DIVERGENCE_RATE_FLOOR", _DEFAULT_ALARM_RATE_FLOOR)
    min_samples = _env_int("STRICT_C_SPEC_DIVERGENCE_MIN_SAMPLES", _DEFAULT_ALARM_MIN_SAMPLES)

    with _lock:
        divergences = _counters["divergences"]
        unparseable = _counters["unparseable_bounds"]
        comparisons = _counters["comparisons"]
        emitted_so_far = _counters["alarms_emitted"]

        # Total alarm-eligible events = divergences + unparseable (the latter
        # is also evidence of mis-calibrated producer behavior).
        total_signal = divergences + unparseable

        # Absolute trigger.
        abs_trigger = total_signal >= threshold and (
            emitted_so_far == 0 or total_signal % threshold == 0
        )

        # Rate trigger.
        rate_trigger = False
        if comparisons >= min_samples:
            rate = total_signal / comparisons
            if rate >= rate_floor and (
                emitted_so_far == 0 or total_signal % max(1, min_samples // 10) == 0
            ):
                rate_trigger = True

        if not (abs_trigger or rate_trigger):
            return

        _counters["alarms_emitted"] += 1
        msg_parts = [
            "PRODUCER-CLAIM-vs-F6 DIVERGENCE ALARM",
            f"  comparisons: {comparisons}",
            f"  divergences: {divergences} (F6 fired outside producer's narrowing)",
            f"  unparseable_bounds: {unparseable} (producer's bound could not be parsed)",
        ]
        if comparisons > 0:
            msg_parts.append(f"  divergence_rate: {total_signal / comparisons:.2%}")
        msg_parts.append(
            "  Calibration drift OR adversarial producer suspected. "
            "Review recent samples with producer_claim attached."
        )
        print("\n".join(msg_parts), file=sys.stderr, flush=True)
