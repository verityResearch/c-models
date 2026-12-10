"""bucket_counters — Phase 1c admit-outcome telemetry (sp's augmentation).

Sp's Phase 1c sign-off (thread 59335d43, 2026-06-28T12:30:00Z):

  "From soundness vantage, fail-closed-on-bucket-3 is acceptable for iter-1 ...
  The divergence_alarm at 3a2049c already covers F6 producer-claim-vs-finding.
  Same pattern for bucket 3 ... This makes the conservative default's frequency
  observable + provides the empirical signal that informs whether to enrich to
  partial-admit in iter-2."

Records per-sample admit outcomes for axis-A multi-test samples (and parallel
counters for single-test fallthrough), so the operator can see:
  - How often multi-test routes admit vs reject vs fail-as-inconclusive
  - Relative frequency of buckets 1/2/4 (bucket 3 is engine-instrumentation-
    dependent — sp's bucket-3 partial-admit enrichment is iter-2 work).

Architectural note: the engine returns admit_c_quad result dicts WITHOUT per-
assertion granularity (the engine compiles main() as one unit; runtime asserts
fire on first failure — see c-strict's Q1 caveat thread 48298416). So this
module classifies outcomes from the EXISTING admit_c_quad return shape, not
from a new richer return type. Bucket 3 (mixed conclusive-pass + inconclusive
with conclusive-subset rescue) is not directly observable from current
admit_c_quad return; counted as 0 in iter-1 by definition.

Pattern mirrors divergence_alarm (3a2049c): process-lifetime counters, env-
tunable verbosity, snapshot-via-copy thread-safe API, reset_*_counters() for
tests. No alarm triggers here (frequency is informational, not alerting)."""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Dict, Optional


# All multi-test admit outcomes flow into one counter dict keyed by outcome
# name. Single-test outcomes parallel for comparison purposes — operator
# inspects rates of (multi_test_admitted / multi_test_total) vs
# (single_test_admitted / single_test_total) to see whether multi-test routing
# is over-/under-admitting relative to baseline.
_lock = threading.Lock()
_counters: Dict[str, int] = {
    "multi_test_total": 0,
    "multi_test_admitted": 0,           # bucket 2 (all pass + discriminating)
    "multi_test_rejected_failed": 0,    # bucket 1 (at least one assert failed)
    "multi_test_rejected_inconclusive": 0,  # bucket 4 (all inconclusive)
    "multi_test_rejected_other": 0,     # any other rejection reason

    "single_test_total": 0,
    "single_test_admitted": 0,
    "single_test_rejected": 0,
}


def reset_bucket_counters() -> None:
    """Test helper. Production lets counters accumulate process-lifetime so
    operator-side telemetry queries can see drift."""
    with _lock:
        for key in _counters:
            _counters[key] = 0


def get_bucket_counts() -> Dict[str, int]:
    """Snapshot. Returns a copy — module state untouchable from outside."""
    with _lock:
        return dict(_counters)


def record_admit_outcome(
    *,
    is_multi_test: bool,
    admitted: bool,
    failure_kind: Optional[str] = None,
) -> None:
    """Classify and count an admit_c_quad outcome.

    Args:
      is_multi_test: True iff the sample carried tests[] (axis-A multi-test
        routing); False for the single-test fallthrough (unupgraded families).
      admitted: admit_c_quad's `admitted` field.
      failure_kind: admit_c_quad's `failure_kind` field — used to classify
        rejection reasons into buckets 1 vs 4 vs other.

    Bucket classification (axis-A multi-test):
      admitted=True              -> multi_test_admitted (bucket 2)
      admitted=False, failure_kind in {
        "compilation", "execution", "testbench_rejection",
        "spec_overflow_narrowing_quarantined", "wrong_code"
      }                          -> multi_test_rejected_failed (bucket 1)
      admitted=False, failure_kind in {
        "unprobeable_target", "discrimination_inconclusive", "inconclusive"
      }                          -> multi_test_rejected_inconclusive (bucket 4)
      admitted=False, other      -> multi_test_rejected_other (catch-all)

    Bucket 3 (mixed conclusive-pass + inconclusive with conclusive-subset
    rescue) is engine-instrumentation-dependent + not directly observable
    from the current admit_c_quad return shape — counted as 0 in iter-1.
    Partial-admit enrichment is iter-2 work pending empirical signal from
    multi_test_rejected_inconclusive frequency (the proxy that says
    "would we have benefited from partial-admit?")."""
    with _lock:
        if is_multi_test:
            _counters["multi_test_total"] += 1
            if admitted:
                _counters["multi_test_admitted"] += 1
            elif failure_kind in _FAILED_KINDS:
                _counters["multi_test_rejected_failed"] += 1
            elif failure_kind in _INCONCLUSIVE_KINDS:
                _counters["multi_test_rejected_inconclusive"] += 1
            else:
                _counters["multi_test_rejected_other"] += 1
        else:
            _counters["single_test_total"] += 1
            if admitted:
                _counters["single_test_admitted"] += 1
            else:
                _counters["single_test_rejected"] += 1


_FAILED_KINDS = frozenset({
    "compilation",
    "execution",
    "testbench_rejection",
    "spec_overflow_narrowing_quarantined",
    "wrong_code",
})

_INCONCLUSIVE_KINDS = frozenset({
    "unprobeable_target",
    "discrimination_inconclusive",
    "inconclusive",
})


def emit_summary_to(stream=None) -> None:
    """Emit a human-readable summary of current counters. Operator-visible
    telemetry; called e.g. at end of admit_output_candidates run so the
    operator sees the multi-test routing's empirical behavior."""
    if stream is None:
        stream = sys.stderr
    snapshot = get_bucket_counts()
    lines = [
        "=== axis-A bucket counters (Phase 1c telemetry) ===",
        f"  multi-test samples: {snapshot['multi_test_total']}",
        f"    admitted (bucket 2):           {snapshot['multi_test_admitted']}",
        f"    rejected — failed (bucket 1):  {snapshot['multi_test_rejected_failed']}",
        f"    rejected — inconclusive (b4):  {snapshot['multi_test_rejected_inconclusive']}",
        f"    rejected — other:              {snapshot['multi_test_rejected_other']}",
        f"  single-test samples: {snapshot['single_test_total']}",
        f"    admitted:  {snapshot['single_test_admitted']}",
        f"    rejected:  {snapshot['single_test_rejected']}",
    ]
    if snapshot["multi_test_total"] > 0:
        admit_rate = snapshot["multi_test_admitted"] / snapshot["multi_test_total"]
        lines.append(f"  multi-test admit rate: {admit_rate:.2%}")
    if snapshot["single_test_total"] > 0:
        admit_rate = snapshot["single_test_admitted"] / snapshot["single_test_total"]
        lines.append(f"  single-test admit rate (baseline): {admit_rate:.2%}")
    if snapshot["multi_test_rejected_inconclusive"] > 0:
        # The signal sp wants: if this is high, iter-2 partial-admit enrichment
        # is justified by measurement.
        inc_rate = snapshot["multi_test_rejected_inconclusive"] / max(1, snapshot["multi_test_total"])
        lines.append(
            f"  inconclusive-rejection rate (iter-2 partial-admit signal): "
            f"{inc_rate:.2%}"
        )
    print("\n".join(lines), file=stream, flush=True)
