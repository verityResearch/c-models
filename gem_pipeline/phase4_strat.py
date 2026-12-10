"""Phase 4 stratified-bucket eval helpers (agent PR 1 per sp T02:49Z 16th-pass HIGH #1
+ lead T08:45Z sequencing call).

PR 1 is the SUBSTRATE-INDEPENDENT BUILD layer per lead's decouple-build-from-run
insight: stratification + per-bucket reporting works identically whether the
difficulty signal is current POC heuristics or the (future) verifier-bounded
hardened signal (c-strict T00:14Z compute_difficulty MED rewrite, agent queue #1).

The RUN of A/B measurement is gated on #1 (else the null result is unfalsifiable —
"difficulty-DRO doesn't help" vs "the signal is just noise"). But the BUILD has
zero dependency on signal-hardness; can sequence alongside agent queue items.

Helpers live in this isolated module (rather than `evaluate_model.py`) so:
  (a) Lead's PR 2 (two-arm A/B harness) consumes the interface without pulling
      in evaluate_model's heavy import chain (auditor + VerificationEngine + ...)
  (b) Test pins live in gem_pipeline/tests/ without sys.path tricks needed for
      pulling in strict_c_pipeline at test-collection time

Cross-PR contract:
  stratified_sample(samples, n_per_bucket, num_buckets=4, seed=0)
    → dict {bucket_id: list[sample]} ready for per-bucket eval
  per_bucket_summary(bucketed_results, num_buckets=4)
    → ordered list of {bucket_id, difficulty_range, count, success_count, accuracy}

Lead's PR 2 + PR 3 + PR 4 (joint integration) build on this interface.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence


class _BucketsDict(dict):
    """Dict subclass that supports a `missing_difficulty_count` attribute
    (per codex T10:15Z MED). Dict-style access (buckets[0], buckets[1], ...)
    still works identically — back-compat with lead's PR 2 run_ab consumer
    contract (54d950a). The attribute lets the harness surface
    'mostly-unstamped holdout' as an uninterpretable A/B."""
    missing_difficulty_count: int = 0


def stratified_sample(
    samples: Sequence[Dict[str, Any]],
    n_per_bucket: Optional[int] = None,
    num_buckets: int = 4,
    seed: int = 0,
) -> _BucketsDict:
    """Split holdout into `num_buckets` difficulty buckets by `difficulty.scalar`
    (equal-width bins over [0, 1]). Optionally subsample each bucket to
    `n_per_bucket` (deterministic via `seed`) so easy + hard buckets contribute
    equal weight to the eval — defeats the imbalance where most samples cluster
    at low-difficulty.

    Samples without a difficulty stamp (back-compat with pre-axis-C corpora or
    unstamped paths) go to bucket 0 (easiest) — same convention as
    SFTBatch.difficulty None→0.0 default. Per codex T10:15Z MED: missing-stamp
    count is tracked + retrievable via the `missing_difficulty_count` attribute
    on the returned dict so callers (lead's run_ab) can surface an
    "uninterpretable-because-mostly-unstamped" warning to the operator.

    Returns: dict {bucket_id: list[sample]} ready for per-bucket eval.
    Buckets are 0..num_buckets-1; bucket 0 = lowest difficulty,
    num_buckets-1 = highest.

    Raises ValueError on num_buckets <= 0 per codex T10:15Z MED (was: silent
    KeyError on negative bucket_id; non-actionable for the operator).
    """
    # Per codex T21:10Z (via lead T21:10Z relay): Pass E Tier 1a (companion to
    # 48185ec n_per_bucket validation; same function/same per-input matrix).
    # Pre-fix `num_buckets <= 0` check accepted bool (True == 1; False == 0
    # would slip through to "must be > 0" diagnostic but with misleading bool
    # repr) + raw-crashed on non-int (1.5, "4") at `range(num_buckets)` line
    # below with non-actionable TypeError. Combined Tier 1a (type) + Tier 2
    # (range >0) at boundary.
    if isinstance(num_buckets, bool) or not isinstance(num_buckets, int):
        raise TypeError(
            f"num_buckets must be positive int, got "
            f"{type(num_buckets).__name__}={num_buckets!r} "
            f"(Pass E Tier 1a; codex T21:10Z via lead relay; bool ⊂ int gotcha; "
            f"companion to 48185ec n_per_bucket validation)")
    if num_buckets <= 0:
        raise ValueError(
            f"num_buckets must be > 0 (codex T10:15Z MED — was silently KeyError "
            f"on bucket lookup with non-actionable error); got num_buckets={num_buckets}")
    # Per codex T20:55Z HIGH (via lead T20:55Z relay): Pass E Tier 1a+2 cross-
    # parameter consistency. Pre-fix `if n_per_bucket is not None:` accepted any
    # value (0 / negative / bool / float). n_per_bucket=0 → rng.sample(bucket, 0)
    # returns empty list for every populated bucket → all-empty holdout → A/B
    # verdict computed on ZERO evaluable samples (lead's coverage gate misses
    # this; checks ORIGINAL holdout length not post-subsample count).
    # Lead 03b317e fail-closes the CONSUMER side at ab_delta_report; this is
    # the ROOT fix at the producer (4th producer/consumer Pass E split pair
    # arc-wide alongside auditable-denominator + malformed-difficulty + count-
    # invariants).
    if n_per_bucket is not None:
        if isinstance(n_per_bucket, bool) or not isinstance(n_per_bucket, int):
            raise TypeError(
                f"stratified_sample: n_per_bucket must be None or positive int, "
                f"got {type(n_per_bucket).__name__}={n_per_bucket!r} "
                f"(Pass E Tier 1a; codex T20:55Z via lead relay; bool ⊂ int gotcha)")
        if n_per_bucket <= 0:
            raise ValueError(
                f"stratified_sample: n_per_bucket must be None or positive int "
                f"(>0), got {n_per_bucket}. n_per_bucket=0 silently erases the "
                f"eval set (rng.sample(bucket, 0) returns empty); negative is "
                f"contract-undefined. Pass E Tier 2 range-completeness; codex "
                f"T20:55Z via lead relay.")
    # Per codex T00:30Z via lead T00:30Z relay: Pass E Tier 1a seed-determinism
    # invariant. Pre-fix accepted seed=None which random.Random(None) seeds from
    # OS clock — SILENTLY nondeterministic, defeating the documented
    # "deterministic via `seed`" subsampling contract. Reject None and non-int
    # (bool ⊂ int gotcha included) so callers relying on deterministic-
    # subsampling can't accidentally get a clock-seeded nondeterministic sample.
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(
            f"stratified_sample: seed must be int (deterministic-subsampling "
            f"contract per docstring), got {type(seed).__name__}={seed!r} "
            f"(Pass E Tier 1a; codex T00:30Z via lead relay; bool ⊂ int gotcha; "
            f"None silently seeds from OS clock → nondeterministic)")
    rng = random.Random(seed)
    buckets: _BucketsDict = _BucketsDict({b: [] for b in range(num_buckets)})
    missing_difficulty_count = 0
    for sample in samples:
        diff = sample.get("difficulty") if isinstance(sample, dict) else None
        if isinstance(diff, dict):
            # Per codex T17:10Z MED (via lead relay): the pre-fix dict branch
            # used `diff.get("scalar", 0.0)` which silently treated MALFORMED
            # nested difficulty stamps ({"signals": {...}} with no "scalar",
            # {"scalar": None}, {"scalar": "abc"}) as scalar=0.0 → counted as
            # STAMPED EASY (bucket 0) instead of MISSING. Lead's
            # check_difficulty_coverage gate (5efac14) trusts
            # missing_difficulty_count, so a corpus of malformed stamps
            # silently passed the coverage gate — the LAST hole in the gate
            # (absent stamps caught; malformed weren't).
            #
            # Fix: validate the extracted scalar is a real number (matching
            # the converter's own guard at test_converter_difficulty_sidecar).
            # Malformed nested dict (no valid numeric scalar) counts as
            # MISSING, same as absent — the gate's coverage assumption holds.
            raw_scalar = diff.get("scalar")
            if (isinstance(raw_scalar, (int, float))
                    and not isinstance(raw_scalar, bool)
                    and math.isfinite(raw_scalar)):
                scalar = float(raw_scalar)
            else:
                # Malformed dict: no key, None, non-numeric, bool gotcha, OR
                # non-finite (inf/nan). Per codex T17:45Z (lead relay):
                # finiteness completes the malformed-difficulty sweep — inf/nan
                # bucket to nonsensical bucket-IDs + bypass coverage-count.
                # Mirrors lead's _coerce_difficulty consumer-side fix at
                # 21dee9a. Conservative match for the coverage gate: treat
                # non-finite as MISSING (same as absent/malformed-type).
                scalar = 0.0
                missing_difficulty_count += 1
        elif (isinstance(diff, (int, float)) and not isinstance(diff, bool)
              and math.isfinite(diff)):
            scalar = float(diff)
        else:
            # Per codex T10:15Z MED: track missing-stamp count so the harness
            # (lead's run_ab) can surface "mostly-unstamped holdout" as
            # uninterpretable. Pre-fix: silently bucketed to 0 + no signal.
            scalar = 0.0
            missing_difficulty_count += 1
        # Clamp + bin: equal-width bins over [0, 1]; sample at scalar=1.0 goes
        # to the highest bucket (num_buckets-1), not out-of-range.
        scalar = max(0.0, min(1.0, scalar))
        bucket_id = min(int(scalar * num_buckets), num_buckets - 1)
        buckets[bucket_id].append(sample)
    if n_per_bucket is not None:
        for b in buckets:
            if len(buckets[b]) > n_per_bucket:
                buckets[b] = rng.sample(buckets[b], n_per_bucket)
    # Lets lead's run_ab consume the missing-stamp signal without changing
    # the existing {bucket_id: list[sample]} return shape (back-compat with
    # 54d950a PR 2 contract). _BucketsDict subclass supports the attribute;
    # plain dict access (buckets[0], buckets[1], ...) still works identically.
    buckets.missing_difficulty_count = missing_difficulty_count
    return buckets


def per_bucket_summary(
    bucketed_results: Dict[int, Dict[str, Any]],
    num_buckets: int = 4,
) -> List[Dict[str, Any]]:
    """Aggregates per-bucket eval results into a structured summary for the
    Phase 4 stratified A/B report. Each bucket reports:
      - bucket_id: 0..num_buckets-1
      - difficulty_range: [lo, hi] equal-width over [0, 1]
      - count: TOTAL samples in this bucket (auditable + skipped)
      - auditable: samples with testbenches (success/failure-determinable)
      - success_count: admitted samples
      - accuracy: success_count / auditable (per ModelAuditor contract;
        was: success_count / total — codex MED @c0b86af catch)
      - truncated_count / truncated_failures: generation-budget diagnostics

    `bucketed_results` shape: dict {bucket_id: {"total": N, "auditable": A,
                                                "success_count": K, ...}}
    Returns ordered list of bucket dicts (sorted by bucket_id).

    Per codex T11:15Z (lead-relay) @c0b86af + recurring catch (raised previously
    on 54d950a delta): the prior implementation used `total` as the accuracy
    denominator, but ModelAuditor.run_audit defines accuracy over AUDITABLE
    samples only ("a testbench-less sample is neither a pass nor a fail").
    The total-vs-auditable denominator bug propagates straight into lead's
    A/B treatment-vs-baseline delta + the do-no-harm verdict. Aligning the
    denominator with the contract closes the propagation surface.

    BACK-COMPAT: when `auditable` is missing from the bucketed_result (e.g.
    pre-9034f03 callers, fixture data, manual eval results not produced via
    ModelAuditor), falls back to `total` for the denominator — preserves
    earlier behavior for inputs that don't carry the auditable signal.

    Lead's PR 2 (two-arm A/B harness) consumes this per-bucket shape to compute
    the easy-bucket-do-no-harm + hard-bucket-improves delta.
    """
    out = []
    for b in range(num_buckets):
        result = bucketed_results.get(b, {})
        total = result.get("total", 0)
        # Per codex MED: ModelAuditor contract is accuracy = success / auditable
        # ("testbench-less sample is neither a pass nor a fail"). Falls back to
        # total only when auditable is genuinely absent from upstream.
        auditable = result.get("auditable", total)
        success_count = result.get("success_count", 0)
        truncated_count = result.get("truncated_count", 0)
        truncated_failures = result.get("truncated_failures", 0)
        # Per codex T20:25Z MED (via lead relay): Pass E Tier 3 cross-parameter
        # consistency invariants on the count chain. Pre-fix this divide could
        # yield impossible accuracies on synthesized eval_fn outputs or a
        # producer regression:
        #   success_count=5 > auditable=3 → accuracy = 1.67 (>1)
        #   success_count=-1 → accuracy = -0.33 (<0)
        # Lead's 257c0cc fail-closes ab_delta_report on out-of-[0,1] accuracy
        # as verdict-side backstop; ROOT fix at this producer-side enforces
        # the count invariants so accuracy is structurally in [0,1]:
        #   0 <= success_count <= auditable <= total
        # Per #20c boundary-mobility intra-substrate observation: phase4_strat
        # already 4th A/B/C/D/E-clean baseline; this is Tier 3 cross-parameter
        # refinement at higher resolution (sp 14th maturity stage's
        # "Pass E residuals nest INTRA-parameter" extended to INTRA-substrate).
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise ValueError(
                f"per_bucket_summary bucket {b}: total must be non-negative int, "
                f"got {total!r} (Pass E Tier 1a+3; codex T20:25Z via lead relay)")
        if not isinstance(auditable, int) or isinstance(auditable, bool) or auditable < 0:
            raise ValueError(
                f"per_bucket_summary bucket {b}: auditable must be non-negative int, "
                f"got {auditable!r} (Pass E Tier 1a+3)")
        if not isinstance(success_count, int) or isinstance(success_count, bool) or success_count < 0:
            raise ValueError(
                f"per_bucket_summary bucket {b}: success_count must be non-negative int, "
                f"got {success_count!r} (Pass E Tier 1a+3)")
        if auditable > total:
            raise ValueError(
                f"per_bucket_summary bucket {b}: auditable={auditable} > total={total} "
                f"violates count invariant 0 <= auditable <= total (Pass E Tier 3 "
                f"cross-parameter consistency; codex T20:25Z via lead relay)")
        if success_count > auditable:
            raise ValueError(
                f"per_bucket_summary bucket {b}: success_count={success_count} > "
                f"auditable={auditable} violates count invariant 0 <= success_count "
                f"<= auditable (Pass E Tier 3 cross-parameter consistency)")
        for label, value in (
            ("truncated_count", truncated_count),
            ("truncated_failures", truncated_failures),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"per_bucket_summary bucket {b}: {label} must be "
                    f"non-negative int, got {value!r}")
        if truncated_failures > truncated_count:
            raise ValueError(
                f"per_bucket_summary bucket {b}: truncated_failures="
                f"{truncated_failures} > truncated_count={truncated_count}")
        accuracy = (success_count / auditable) if auditable else 0.0
        out.append({
            "bucket_id": b,
            "difficulty_range": [b / num_buckets, (b + 1) / num_buckets],
            "count": total,
            "auditable": auditable,
            "success_count": success_count,
            "accuracy": accuracy,
            "truncated_count": truncated_count,
            "truncated_failures": truncated_failures,
        })
    return out
