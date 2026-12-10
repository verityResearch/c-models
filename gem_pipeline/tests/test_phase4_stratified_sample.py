"""Per sp T02:49Z 16th-pass HIGH #1 (Phase 4 infrastructure PR 1):
test pins for stratified_sample + per_bucket_summary helpers in evaluate_model.py.

PR 1 is agent's lane per sp's enumeration + lead's T08:45Z sequencing call
agreement. Substrate-independent BUILD can sequence alongside agent queue
items; RUN is gated on compute_difficulty MED rewrite (else A/B measures noise).

These helpers form the interface lead's PR 2 (two-arm A/B harness) consumes —
per_bucket_summary's structured shape is the cross-PR contract.
"""
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_GEM = os.path.dirname(_HERE)
sys.path.insert(0, _GEM)

from phase4_strat import stratified_sample, per_bucket_summary


def _sample(difficulty_scalar):
    """Build a minimal verified-sample shape with optional difficulty stamp."""
    if difficulty_scalar is None:
        return {"quadruplet": {"code": "x", "testbench": "y"}, "verified": True}
    return {
        "quadruplet": {"code": "x", "testbench": "y"},
        "verified": True,
        "difficulty": {"scalar": difficulty_scalar, "signals": {}, "confidence": 1.0},
    }


class TestStratifiedSample(unittest.TestCase):
    def test_bins_by_equal_width(self):
        """Equal-width bins over [0, 1]: 4 buckets with thresholds 0.25/0.5/0.75."""
        samples = [_sample(s) for s in [0.0, 0.1, 0.24, 0.25, 0.49, 0.5, 0.74, 0.99, 1.0]]
        buckets = stratified_sample(samples, num_buckets=4)
        # 0.0, 0.1, 0.24 → bucket 0 (3 samples)
        # 0.25, 0.49 → bucket 1 (2 samples)
        # 0.5, 0.74 → bucket 2 (2 samples)
        # 0.99, 1.0 → bucket 3 (2 samples; 1.0 → highest bucket, not out-of-range)
        self.assertEqual(len(buckets[0]), 3)
        self.assertEqual(len(buckets[1]), 2)
        self.assertEqual(len(buckets[2]), 2)
        self.assertEqual(len(buckets[3]), 2)

    def test_unstamped_goes_to_bucket_0(self):
        """Samples without difficulty stamp → bucket 0 (easiest), matching the
        SFTBatch.difficulty None→0.0 default. Back-compat with pre-axis-C
        corpora + unstamped paths."""
        samples = [_sample(None), _sample(None), _sample(0.7)]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(len(buckets[0]), 2)
        self.assertEqual(len(buckets[2]), 1)  # 0.7 → bucket 2 of 4

    def test_flat_difficulty_field_accepted(self):
        """Accepts both nested {difficulty: {scalar: ...}} AND flat
        {difficulty: <float>} shapes for back-compat. (Lead's converter sidecar
        emits flat float; admission stamping uses nested.)"""
        samples = [
            {"quadruplet": {"code": "x"}, "difficulty": 0.8},   # flat float
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.1}},  # nested dict
        ]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(len(buckets[3]), 1)  # 0.8 → highest bucket
        self.assertEqual(len(buckets[0]), 1)  # 0.1 → easiest

    def test_n_per_bucket_subsamples_deterministically(self):
        """When n_per_bucket is set, each bucket is subsampled to that size
        (or stays at original count if smaller). Deterministic via seed."""
        # 20 samples in bucket 0 (all easy), 1 in bucket 3
        samples = [_sample(0.1) for _ in range(20)] + [_sample(0.9)]
        buckets = stratified_sample(samples, n_per_bucket=5, num_buckets=4, seed=42)
        self.assertEqual(len(buckets[0]), 5)  # subsampled to 5
        self.assertEqual(len(buckets[3]), 1)  # smaller than cap; unchanged
        # Determinism: same seed → same subsample
        buckets_again = stratified_sample(samples, n_per_bucket=5, num_buckets=4, seed=42)
        self.assertEqual(
            [id(s) for s in buckets[0]],
            [id(s) for s in buckets_again[0]],
            "subsampling under same seed must be deterministic for reproducibility"
        )

    def test_empty_input_produces_all_empty_buckets(self):
        """Edge case: empty input → all buckets empty."""
        buckets = stratified_sample([], num_buckets=4)
        self.assertEqual(len(buckets), 4)
        for b in range(4):
            self.assertEqual(len(buckets[b]), 0)

    def test_out_of_range_scalar_clamped(self):
        """Defensive: difficulty scalar outside [0, 1] is clamped to [0, 1] before
        binning. Catches future stamping bugs that emit out-of-range values."""
        samples = [_sample(-0.5), _sample(1.5), _sample(0.5)]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(len(buckets[0]), 1)  # -0.5 clamped to 0.0 → bucket 0
        self.assertEqual(len(buckets[3]), 1)  # 1.5 clamped to 1.0 → bucket 3
        self.assertEqual(len(buckets[2]), 1)  # 0.5 → bucket 2

    def test_default_num_buckets_matches_make_difficulty_groups(self):
        """num_buckets=4 default matches SFTGOLoss.make_difficulty_groups
        default so per-bucket eval aligns with the training-side bucketing.
        (If make_difficulty_groups default changes, this should too.)"""
        samples = [_sample(0.5)]
        buckets = stratified_sample(samples)  # default num_buckets
        self.assertEqual(len(buckets), 4, "default must match make_difficulty_groups")

    def test_num_buckets_zero_raises_value_error(self):
        """Per codex T10:15Z MED: num_buckets<=0 must raise ValueError with
        actionable message (was: silent KeyError on negative bucket_id
        non-actionable for the operator)."""
        with self.assertRaises(ValueError) as cm:
            stratified_sample([_sample(0.5)], num_buckets=0)
        self.assertIn("num_buckets must be > 0", str(cm.exception))

    def test_n_per_bucket_zero_raises_pass_e_tier_2(self):
        """Per codex T20:55Z HIGH (via lead relay): Pass E Tier 2 range-
        completeness. Pre-fix `n_per_bucket=0` was treated as a valid subsample
        cap → rng.sample(bucket, 0) returns empty list for every populated
        bucket → all-empty holdout → ZERO-SAMPLE A/B with verdict computed on
        no evaluable samples. Lead 03b317e fail-closes consumer-side; ROOT fix
        rejects n_per_bucket<=0 at producer."""
        samples = [{"quadruplet": {"x": 1}, "difficulty": {"scalar": 0.5}}]
        with self.assertRaises(ValueError) as cm:
            stratified_sample(samples, n_per_bucket=0, num_buckets=4)
        self.assertIn("n_per_bucket", str(cm.exception))
        self.assertIn("positive int", str(cm.exception))
        self.assertIn("Pass E", str(cm.exception))

    def test_n_per_bucket_negative_raises_pass_e_tier_2(self):
        """Per codex T20:55Z: negative n_per_bucket violates positive-int
        contract."""
        samples = [{"quadruplet": {"x": 1}}]
        with self.assertRaises(ValueError) as cm:
            stratified_sample(samples, n_per_bucket=-5, num_buckets=4)
        self.assertIn("n_per_bucket", str(cm.exception))
        self.assertIn("Pass E", str(cm.exception))

    def test_n_per_bucket_non_int_raises_pass_e_tier_1a(self):
        """Per codex T20:55Z: non-int n_per_bucket (bool / float / str) rejected
        at Tier 1a type-completeness boundary. Bool ⊂ int gotcha: True would
        silently activate subsample-to-1 path; False would subsample-to-0."""
        samples = [{"quadruplet": {"x": 1}}]
        for bad in [True, False, 1.5, "10", 0.5]:
            with self.assertRaises((TypeError, ValueError)) as cm:
                stratified_sample(samples, n_per_bucket=bad, num_buckets=4)
            self.assertTrue("n_per_bucket" in str(cm.exception) or "Pass E" in str(cm.exception),
                            f"error must reference n_per_bucket for {bad!r}; got {cm.exception}")

    def test_n_per_bucket_none_is_back_compat(self):
        """Back-compat: n_per_bucket=None (default) means no subsampling.
        Pre-fix behavior preserved for None case (Pass E rejection applies only
        when non-None)."""
        samples = [{"quadruplet": {"x": 1}, "difficulty": {"scalar": 0.5}},
                   {"quadruplet": {"x": 2}, "difficulty": {"scalar": 0.5}}]
        buckets = stratified_sample(samples, n_per_bucket=None, num_buckets=4)
        self.assertEqual(len(buckets[2]), 2)  # both in bucket 2; no subsample

    def test_n_per_bucket_positive_int_subsamples(self):
        """Back-compat: positive int n_per_bucket subsamples deterministically."""
        samples = [{"quadruplet": {"x": i}, "difficulty": {"scalar": 0.5}}
                   for i in range(10)]
        buckets = stratified_sample(samples, n_per_bucket=3, num_buckets=4, seed=42)
        self.assertEqual(len(buckets[2]), 3)  # subsampled to 3 from 10

    def test_num_buckets_bool_raises_pass_e_tier_1a(self):
        """Per codex T21:10Z (via lead relay): Pass E Tier 1a companion to
        48185ec n_per_bucket validation (same function/same per-input matrix).
        Bool ⊂ int gotcha: True/False would silently activate num_buckets=1/0
        paths with misleading error diagnostic."""
        samples = [{"quadruplet": {"x": 1}}]
        for bad in [True, False]:
            with self.assertRaises(TypeError) as cm:
                stratified_sample(samples, num_buckets=bad)
            self.assertIn("num_buckets", str(cm.exception))
            self.assertIn("Pass E", str(cm.exception))
            self.assertIn("bool", str(cm.exception).lower())

    def test_num_buckets_non_int_raises_pass_e_tier_1a(self):
        """Per codex T21:10Z: non-int num_buckets (float / str) raw-crashed at
        range(num_buckets) line below with non-actionable TypeError. Post-fix:
        explicit Pass E Tier 1a diagnostic at boundary."""
        samples = [{"quadruplet": {"x": 1}}]
        for bad in [1.5, "4", 0.5, None]:
            with self.assertRaises(TypeError) as cm:
                stratified_sample(samples, num_buckets=bad)
            self.assertIn("num_buckets", str(cm.exception))
            self.assertIn("Pass E", str(cm.exception))

    def test_num_buckets_negative_raises_value_error(self):
        """Defensive: num_buckets=-1 also raises (same shape as =0)."""
        with self.assertRaises(ValueError):
            stratified_sample([_sample(0.5)], num_buckets=-1)

    def test_missing_difficulty_count_tracked(self):
        """Per codex T10:15Z MED: track missing-stamp count via
        buckets.missing_difficulty_count attribute so lead's run_ab can
        surface 'mostly-unstamped holdout = uninterpretable A/B' to operator.
        Pre-fix: silently bucketed to 0 + no signal."""
        # 3 unstamped + 2 stamped (varying difficulty) = 5 total
        samples = [_sample(None), _sample(None), _sample(None),
                   _sample(0.7), _sample(0.3)]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(buckets.missing_difficulty_count, 3,
            "missing_difficulty_count must track unstamped samples for "
            "harness-side 'mostly-unstamped holdout' surfacing")
        # Dict-style access still works (PR 2 contract back-compat)
        self.assertEqual(len(buckets[0]), 3)  # 3 unstamped → bucket 0
        self.assertEqual(len(buckets[1]), 1)  # 0.3 → bucket 1
        self.assertEqual(len(buckets[2]), 1)  # 0.7 → bucket 2

    def test_missing_difficulty_count_zero_when_all_stamped(self):
        """All-stamped holdout → missing_difficulty_count=0; no false-positive
        warning."""
        samples = [_sample(0.1), _sample(0.5), _sample(0.9)]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(buckets.missing_difficulty_count, 0)

    def test_missing_difficulty_count_does_not_count_flat_zero_stamps(self):
        """Edge case: a sample with explicit `difficulty: 0.0` (flat) is a
        STAMPED sample at the easiest difficulty — must NOT count toward
        missing_difficulty_count (otherwise a legitimately-easy training
        sample inflates the missing-signal)."""
        samples = [
            {"quadruplet": {"code": "x"}, "difficulty": 0.0},   # flat stamp at 0
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.0}},  # nested stamp at 0
            _sample(None),  # actually unstamped
        ]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(buckets.missing_difficulty_count, 1,
            "Only the truly-unstamped sample counts; explicit-0 stamps don't")

    def test_malformed_nested_dict_no_scalar_counts_as_missing(self):
        """Per codex T17:10Z MED (via lead relay): pre-fix
        `scalar = diff.get('scalar', 0.0)` silently treated MALFORMED nested
        difficulty dicts (no 'scalar' key) as scalar=0.0 → counted as STAMPED
        EASY (bucket 0) not MISSING. Lead's check_difficulty_coverage gate
        trusted missing_difficulty_count; a corpus of malformed stamps
        silently bypassed the gate — the LAST hole in the 5efac14 coverage
        gate (absent stamps caught; malformed weren't).

        Post-fix: dict without valid numeric `scalar` key counts as MISSING."""
        samples = [
            # Malformed: nested dict with no 'scalar' key (only 'signals')
            {"quadruplet": {"code": "x"},
             "difficulty": {"signals": {"some_signal": 0.5}}},
            # Malformed: 'scalar' is None
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": None}},
            # Malformed: 'scalar' is non-numeric
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": "abc"}},
            # Sound: valid nested stamp
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.7}},
        ]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(buckets.missing_difficulty_count, 3, (
            "Malformed nested dicts (no 'scalar', None, non-numeric) must "
            "count as MISSING, not as stamped-easy. Pre-fix: missing=0 "
            "→ coverage gate bypassed. Post-fix: missing=3."))
        # The 3 malformed samples bucket to 0 (scalar=0.0 fallback); valid 0.7 → bucket 2
        self.assertEqual(len(buckets[0]), 3)
        self.assertEqual(len(buckets[2]), 1)

    def test_malformed_scalar_bool_counts_as_missing(self):
        """Defensive: a 'scalar' value that's a bool (Python gotcha; bool ⊂ int)
        is rejected as malformed. Same shape as the compute_difficulty weight-
        validation bool-rejection (7b3d8be) — operator likely meant 1.0 / 0.0.
        Catch as missing rather than silently mapping True→1.0 / False→0.0."""
        samples = [
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": True}},
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": False}},
        ]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(buckets.missing_difficulty_count, 2,
            "bool scalar values must count as MISSING (Python gotcha)")

    def test_non_finite_scalar_counts_as_missing(self):
        """Per codex T17:45Z MED (via lead relay): pre-fix accepted numeric-
        but-NON-FINITE scalars (inf, -inf, nan) — passed the isinstance-numeric
        guard, bucketed to nonsensical bucket-IDs, bypassed coverage-count.
        Companion to lead's _coerce_difficulty consumer-side fix at 21dee9a
        — completes the difficulty-finiteness sweep across the pipeline
        (consumer + stratifier + converter).

        Post-fix: non-finite numeric scalars (inf, -inf, nan) count as MISSING,
        matching the conservative match for lead's coverage gate."""
        samples = [
            # Non-finite nested scalar
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": float("inf")}},
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": float("-inf")}},
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": float("nan")}},
            # Non-finite flat scalar (same finiteness guard at flat branch)
            {"quadruplet": {"code": "x"}, "difficulty": float("inf")},
            {"quadruplet": {"code": "x"}, "difficulty": float("nan")},
            # Sound for contrast
            {"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.7}},
        ]
        buckets = stratified_sample(samples, num_buckets=4)
        self.assertEqual(buckets.missing_difficulty_count, 5,
            "5 non-finite scalars (3 nested + 2 flat) must count as MISSING; "
            "completes the malformed-difficulty sweep per codex T17:45Z "
            f"(via lead relay). Got: {buckets.missing_difficulty_count}")
        # Sound 0.7 → bucket 2; non-finites scalar=0.0 fallback → bucket 0
        self.assertEqual(len(buckets[0]), 5)
        self.assertEqual(len(buckets[2]), 1)


class TestPerBucketSummary(unittest.TestCase):
    def test_summary_shape_with_all_buckets_populated(self):
        """Per-bucket summary returns ordered list with bucket_id + difficulty_range
        + count + success_count + accuracy. Lead's PR 2 contract."""
        bucketed_results = {
            0: {"total": 10, "success_count": 8},
            1: {"total": 8, "success_count": 5},
            2: {"total": 5, "success_count": 2},
            3: {"total": 2, "success_count": 1},
        }
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertEqual(len(summary), 4)
        # Ordered by bucket_id ascending
        for i, b in enumerate(summary):
            self.assertEqual(b["bucket_id"], i)
        # Shape check
        for b in summary:
            self.assertIn("bucket_id", b)
            self.assertIn("difficulty_range", b)
            self.assertIn("count", b)
            self.assertIn("success_count", b)
            self.assertIn("accuracy", b)
        # Accuracy math
        self.assertAlmostEqual(summary[0]["accuracy"], 0.8)
        self.assertAlmostEqual(summary[2]["accuracy"], 0.4)

    def test_empty_bucket_yields_zero_accuracy_not_division_error(self):
        """Empty bucket (count=0) must produce accuracy=0.0 not ZeroDivisionError.
        Catches regression where future eval forgets the count-zero guard."""
        bucketed_results = {0: {"total": 0, "success_count": 0}}
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertEqual(summary[0]["count"], 0)
        self.assertEqual(summary[0]["accuracy"], 0.0)

    def test_missing_bucket_id_defaults_to_zero(self):
        """If a bucket has no results dict (e.g., empty bucket skipped in main),
        the summary still emits a 0/0 entry for it. Back-compat with sparse data."""
        bucketed_results = {0: {"total": 10, "success_count": 5}}  # only bucket 0 has data
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertEqual(summary[0]["count"], 10)
        # Buckets 1-3 should have count 0 + accuracy 0
        for b in range(1, 4):
            self.assertEqual(summary[b]["count"], 0)
            self.assertEqual(summary[b]["accuracy"], 0.0)

    def test_difficulty_range_correctly_computed(self):
        """The difficulty_range per bucket reflects equal-width bins over [0, 1].
        Sanity check that the report-format documentation matches behavior."""
        bucketed_results = {0: {"total": 1, "success_count": 1},
                            1: {"total": 1, "success_count": 1},
                            2: {"total": 1, "success_count": 1},
                            3: {"total": 1, "success_count": 1}}
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertEqual(summary[0]["difficulty_range"], [0.0, 0.25])
        self.assertEqual(summary[1]["difficulty_range"], [0.25, 0.5])
        self.assertEqual(summary[2]["difficulty_range"], [0.5, 0.75])
        self.assertEqual(summary[3]["difficulty_range"], [0.75, 1.0])

    def test_accuracy_uses_auditable_denominator_per_modelauditor_contract(self):
        """Per codex T11:15Z @c0b86af MED (lead-relay): accuracy denominator is
        AUDITABLE samples, not TOTAL. ModelAuditor contract: 'a testbench-less
        sample is neither a pass nor a fail of the model; including it would
        make the number untrustworthy.' Pre-fix: success_count / total
        inflated accuracy when testbench-less samples were present (they got
        counted as failures); deflated accuracy when present (depending on
        default-treatment).

        This bug fed directly into lead's PR 2 A/B delta + do-no-harm verdict
        (codex flagged the recurrence on 54d950a delta + c0b86af here).
        """
        # Bucket 0: 10 total samples, only 8 are auditable (2 testbench-less);
        # 6 of those 8 succeed → accuracy is 6/8 = 75% (NOT 6/10 = 60%).
        bucketed_results = {
            0: {"total": 10, "auditable": 8, "success_count": 6},
            1: {"total": 5, "auditable": 5, "success_count": 4},
        }
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertAlmostEqual(summary[0]["accuracy"], 0.75,
            msg="Bucket 0: 6 successes / 8 auditable = 75% per ModelAuditor "
                "contract; would be 60% with total-denominator bug")
        self.assertAlmostEqual(summary[1]["accuracy"], 0.8,
            msg="Bucket 1 (no testbench-less samples): 4/5 = 80%; matches "
                "old behavior when auditable == total")
        # Both count + auditable preserved in output for transparency
        self.assertEqual(summary[0]["count"], 10)
        self.assertEqual(summary[0]["auditable"], 8)

    def test_accuracy_falls_back_to_total_when_auditable_missing(self):
        """Back-compat: when bucketed_result lacks the auditable key (fixture
        data, pre-9034f03 callers, manual eval results not produced via
        ModelAuditor), per_bucket_summary falls back to using `total` as the
        denominator. Preserves earlier behavior on inputs that don't carry
        the auditable signal."""
        # No "auditable" field; should use total as denominator
        bucketed_results = {0: {"total": 10, "success_count": 7}}  # no auditable
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertAlmostEqual(summary[0]["accuracy"], 0.7,
            msg="Back-compat: missing auditable → fall back to total denominator")
        # Output still surfaces auditable field (set to total per fallback)
        self.assertEqual(summary[0]["auditable"], 10)

    def test_accuracy_zero_auditable_yields_zero_not_division_error(self):
        """Edge case: bucket has total > 0 but auditable = 0 (all samples
        testbench-less) → accuracy=0.0 not ZeroDivisionError."""
        bucketed_results = {0: {"total": 5, "auditable": 0, "success_count": 0}}
        summary = per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertEqual(summary[0]["accuracy"], 0.0)
        self.assertEqual(summary[0]["auditable"], 0)
        self.assertEqual(summary[0]["count"], 5)

    def test_success_count_exceeds_auditable_raises_pass_e_tier_3(self):
        """Per codex T20:25Z MED (via lead relay): Pass E Tier 3 cross-parameter
        consistency. Pre-fix `accuracy = success_count / auditable` could yield
        > 1.0 if a synthesized eval_fn returned success_count > auditable.
        Lead 257c0cc fail-closed at ab_delta_report; ROOT fix enforces invariant
        0 <= success_count <= auditable <= total at producer."""
        bucketed_results = {0: {"total": 10, "auditable": 3, "success_count": 5}}
        with self.assertRaises(ValueError) as cm:
            per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertIn("success_count=5", str(cm.exception))
        self.assertIn("auditable=3", str(cm.exception))
        self.assertIn("Pass E", str(cm.exception))

    def test_auditable_exceeds_total_raises_pass_e_tier_3(self):
        """Per codex T20:25Z: auditable > total violates count invariant."""
        bucketed_results = {0: {"total": 3, "auditable": 5, "success_count": 2}}
        with self.assertRaises(ValueError) as cm:
            per_bucket_summary(bucketed_results, num_buckets=4)
        self.assertIn("auditable=5", str(cm.exception))
        self.assertIn("total=3", str(cm.exception))
        self.assertIn("Pass E", str(cm.exception))

    def test_negative_counts_raise_pass_e_tier_3(self):
        """Per codex T20:25Z: negative counts violate non-negative invariant.
        Pre-fix `accuracy = -1 / 3 = -0.33` corrupted verdict."""
        # Negative success_count
        with self.assertRaises(ValueError) as cm:
            per_bucket_summary({0: {"total": 10, "auditable": 5, "success_count": -1}},
                               num_buckets=4)
        self.assertIn("success_count", str(cm.exception))
        # Negative total
        with self.assertRaises(ValueError) as cm:
            per_bucket_summary({0: {"total": -5, "auditable": 3, "success_count": 2}},
                               num_buckets=4)
        self.assertIn("total", str(cm.exception))
        # Negative auditable
        with self.assertRaises(ValueError) as cm:
            per_bucket_summary({0: {"total": 10, "auditable": -3, "success_count": 0}},
                               num_buckets=4)
        self.assertIn("auditable", str(cm.exception))

    def test_non_int_counts_raise_pass_e_tier_1a(self):
        """Per codex T20:25Z: non-int counts (float / bool / str) rejected
        at Tier 1a type-completeness boundary."""
        # Float count
        with self.assertRaises(ValueError):
            per_bucket_summary({0: {"total": 10.5, "auditable": 5, "success_count": 2}},
                               num_buckets=4)
        # Bool count (bool ⊂ int gotcha)
        with self.assertRaises(ValueError):
            per_bucket_summary({0: {"total": True, "auditable": 1, "success_count": 0}},
                               num_buckets=4)
        # String count
        with self.assertRaises(ValueError):
            per_bucket_summary({0: {"total": "10", "auditable": 5, "success_count": 2}},
                               num_buckets=4)

    def test_stratified_sample_rejects_none_seed_per_codex_t00_30z(self):
        """Per codex T00:30Z via lead T00:30Z relay: seed=None silently
        nondeterministic. Pre-fix random.Random(None) seeds from OS clock —
        defeats documented deterministic-subsampling contract.
        Post-fix: TypeError on seed=None (Pass E Tier 1a)."""
        samples = [{"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.5}}]
        with self.assertRaises(TypeError):
            stratified_sample(samples, n_per_bucket=1, num_buckets=2, seed=None)

    def test_stratified_sample_rejects_non_int_seed_per_codex_t00_30z(self):
        """Per codex T00:30Z: seed must be int (Pass E Tier 1a). Reject
        float/str/list/bool."""
        samples = [{"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.5}}]
        for bad in [1.5, "42", [42], True, False]:
            with self.assertRaises(TypeError,
                msg=f"Per codex T00:30Z: seed must be int; got {type(bad).__name__}={bad!r}"):
                stratified_sample(samples, n_per_bucket=1, num_buckets=2, seed=bad)

    def test_stratified_sample_accepts_valid_int_seed(self):
        """Post-fix back-compat: valid int seeds (including 0) still accepted."""
        samples = [{"quadruplet": {"code": "x"}, "difficulty": {"scalar": 0.5}}
                   for _ in range(10)]
        # Default seed=0 still works
        b1 = stratified_sample(samples, n_per_bucket=2, num_buckets=2)
        # Explicit int seed works + deterministic (same seed → same ids)
        b2 = stratified_sample(samples, n_per_bucket=2, num_buckets=2, seed=42)
        b3 = stratified_sample(samples, n_per_bucket=2, num_buckets=2, seed=42)
        # Deterministic: same seed yields same partition
        for k in b2:
            self.assertEqual(len(b2[k]), len(b3[k]),
                "Per codex T00:30Z: same int seed must reproduce deterministic subsample")


if __name__ == "__main__":
    unittest.main()
