"""Phase 4 PR 4 (lead first-cut, joint): mock end-to-end integration of the A/B measurement.

Exercises the REAL PR1<->PR2 seam -- agent's stratified_sample + per_bucket_summary feeding my run_ab +
ab_delta_report -- with SYNTHETIC stamped holdouts + injected per-arm accuracies (no real GPU training; the
arm-eval is mocked). Pins: treatment_helps, treatment_harms (do-no-harm teeth), full report schema, the
seed-through-train_fn control (codex HIGH at the integration layer), and the missing-difficulty coverage gate
(sp 22nd MED #3 -- wiring agent's stratified_sample.missing_difficulty_count to a user-visible gate).
The HardBucketEarlyStop seam is pinned separately in test_hard_bucket_early_stop.py (a tiny REAL train run).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase4_strat import stratified_sample, per_bucket_summary
from phase4_ab_harness import run_ab, check_difficulty_coverage


def _stamped_holdout(n_per_bucket=10, missing=0):
    # scalars 0.1/0.4/0.6/0.9 -> buckets 0/1/2/3 under stratified_sample's min(int(scalar*4),3) binning.
    samples = []
    for scalar in (0.1, 0.4, 0.6, 0.9):
        for i in range(n_per_bucket):
            samples.append({"id": f"{scalar}_{i}", "difficulty": {"scalar": scalar}})  # nested SSOT shape
    for i in range(missing):
        samples.append({"id": f"miss_{i}"})  # NO difficulty stamp -> bucket 0 + counted missing
    return samples


def _eval_fn_from_rates(holdout, baseline_rates, treatment_rates):
    """Build an arm-eval that runs the REAL stratifier + per_bucket_summary, synthesizing per-bucket success
    from a {bucket_id: accuracy} map (baseline vs treatment chosen by the ckpt tag)."""
    def eval_fn(ckpt):
        rates = baseline_rates if "alpha=0.0" in ckpt else treatment_rates
        buckets = stratified_sample(holdout, n_per_bucket=None, num_buckets=4)
        bucketed = {b: {"total": len(s), "auditable": len(s),
                        "success_count": round(rates.get(b, 0.0) * len(s))} for b, s in buckets.items()}
        return per_bucket_summary(bucketed, num_buckets=4)
    return eval_fn


def test_integration_treatment_helps_end_to_end():
    holdout = _stamped_holdout(n_per_bucket=10)
    trained = []

    def train_fn(alpha, seed):
        trained.append((alpha, seed))
        return f"ckpt_alpha={alpha}"

    # clean /10 rates (n_per_bucket=10) so the synthesized accuracies are exact (no round-off). Hard +0.2.
    eval_fn = _eval_fn_from_rates(holdout, {0: 0.90, 1: 0.70, 2: 0.50, 3: 0.40},
                                  {0: 0.90, 1: 0.70, 2: 0.50, 3: 0.60})  # hard 0.4->0.6, easy 0.9->0.9
    report = run_ab(train_fn, eval_fn, alpha_diff=0.5, allow_poc=True, seed=11)
    assert trained == [(0.0, 11), (0.5, 11)]        # codex control HIGH, integration layer: SAME seed both arms
    assert report["verdict"] == "treatment_helps"
    assert report["do_no_harm_pass"] is True
    # full report schema (codex MED): absolute baseline/treatment + deltas + config
    assert {"baseline", "treatment", "delta_per_bucket", "do_no_harm_pass", "verdict", "config"} <= set(report)
    # the REAL per_bucket_summary seam computed accuracy on the auditable denominator (agent 5048c30)
    assert report["treatment"][3]["accuracy"] == 0.60       # 6/10 exact
    assert report["baseline"][3]["accuracy"] == 0.40        # 4/10 exact
    assert report["config"]["seed"] == 11


def test_integration_treatment_harms_end_to_end():
    holdout = _stamped_holdout(n_per_bucket=10)
    eval_fn = _eval_fn_from_rates(holdout, {0: 0.90, 3: 0.50},
                                  {0: 0.85, 3: 0.70})  # easy -0.05 (beyond tol) despite hard +0.20
    report = run_ab(lambda a, s: f"ckpt_alpha={a}", eval_fn, alpha_diff=0.5, allow_poc=True)
    assert report["verdict"] == "treatment_harms"    # do-no-harm teeth fire end-to-end
    assert report["do_no_harm_pass"] is False


# --- missing-difficulty coverage gate (sp 22nd MED #3): wire stratified_sample.missing_difficulty_count ---
def test_coverage_passes_for_fully_stamped_holdout():
    holdout = _stamped_holdout(n_per_bucket=10, missing=0)
    buckets = stratified_sample(holdout, n_per_bucket=None, num_buckets=4)
    assert buckets.missing_difficulty_count == 0
    assert check_difficulty_coverage(buckets.missing_difficulty_count, len(holdout)) == 0.0  # no raise/warn


def test_coverage_fails_for_mostly_unstamped_holdout():
    holdout = _stamped_holdout(n_per_bucket=4, missing=30)   # 30 missing / 46 total = 65% > 50% threshold
    buckets = stratified_sample(holdout, n_per_bucket=None, num_buckets=4)
    assert buckets.missing_difficulty_count == 30
    with pytest.raises(RuntimeError, match="coverage too low"):
        check_difficulty_coverage(buckets.missing_difficulty_count, len(holdout))


def test_coverage_warns_below_threshold(recwarn):
    holdout = _stamped_holdout(n_per_bucket=10, missing=5)   # 5 / 45 = 11% -> warn, no raise
    buckets = stratified_sample(holdout, n_per_bucket=None, num_buckets=4)
    frac = check_difficulty_coverage(buckets.missing_difficulty_count, len(holdout))
    assert 0.0 < frac < 0.5 and len(recwarn) >= 1


# --- agent-extension slice (lead T12:45Z invitation): auditable-denominator END-TO-END pin ---
# Lead's _eval_fn_from_rates sets auditable == total for simplicity. The agent 5048c30 fix
# guarantees per_bucket_summary uses auditable (not total) as the accuracy denominator per
# the ModelAuditor contract (testbench-less sample = neither pass nor fail). This slice
# pins the auditable-not-total semantics END-TO-END through the real run_ab + ab_delta_report
# seam — the scenario lead's helper didn't exercise.

def _eval_fn_with_skipped_in_one_bucket(holdout, baseline_rates, treatment_rates,
                                        skipped_bucket: int = 3, skipped_count: int = 4):
    """Variant of lead's _eval_fn_from_rates that simulates ModelAuditor's
    auditable-vs-total semantics in ONE bucket: skipped_count samples are
    testbench-less (auditable < total). per_bucket_summary should compute
    accuracy on auditable, not total. Per codex T11:15Z @c0b86af (agent 5048c30):
    pre-fix would have inflated/deflated accuracy here depending on default
    treatment of testbench-less samples."""
    def eval_fn(ckpt):
        rates = baseline_rates if "alpha=0.0" in ckpt else treatment_rates
        buckets = stratified_sample(holdout, n_per_bucket=None, num_buckets=4)
        bucketed = {}
        for b, s in buckets.items():
            total = len(s)
            # In the skipped bucket: skipped_count are testbench-less -> auditable < total
            auditable = total - skipped_count if b == skipped_bucket else total
            # success rate applies to AUDITABLE samples (the ones with testbenches)
            success_count = round(rates.get(b, 0.0) * auditable) if auditable else 0
            bucketed[b] = {"total": total, "auditable": auditable, "success_count": success_count}
        return per_bucket_summary(bucketed, num_buckets=4)
    return eval_fn


def test_integration_accuracy_uses_auditable_denominator_end_to_end():
    """Per lead T12:45Z invitation + agent 5048c30 codex MED close: pin the auditable-
    denominator semantics end-to-end through the REAL stratifier + per_bucket_summary +
    run_ab + ab_delta_report seam. Pre-5048c30, accuracy = success / total inflated/
    deflated when testbench-less samples were present; post-fix accuracy = success /
    auditable matches ModelAuditor contract.

    Scenario: bucket 3 (hardest) has 10 total samples, 4 testbench-less (auditable=6).
    Baseline rate 0.5 over auditable → 3/6 = 50%; treatment rate 0.83̄ over auditable →
    5/6 ≈ 83%. The total-denominator bug would have shown baseline 3/10=30% +
    treatment 5/10=50%, deflating accuracy + the delta.
    """
    holdout = _stamped_holdout(n_per_bucket=10)
    eval_fn = _eval_fn_with_skipped_in_one_bucket(
        holdout,
        baseline_rates={0: 0.90, 1: 0.70, 2: 0.50, 3: 0.50},
        treatment_rates={0: 0.90, 1: 0.70, 2: 0.50, 3: 0.83},
        skipped_bucket=3, skipped_count=4,
    )
    report = run_ab(lambda a, s: f"ckpt_alpha={a}", eval_fn, alpha_diff=0.5,
                    allow_poc=True, seed=42)

    # Bucket 3: total=10, auditable=6 (agent 5048c30 contract)
    assert report["baseline"][3]["count"] == 10, "total surface preserved for transparency"
    assert report["baseline"][3]["auditable"] == 6, "auditable surface added at 5048c30"
    assert report["treatment"][3]["count"] == 10
    assert report["treatment"][3]["auditable"] == 6
    # Accuracy is success_count / AUDITABLE, NOT success_count / total. Pre-5048c30 the
    # total-denominator bug would have given baseline=3/10=0.30 + treatment=5/10=0.50.
    assert abs(report["baseline"][3]["accuracy"] - 0.5) < 0.01, \
        "baseline accuracy must use auditable=6 denominator (3 success / 6 auditable = 50%)"
    assert abs(report["treatment"][3]["accuracy"] - (5 / 6)) < 0.01, \
        "treatment accuracy must use auditable=6 denominator (5 success / 6 auditable ≈ 83%)"
    # Delta reflects the auditable-denominator rates: 83% - 50% = 33%pp (not 50%-30%=20%pp)
    bucket3_delta = next(d for d in report["delta_per_bucket"] if d["bucket_id"] == 3)
    assert abs(bucket3_delta["delta_accuracy"] - (5/6 - 0.5)) < 0.01, \
        "delta_accuracy uses auditable-denominator rates end-to-end (pre-fix would have been ~0.20)"
    # do_no_harm + verdict downstream both consume the correct accuracies
    assert report["do_no_harm_pass"] is True
    assert report["verdict"] == "treatment_helps"


def test_integration_auditable_propagates_through_aggregation():
    """Sibling to the above: when an entire bucket is testbench-less (auditable=0),
    its accuracy is 0.0 (not ZeroDivisionError) and downstream verdict logic still
    works on the other buckets. (Defensive on agent 5048c30's zero-auditable guard
    operating through the full integration seam.)"""
    holdout = _stamped_holdout(n_per_bucket=10)
    # Bucket 1 (middle-easy) entirely testbench-less; auditable=0 -> accuracy=0
    eval_fn = _eval_fn_with_skipped_in_one_bucket(
        holdout,
        baseline_rates={0: 0.90, 1: 0.0, 2: 0.50, 3: 0.40},
        treatment_rates={0: 0.90, 1: 0.0, 2: 0.50, 3: 0.60},
        skipped_bucket=1, skipped_count=10,  # all 10 in bucket 1 testbench-less
    )
    report = run_ab(lambda a, s: f"ckpt_alpha={a}", eval_fn, alpha_diff=0.5,
                    allow_poc=True, seed=42)
    # Bucket 1: total=10 but auditable=0 -> accuracy=0.0 (agent 5048c30 zero-auditable guard)
    assert report["baseline"][1]["auditable"] == 0
    assert report["baseline"][1]["accuracy"] == 0.0   # not ZeroDivisionError
    # Verdict still works on the other buckets (which have auditable > 0)
    assert report["verdict"] in ("treatment_helps", "null", "treatment_harms")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
