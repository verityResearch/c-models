"""Phase 4 PR 2 (lead lane): two-arm A/B harness — delta/do-no-harm report logic + run-gate + injected
orchestration. Pure-logic tests; no real training (the joint PR 4 integration test exercises real training).
"""
import os
import sys
import inspect

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase4_ab_harness import (
    PHASE4_DEFAULT_MAX_NEW_TOKENS,
    _audit_bucket_with_truncation,
    _preflight_trainer_alpha_diff_unlock,
    ab_delta_report,
    build_arg_parser,
    check_difficulty_coverage,
    check_gradient_gate,
    check_run_gate,
    run_ab,
)
from difficulty_gradient_gate import difficulty_gradient_report
from phase4_strat import per_bucket_summary


def _bucket(bid, accuracy, count=50):
    return {"bucket_id": bid, "accuracy": accuracy, "count": count, "success_count": int(accuracy * count)}


# --- ab_delta_report: the novel delta + do-no-harm verdict logic ---
def test_treatment_helps_hard_without_harming_easy():
    base = [_bucket(0, 0.90), _bucket(1, 0.70), _bucket(2, 0.50), _bucket(3, 0.30)]
    treat = [_bucket(0, 0.90), _bucket(1, 0.72), _bucket(2, 0.55), _bucket(3, 0.45)]  # hard bucket +0.15
    r = ab_delta_report(base, treat)
    assert r["verdict"] == "treatment_helps"
    assert r["do_no_harm_pass"] is True
    assert abs(r["hard_bucket_delta"] - 0.15) < 1e-9
    assert abs(r["easy_bucket_delta"] - 0.0) < 1e-9


def test_delta_report_carries_truncation_diagnostics():
    base = [_bucket(0, 0.90)]
    treat = [_bucket(0, 0.80)]
    base[0]["truncated_count"] = 1
    base[0]["truncated_failures"] = 0
    treat[0]["truncated_count"] = 2
    treat[0]["truncated_failures"] = 1

    delta = ab_delta_report(base, treat)["delta_per_bucket"][0]

    assert delta["baseline_truncated_count"] == 1
    assert delta["treatment_truncated_count"] == 2
    assert delta["baseline_truncated_failures"] == 0
    assert delta["treatment_truncated_failures"] == 1


def test_phase4_cli_defaults_to_long_eval_generation_budget():
    args = build_arg_parser().parse_args(["--holdout", "holdout.json", "--alpha-diff", "0.5"])
    explicit = build_arg_parser().parse_args([
        "--holdout", "holdout.json",
        "--alpha-diff", "0.5",
        "--max-new-tokens", "2048",
    ])

    assert args.max_new_tokens == PHASE4_DEFAULT_MAX_NEW_TOKENS
    assert args.max_new_tokens > 100
    assert explicit.max_new_tokens == 2048


def test_bucket_eval_attaches_only_this_bucket_truncation_flags():
    class FakeModelInterface:
        truncation_flags = [True]

    class FakeAuditor:
        def run_audit(self, _samples):
            FakeModelInterface.truncation_flags.extend([False, True])
            return {
                "total": 2,
                "auditable": 2,
                "success_count": 1,
                "details": [{"success": True}, {"success": False}],
            }

    def attach(results, flags):
        results["seen_flags"] = list(flags)
        results["truncated_count"] = sum(bool(flag) for flag in flags)
        results["truncated_failures"] = 1
        return results

    result = _audit_bucket_with_truncation(
        FakeAuditor(),
        FakeModelInterface(),
        [{}, {}],
        attach,
    )

    assert result["seen_flags"] == [False, True]
    assert result["truncated_count"] == 1


def test_per_bucket_summary_preserves_truncation_diagnostics():
    summary = per_bucket_summary({
        0: {
            "total": 3,
            "auditable": 2,
            "success_count": 1,
            "truncated_count": 2,
            "truncated_failures": 1,
        },
    }, num_buckets=1)

    assert summary[0]["truncated_count"] == 2
    assert summary[0]["truncated_failures"] == 1


def test_treatment_harms_easy_is_rejected_even_with_hard_gains():
    base = [_bucket(0, 0.90), _bucket(3, 0.30)]
    treat = [_bucket(0, 0.85), _bucket(3, 0.50)]  # easy -0.05 (beyond tol) despite hard +0.20
    r = ab_delta_report(base, treat, easy_regression_tol=0.01)
    assert r["verdict"] == "treatment_harms"
    assert r["do_no_harm_pass"] is False


def test_no_material_change_is_null():
    base = [_bucket(0, 0.90), _bucket(3, 0.30)]
    treat = [_bucket(0, 0.90), _bucket(3, 0.305)]  # hard +0.005 (within tol)
    assert ab_delta_report(base, treat)["verdict"] == "null"


def test_verdict_carries_resolution_bucket_count():
    # sp's falsifiability reframe (difficulty-hardening design thread): the verdict -- especially "null" -- must
    # name the RESOLUTION (distinct auditable difficulty buckets it ran at), so a null at low resolution isn't
    # misread as a clean "DRO doesn't help".
    base = [_bucket(0, 0.90), _bucket(3, 0.30)]
    treat = [_bucket(0, 0.90), _bucket(3, 0.305)]
    r = ab_delta_report(base, treat)
    assert r["verdict"] == "null" and r["resolution"] == 2      # the null names the 2 buckets it ran at
    # resolution tracks the auditable-bucket count: a 3-bucket run reports 3
    base3 = [_bucket(0, 0.9), _bucket(2, 0.6), _bucket(4, 0.30)]
    treat3 = [_bucket(0, 0.9), _bucket(2, 0.6), _bucket(4, 0.305)]
    assert ab_delta_report(base3, treat3)["resolution"] == 3


def test_per_bucket_deltas_and_empty_bucket_handling():
    base = [_bucket(0, 0.80), _bucket(1, 0.0, count=0), _bucket(3, 0.40)]  # bucket 1 empty
    treat = [_bucket(0, 0.82), _bucket(1, 0.0, count=0), _bucket(3, 0.50)]
    r = ab_delta_report(base, treat)
    deltas = {d["bucket_id"]: d["delta_accuracy"] for d in r["delta_per_bucket"]}
    assert abs(deltas[0] - 0.02) < 1e-9 and abs(deltas[3] - 0.10) < 1e-9
    # empty bucket 1 carries no signal: easy anchors on bucket 0, hard on bucket 3
    assert abs(r["easy_bucket_delta"] - 0.02) < 1e-9 and abs(r["hard_bucket_delta"] - 0.10) < 1e-9


def test_asymmetric_hard_gain_threshold():
    # sp 22nd MED #2: the hard-GAIN threshold is SEPARATE from the easy-regression tolerance (distinct
    # concerns -- "how much easy drop do-no-harm accepts" vs "how much hard lift counts as a win").
    base = [_bucket(0, 0.90), _bucket(3, 0.50)]
    treat = [_bucket(0, 0.90), _bucket(3, 0.53)]  # hard +0.03, easy +0
    # symmetric default (hard_gain_threshold = easy_regression_tol = 0.01): +0.03 > 0.01 -> helps
    assert ab_delta_report(base, treat, easy_regression_tol=0.01)["verdict"] == "treatment_helps"
    # asymmetric: require a LARGER hard gain (0.05) to call a win -> +0.03 is not enough -> null
    r = ab_delta_report(base, treat, easy_regression_tol=0.01, hard_gain_threshold=0.05)
    assert r["verdict"] == "null"
    assert r["hard_gain_threshold"] == 0.05 and r["easy_regression_tol"] == 0.01


def _b(bid, accuracy, count=10, auditable=None):
    aud = count if auditable is None else auditable
    return {"bucket_id": bid, "accuracy": accuracy, "count": count, "auditable": aud,
            "success_count": int(accuracy * aud)}


def test_zero_auditable_easy_anchor_does_not_mask_real_regression():
    # codex MED @18e7751: bucket 0 has count>0 but auditable=0 (all testbench-less -> accuracy 0.0 by guard) in
    # both arms, so it must NOT be the do-no-harm anchor. The REAL easiest auditable bucket (1) regressed hard.
    base = [_b(0, 0.0, count=10, auditable=0), _b(1, 0.90), _b(3, 0.40)]
    treat = [_b(0, 0.0, count=10, auditable=0), _b(1, 0.50), _b(3, 0.60)]  # bucket 1 -0.40, bucket 3 +0.20
    r = ab_delta_report(base, treat)
    assert r["verdict"] == "treatment_harms"               # anchored on bucket 1, not the zero-auditable 0
    assert r["do_no_harm_pass"] is False
    assert abs(r["easy_bucket_delta"] - (-0.40)) < 1e-9


def test_zero_auditable_hard_anchor_does_not_mask_real_lift():
    # codex MED @18e7751: the hardest bucket (3) has auditable=0 -> NOT the hard-gain anchor. The real hardest
    # auditable bucket (2) lifted +0.20 -> must be treatment_helps, not null.
    base = [_b(0, 0.90), _b(2, 0.40), _b(3, 0.0, count=10, auditable=0)]
    treat = [_b(0, 0.90), _b(2, 0.60), _b(3, 0.0, count=10, auditable=0)]
    r = ab_delta_report(base, treat)
    assert r["verdict"] == "treatment_helps"               # anchored on bucket 2, not the zero-auditable 3
    assert abs(r["hard_bucket_delta"] - 0.20) < 1e-9


def test_ab_delta_report_rejects_invalid_thresholds():
    # codex MED-HIGH: inf easy_regression_tol masks catastrophic easy harm; negative hard_gain_threshold reports
    # false "treatment_helps" at zero hard gain. Reject non-finite/negative/bool thresholds.
    base, treat = [_bucket(0, 0.9), _bucket(3, 0.5)], [_bucket(0, 0.9), _bucket(3, 0.5)]
    # >1 disables the gate too: accuracy deltas are bounded to [-1,1], so easy_regression_tol=1.5 tolerates ALL
    # harm and hard_gain_threshold=1.5 can never fire (codex residual -- range-check, not just finite+non-neg).
    for bad in [float("inf"), float("nan"), -0.1, 1.5, True]:
        with pytest.raises(ValueError, match=r"finite in \[0,1\]"):
            ab_delta_report(base, treat, easy_regression_tol=bad)
        with pytest.raises(ValueError, match=r"finite in \[0,1\]"):
            ab_delta_report(base, treat, hard_gain_threshold=bad)


def test_ab_delta_report_rejects_zero_evaluable_samples():
    # codex HIGH: n_per_bucket=0 (or an empty holdout) -> every bucket empty -> the do-no-harm verdict would
    # default to a normal-looking "null" on ZERO evaluable samples. Fail closed instead.
    empty = [{"bucket_id": 0, "accuracy": 0.0, "count": 0, "auditable": 0},
             {"bucket_id": 3, "accuracy": 0.0, "count": 0, "auditable": 0}]
    with pytest.raises(ValueError, match="zero evaluable samples"):
        ab_delta_report(empty, empty)


def test_ab_delta_report_rejects_duplicate_and_mismatched_buckets():
    # codex HIGH: a duplicate bucket_id silently collapses in the dict -> verdict on a deduped subset; mismatched
    # arm bucket-sets -> the A/B compares different buckets but still emits a normal verdict.
    base = [_bucket(0, 0.9), _bucket(3, 0.5)]
    with pytest.raises(ValueError, match="duplicate bucket_id"):
        ab_delta_report([_bucket(0, 0.9), _bucket(0, 0.8)], base)        # duplicate bucket 0 in baseline
    with pytest.raises(ValueError, match="same buckets"):
        ab_delta_report(base, [_bucket(0, 0.9), _bucket(2, 0.5)])        # treatment has bucket 2, not 3


def test_ab_delta_report_rejects_impossible_bucket_accuracy():
    # codex MED: an impossible per_bucket_summary accuracy (>1 / negative / NaN, from success>auditable etc.)
    # must NOT flow into the do-no-harm verdict. ab_delta_report fails closed before computing.
    good = [_bucket(0, 0.9), _bucket(3, 0.5)]
    for bad_acc in [1.5, -0.1, float("nan"), float("inf")]:
        # build the bucket dict directly -- _bucket's int(accuracy*count) would itself crash on NaN/inf
        bad_bucket = {"bucket_id": 3, "accuracy": bad_acc, "count": 50, "success_count": 50}
        bad = [_bucket(0, 0.9), bad_bucket]
        with pytest.raises(ValueError, match=r"outside \[0,1\]"):
            ab_delta_report(good, bad)                  # impossible accuracy in treatment
        with pytest.raises(ValueError, match=r"outside \[0,1\]"):
            ab_delta_report(bad, good)                  # impossible accuracy in baseline


def test_check_difficulty_coverage_rejects_invalid_max_missing_fraction():
    # codex MED-HIGH: NaN/inf/>1 max_missing_fraction disables the coverage gate (a fully-unstamped holdout
    # would pass). Reject non-finite / out-of-[0,1] / bool.
    for bad in [float("nan"), float("inf"), 1.5, -0.1, True]:
        with pytest.raises(ValueError, match="max_missing_fraction must be finite"):
            check_difficulty_coverage(10, 100, max_missing_fraction=bad)


def test_check_difficulty_coverage_rejects_invalid_missing_count():
    # codex LOW-MED: missing_count must be an int in [0, total] (a malformed count -> impossible fraction).
    for bad in [-1, 101, 1.5, True]:
        with pytest.raises(ValueError, match="missing_count must be an int"):
            check_difficulty_coverage(bad, 100)


def test_check_difficulty_coverage_rejects_invalid_total():
    # codex residual: total must be a positive int (total=True / float total -> impossible fractions, "1/True").
    for bad in [True, 100.0, 0, -5]:
        with pytest.raises(ValueError, match="total must be a positive int"):
            check_difficulty_coverage(10, bad)


# --- run-gate: fail-closed on POC signals ---
def test_run_gate_fail_closes_without_hardened_marker(monkeypatch):
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    with pytest.raises(RuntimeError, match="GATED"):
        check_run_gate()


def test_cli_train_eval_wires_gradient_gate_before_training():
    import phase4_ab_harness

    source = inspect.getsource(phase4_ab_harness._cli_train_eval)

    assert "difficulty_scalars=" in source
    assert "bucket_edges=" in source
    assert "min_bucket_count=args.batch_size" in source


def test_cli_train_eval_forces_paired_row_shuffle():
    import phase4_ab_harness

    source = inspect.getsource(phase4_ab_harness._cli_train_eval)

    assert "pre_shuffle_rows=True" in source


def test_cli_train_eval_forces_strict_deterministic_training():
    import phase4_ab_harness

    source = inspect.getsource(phase4_ab_harness._cli_train_eval)

    assert "deterministic_algorithms=True" in source


def test_run_gate_opens_with_hardened_marker(monkeypatch):
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "1")
    check_run_gate()  # no raise


def test_run_gate_opens_with_allow_poc(monkeypatch):
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    check_run_gate(allow_poc=True)  # no raise (plumbing-only smoke)


def test_cli_alpha_diff_preflight_rejects_allow_poc_without_trainer_unlock(
    monkeypatch,
):
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)

    with pytest.raises(RuntimeError, match="ALPHA_DIFF_EXPERIMENTAL"):
        _preflight_trainer_alpha_diff_unlock(0.5, allow_poc=True)


def test_run_gate_rejects_non_bool_allow_poc(monkeypatch):
    # codex MED: a non-bool truthy allow_poc (a library caller, not the store_true CLI) must NOT silently bypass
    # the noise-measuring POC gate -- enforce the bool contract (strict-bool lesson).
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    for bad in [1, "yes", [1], 0.5]:
        with pytest.raises(TypeError, match="allow_poc must be a bool"):
            check_run_gate(allow_poc=bad)


def test_run_gate_treats_string_zero_as_closed(monkeypatch):
    """Per sp 22nd-pass T03:47Z carry-over (codex 03:31Z secondary MED):
    PHASE4_DIFFICULTY_HARDENED='0' must CLOSE the gate (not open it via raw-
    string truthiness). Pre-fix: `bool(os.environ.get(...))` evaluated '0'
    as True since '0' is a non-empty string → operator setting =0 to close
    the gate would have silently OPENED it. Same regression class as the
    c-strict fragmentation MED closed at c0b86af, one layer down at the
    env-parsing layer."""
    import pytest
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "0")
    with pytest.raises(RuntimeError, match="GATED"):
        check_run_gate()


def test_run_gate_treats_string_false_as_closed(monkeypatch):
    """Defensive: PHASE4_DIFFICULTY_HARDENED='false' (lowercase) CLOSES the
    gate. Catches operator-intent vocabulary ('0', 'false', 'no', 'off') vs
    truthy ('1', 'true', 'yes', 'on')."""
    import pytest
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "false")
    with pytest.raises(RuntimeError, match="GATED"):
        check_run_gate()


def test_run_gate_opens_for_truthy_vocabulary(monkeypatch):
    """Defensive coverage of truthy vocabulary: '1', 'true', 'yes', 'on'
    (case-insensitive) all OPEN the gate. Ensures _env_truthy's set is
    operator-friendly, not just literal '1'."""
    for truthy in ["1", "true", "True", "TRUE", "yes", "YES", "on", "On"]:
        monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", truthy)
        check_run_gate()  # no raise — opens for any truthy spelling


# --- run_ab: injected orchestration (no real training) ---
def test_run_ab_trains_both_arms_with_same_seed_and_reports(monkeypatch):
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    trained = []

    def fake_train(alpha_diff, seed):
        trained.append((alpha_diff, seed))
        return f"ckpt_alpha={alpha_diff}"

    def fake_eval(ckpt):
        # treatment (alpha>0) is better on the hard bucket
        hard = 0.50 if "0.0" in ckpt.split("=")[1] else 0.62
        return [_bucket(0, 0.90), _bucket(3, hard)]

    report = run_ab(fake_train, fake_eval, alpha_diff=0.5, allow_poc=True, seed=7)
    # CONTROL (codex HIGH @54d950a): both arms receive the SAME seed so ONLY alpha_diff varies
    assert trained == [(0.0, 7), (0.5, 7)]
    assert report["verdict"] == "treatment_helps"
    assert report["config"]["alpha_diff"] == 0.5
    # codex MED: absolute per-bucket baseline/treatment metrics preserved, not just deltas
    assert "baseline" in report and "treatment" in report
    assert report["treatment"][1]["accuracy"] == 0.62


def test_run_ab_run_gate_fires_before_training(monkeypatch):
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    trained = []
    with pytest.raises(RuntimeError, match="GATED"):
        run_ab(lambda a, s: trained.append((a, s)), lambda c: [], alpha_diff=0.5)  # allow_poc defaults False
    assert trained == []                              # gate fired BEFORE any training


# --- sp's difficulty-gradient gate (track iter_3_c_corpus_diversity P4): refuse a no-gradient corpus ---
def test_difficulty_gradient_report_pins():
    # sp's 3 cases: constant -> n_eff 1.0 REFUSE; uniform -> 3.0 PASS; skewed -> ~1.52 REFUSE.
    E = [0.33, 0.66]
    c = difficulty_gradient_report([1.0] * 6000, E, min_bucket_count=32)
    assert abs(c["n_eff"] - 1.0) < 1e-9 and not c["passed"]              # THIS corpus (constant 1.0)
    u = difficulty_gradient_report([0.1, 0.5, 0.9] * 2000, E, min_bucket_count=32)
    assert abs(u["n_eff"] - 3.0) < 1e-9 and u["passed"]
    s = difficulty_gradient_report([0.9] * 800 + [0.1] * 100 + [0.5] * 100, E, min_bucket_count=32)
    assert 1.50 < s["n_eff"] < 1.54 and not s["passed"]                  # orthogonal-but-flat


def test_check_gradient_gate_fails_closed_on_degenerate_corpus():
    # the enforcement wrapper RAISES on a no-gradient corpus (constant 1.0 -- exactly the measured corpus),
    # and returns the report on a real gradient.
    with pytest.raises(RuntimeError, match="no difficulty gradient|effectively constant"):
        check_gradient_gate([1.0] * 6000, [0.33, 0.66], min_bucket_count=32)
    rep = check_gradient_gate([0.1, 0.5, 0.9] * 2000, [0.33, 0.66], min_bucket_count=32)
    assert rep["passed"] and abs(rep["n_eff"] - 3.0) < 1e-9


def test_gradient_gate_rejects_out_of_range_scalars_and_bad_edges():
    """codex MED 4: finite out-of-range scalars + malformed edges must fail closed (not certify spurious
    resolution where invalid values happen to spread across buckets)."""
    E = [0.33, 0.66]
    assert not difficulty_gradient_report([-1.0, 0.5, 2.0] * 100, E)["passed"]       # out-of-[0,1] scalars
    assert not difficulty_gradient_report([True, False] * 300, E)["passed"]          # bool scalars
    for bad_edges in ([0.33, 1.5], [0.66, 0.33], [0.5, 0.5], [0.0, 0.5], [float("nan"), 0.5]):
        assert not difficulty_gradient_report([0.1, 0.5, 0.9] * 100, bad_edges)["passed"]


def test_gradient_gate_robust_kwarg_previews_raw_grouping():
    """agent bundle (iter-3 P3, T03:56Z): the gate must expose make_difficulty_groups' robust toggle so
    p3_acceptance_check can preview raw-vs-robust grouping on the same corpus. Fixture mirrors the
    backfilled discrimination_strength shape: bulk spread 0.2..0.5 + thin 0.8/1.0 tails — raw min-max
    stretches the scale so the bulk compresses (REFUSE); the [p2,p98] clip recovers the spread (PASS)."""
    tails = [0.2] * 600 + [0.3] * 1000 + [0.4] * 2100 + [0.5] * 2100 + [0.8] * 100 + [1.0] * 100
    E = [0.25, 0.5, 0.75]  # 4 buckets — the DRO default granularity
    robust = difficulty_gradient_report(tails, E, min_bucket_count=32)            # robust is the default
    raw = difficulty_gradient_report(tails, E, min_bucket_count=32, robust=False)
    assert robust["passed"] and robust["n_eff"] > 2.0
    assert not raw["passed"] and raw["n_eff"] < 2.0
    assert difficulty_gradient_report(tails, E, min_bucket_count=32, robust=True) == robust


def test_run_ab_rejects_partial_gate_args():
    """codex MED-HIGH: exactly one of scalars/edges would SILENTLY skip the gradient gate -> reject (both-or-neither)."""
    with pytest.raises(ValueError, match="both or neither"):
        run_ab(lambda a, s: None, lambda c: [], alpha_diff=0.5, allow_poc=True, difficulty_scalars=[0.1, 0.9] * 100)
    with pytest.raises(ValueError, match="both or neither"):
        run_ab(lambda a, s: None, lambda c: [], alpha_diff=0.5, allow_poc=True, bucket_edges=[0.33, 0.66])


def test_run_ab_gradient_gate_refuses_degenerate_before_training(monkeypatch):
    # run_ab fires the gradient gate (when scalars+edges supplied) BEFORE training -- a degenerate corpus
    # (constant 1.0, the measured case) is refused without spending a single train step.
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    trained = []
    with pytest.raises(RuntimeError, match="no difficulty gradient|effectively constant"):
        run_ab(lambda a, s: trained.append((a, s)), lambda c: [], alpha_diff=0.5, allow_poc=True,
               difficulty_scalars=[1.0] * 6000, bucket_edges=[0.33, 0.66], min_bucket_count=32)
    assert trained == []                              # refused BEFORE any training (agent's 70s probe, permanent)


def test_run_ab_rejects_nonpositive_alpha(monkeypatch):
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "1")
    with pytest.raises(ValueError, match="alpha_diff > 0"):
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.0)


def test_run_ab_rejects_nonfinite_and_bool_alpha(monkeypatch):
    # codex MED-2 + LOW-MED-2: NaN/inf slip the `<= 0.0` check (both False); True==1.0 would silently become a
    # treatment. Validate finite + non-bool.
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "1")
    for bad in [float("nan"), float("inf"), True]:
        with pytest.raises(ValueError, match="finite non-negative"):
            run_ab(lambda a, s: a, lambda c: [], alpha_diff=bad)


def test_run_ab_rejects_malformed_seed_pass_e(monkeypatch):
    """Per sp T07:20Z 43rd-pass Pass E gap on phase4_ab_harness: seed parameter
    was the sole remaining boundary-validation gap post 7a78723+3423dd9 (which
    validated all other numeric thresholds — easy_regression_tol +
    hard_gain_threshold + missing_count + total + max_missing_fraction +
    alpha_diff). Pass E paranoia parity: seed must be a concrete non-negative
    int — bool / float / negative / None all rejected at function entry
    rather than silently corrupting paired-arm reproducibility.

    Bool ⊂ int in Python (gotcha): `seed=True` would silently become 1 +
    `seed=False` would silently become 0. Float seed would TypeError downstream
    OR coerce silently. Pass E catches at boundary."""
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "1")
    # bool rejected (bool ⊂ int gotcha)
    with pytest.raises(ValueError, match="must be a non-negative int") as exc_info:
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.5, seed=True)
    assert "bool" in str(exc_info.value), (
        "Error message must name bool type explicitly per Pass E discipline")
    with pytest.raises(ValueError, match="must be a non-negative int"):
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.5, seed=False)
    # float rejected
    with pytest.raises(ValueError, match="must be a non-negative int"):
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.5, seed=1.5)
    # None rejected
    with pytest.raises(ValueError, match="must be a non-negative int"):
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.5, seed=None)
    # negative int rejected (now via the full [0, 2**64-1] range check)
    with pytest.raises(ValueError, match="seed must be in") as exc_info:
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.5, seed=-1)
    assert "torch.manual_seed" in str(exc_info.value), (
        "Error message must reference torch.manual_seed contract for "
        "operator-actionable diagnostic")
    # codex LOW-MED: the full torch domain is [0, 2**64-1] -- enforce the upper bound at the boundary too
    # (an oversized seed otherwise fails downstream with a raw torch overflow).
    with pytest.raises(ValueError, match="seed must be in"):
        run_ab(lambda a, s: a, lambda c: [], alpha_diff=0.5, seed=2**64)          # oversized -> rejected here
    rpt = run_ab(lambda a, s: a, lambda c: [_bucket(0, 0.9)], alpha_diff=0.5,
                 allow_poc=True, seed=2**64 - 1)                                   # max valid torch seed -> ok
    assert rpt["config"]["seed"] == 2**64 - 1


def test_run_ab_config_includes_hard_gain_threshold(monkeypatch):
    """Per sp T04:20Z 25th-pass Pass C MED #1: hard_gain_threshold was surfaced
    at the report top-level (via ab_delta_report) but missing from the `config`
    subkey — schema inconsistency. Operator reading config to reproduce a run
    got easy_regression_tol but not the (possibly-overridden) hard_gain_threshold.

    This pin asserts the resolved hard_gain_threshold is in config — both for
    the default-fallback case (hard_gain_threshold=None → resolves to
    easy_regression_tol) AND the explicit-override case (operator passed
    a distinct value)."""
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "1")
    # Default fallback: hard_gain_threshold=None should resolve to easy_regression_tol
    report = run_ab(lambda a, s: f"ckpt={a}",
                    lambda c: [_bucket(0, 0.9), _bucket(3, 0.5)],
                    alpha_diff=0.5, easy_regression_tol=0.02)
    assert "hard_gain_threshold" in report["config"], (
        "sp Pass C MED #1: config must include hard_gain_threshold for "
        "operator-reproducibility (was top-level only)")
    assert report["config"]["hard_gain_threshold"] == 0.02, (
        "Default-None hard_gain_threshold should resolve to easy_regression_tol "
        "(matches ab_delta_report's fallback contract)")
    # Explicit override: distinct hard_gain_threshold preserved in config
    report = run_ab(lambda a, s: f"ckpt={a}",
                    lambda c: [_bucket(0, 0.9), _bucket(3, 0.5)],
                    alpha_diff=0.5, easy_regression_tol=0.01,
                    hard_gain_threshold=0.05)
    assert report["config"]["hard_gain_threshold"] == 0.05, (
        "Explicit-override hard_gain_threshold must be captured in config")
    assert report["config"]["easy_regression_tol"] == 0.01, (
        "easy_regression_tol preserved in config (regression check)")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
