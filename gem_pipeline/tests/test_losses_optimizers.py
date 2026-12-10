"""Direct unit coverage for the loss/optimizer math core (gem_pipeline/main.py).

The audit found this core had near-zero direct coverage (only 'finite + weights moved'
smoke). These tests pin the actual numerics: masked reductions, the logprob/shift
contract, every preference/RL loss, and the Muon/SOAP optimizers -- including the
overflow and degenerate-group edge cases.
"""
import os, sys, math
import torch
import torch.nn.functional as F
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
from main import (
    masked_sum, masked_mean, cross_entropy_per_token, gather_token_logprobs,
    sequence_logprobs, make_token_groups, SFTGOLoss, DPOLoss, ORPOLoss, GRPOLoss,
    DualClipPPOLoss, MuonOptimizer, SOAPOptimizer, TinyLanguageModel,
    IGNORE_INDEX,
)
from grpo_prompt_contract import canonical_grpo_teacher_correctness_metrics

torch.manual_seed(0)


# ----------------------------- masked reductions -----------------------------
def test_masked_sum_and_mean_use_mask_count():
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    m = torch.tensor([[1, 1, 0, 0]])
    assert masked_sum(v, m, dim=-1).item() == 3.0
    assert masked_mean(v, m, dim=-1).item() == pytest.approx(1.5)   # (1+2)/2, NOT /4


def test_masked_mean_empty_mask_is_zero_not_nan():
    v = torch.randn(2, 5)
    z = masked_mean(v, torch.zeros(2, 5), dim=-1)
    assert torch.isfinite(z).all() and torch.allclose(z, torch.zeros(2))


# ----------------------------- logprob helpers -------------------------------
def test_gather_token_logprobs_matches_log_softmax_and_zeros_ignored():
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[1, 2, 3], [0, 4, IGNORE_INDEX]])
    lp = gather_token_logprobs(logits, labels)
    manual = F.log_softmax(logits, dim=-1)
    assert torch.allclose(lp[0, 0], manual[0, 0, 1])
    assert torch.allclose(lp[1, 1], manual[1, 1, 4])
    assert lp[1, 2].item() == 0.0                                   # ignore_index -> 0
    with pytest.raises(ValueError):
        gather_token_logprobs(logits, labels[:, :2])                # shape guard


def test_sequence_logprobs_sum_avg_and_ignore():
    logits = torch.randn(1, 4, 6)
    labels = torch.tensor([[1, 2, IGNORE_INDEX, 3]])               # 3 real tokens
    lp = gather_token_logprobs(logits, labels)
    assert torch.allclose(sequence_logprobs(logits, labels), lp.sum())
    assert torch.allclose(sequence_logprobs(logits, labels, average=True), lp.sum() / 3)


def test_sequence_logprobs_does_not_shift_internally():
    # Contract: callers must pre-shift. Gathering aligned logits/labels uses position t,
    # not t+1 -- this is what makes the caller-side shift necessary.
    logits = torch.randn(1, 2, 4)
    labels = torch.tensor([[2, 3]])
    expected = F.log_softmax(logits, -1)[0, 0, 2] + F.log_softmax(logits, -1)[0, 1, 3]
    assert torch.allclose(sequence_logprobs(logits, labels), expected)


def test_make_token_groups_buckets_monotonically():
    imp = torch.tensor([[0.0, 0.25, 0.5, 1.0]])
    g = make_token_groups(imp, num_groups=4)
    assert g.tolist() == [[0, 1, 2, 3]]
    masked = make_token_groups(imp, num_groups=4, mask=torch.tensor([[1, 1, 0, 1]]))
    assert masked[0, 2].item() == -1                                # masked -> -1


def test_make_token_groups_avoids_bool_mask_advanced_indexing(monkeypatch):
    """MPS turns bool advanced indexing into nonzero_mps + stream sync."""
    original_getitem = torch.Tensor.__getitem__

    def fail_on_bool_mask(self, key):
        if torch.is_tensor(key) and key.dtype is torch.bool:
            raise AssertionError("bool-mask advanced indexing forces MPS sync")
        return original_getitem(self, key)

    monkeypatch.setattr(torch.Tensor, "__getitem__", fail_on_bool_mask)
    imp = torch.tensor([[0.0, 0.25, 0.5, 1.0]])
    mask = torch.tensor([[1, 1, 0, 1]], dtype=torch.bool)

    grouped = make_token_groups(imp, num_groups=4, mask=mask)

    assert grouped.tolist() == [[0, 1, -1, 3]]


def test_causal_logits_match_masked_logits_on_right_padded_real_tokens():
    model = TinyLanguageModel(
        vocab_size=32, d_model=16, num_heads=4, n_layers=1, seq_len=8)
    model.eval()
    input_ids = torch.tensor([
        [3, 4, 5, 2, 0, 0, 0, 0],
        [6, 7, 2, 0, 0, 0, 0, 0],
    ])
    attention_mask = input_ids.ne(0)

    with torch.no_grad():
        masked = model(input_ids, attention_mask)
        causal = model(input_ids, None)

    real_positions = attention_mask.unsqueeze(-1).expand_as(masked)
    assert torch.allclose(masked[real_positions], causal[real_positions], atol=1e-5)


# ----------------------------- SFT-GO ----------------------------------------
def test_sftgo_alpha_zero_is_plain_ce_and_worst_group_raises_loss():
    logits = torch.randn(1, 6, 10, requires_grad=True)
    labels = torch.randint(0, 10, (1, 6))
    groups = torch.tensor([[0, 0, 0, 1, 1, 1]])
    plain, _ = SFTGOLoss(alpha=0.0)(logits, labels, group_ids=groups)
    ce = cross_entropy_per_token(logits, labels).mean()
    assert torch.allclose(plain, ce, atol=1e-5)
    worst, m = SFTGOLoss(alpha=1.0)(logits, labels, group_ids=groups)
    assert worst.item() >= ce.item() - 1e-5                          # worst group >= mean
    assert m["worst_group_id"] in (0, 1)
    worst.backward()
    assert logits.grad is not None


# ----------------------------- DPO -------------------------------------------
def test_dpo_prefers_higher_chosen_margin():
    # chosen >> rejected vs reference -> high preference accuracy, positive reward margin
    pc, pr = torch.tensor([2.0]), torch.tensor([-2.0])
    rc, rr = torch.tensor([0.0]), torch.tensor([0.0])
    loss, m = DPOLoss(beta=0.1)(pc, pr, rc, rr)
    assert m["preference_accuracy"].item() == 1.0
    assert m["reward_margin"].item() > 0
    # a worse policy (chosen < rejected) yields a larger loss
    loss_bad, _ = DPOLoss(beta=0.1)(pr, pc, rc, rr)
    assert loss_bad.item() > loss.item()


# ----------------------------- ORPO ------------------------------------------
def test_orpo_log_odds_monotonic_and_clamped():
    lo = ORPOLoss(eps=1e-6)
    near_one = lo._log_odds(torch.tensor([-0.01]))    # prob ~0.99 -> large +log-odds
    near_zero = lo._log_odds(torch.tensor([-20.0]))   # prob ~0 -> large -log-odds (clamped, finite)
    assert near_one.item() > near_zero.item()
    assert torch.isfinite(near_one).all() and torch.isfinite(near_zero).all()


def test_orpo_forward_finite_with_sft_term():
    cl = torch.randn(1, 5, 8, requires_grad=True)
    rl = torch.randn(1, 5, 8, requires_grad=True)
    clab = torch.randint(0, 8, (1, 5)); rlab = torch.randint(0, 8, (1, 5))
    loss, m = ORPOLoss(lambda_or=0.1)(cl, clab, rl, rlab)
    assert torch.isfinite(loss).all() and m["sft_loss"].item() > 0
    loss.backward(); assert cl.grad is not None


# ----------------------------- GRPO ------------------------------------------
def test_grpo_advantages_normalized_and_degenerate_group_is_zero_signal():
    loss_fn = GRPOLoss(epsilon=0.2)
    logps = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    loss, m = loss_fn(logps, logps.detach(), rewards)
    assert m["advantage_mean"].abs().item() < 1e-5                  # mean-centered
    assert m["advantage_std"].item() == pytest.approx(1.0, abs=1e-3)
    # all-equal rewards -> zero advantages -> zero loss (no spurious signal)
    flat, mf = loss_fn(logps, logps.detach(), torch.tensor([[2.0, 2.0, 2.0, 2.0]]))
    assert flat.item() == pytest.approx(0.0, abs=1e-6)
    assert mf["advantage_std"].item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("rewards", [
    [1.0, 2.0],
    [3.0, 3.0, 3.0, 3.0],
    [
        -1.0 + math.exp(-140 / 5.0),
        -1.0 + math.exp(-86 / 5.0),
        -1.0 + math.exp(-85 / 5.0),
    ],
])
def test_grpo_canonical_reward_metrics_match_cpu_float32_loss(rewards):
    rewards_tensor = torch.tensor([rewards], dtype=torch.float32)
    logps = torch.zeros_like(rewards_tensor)

    _loss, actual = GRPOLoss(epsilon=0.2)(
        logps, logps.detach(), rewards_tensor)
    replayed = canonical_grpo_teacher_correctness_metrics(rewards)

    assert {key: float(value) for key, value in actual.items()} == replayed


def test_grpo_loss_rejects_malformed_epsilon_beta():
    # codex MED: epsilon (finite positive) + beta (finite non-negative) -- NaN/inf/bool/<=0 corrupt the clipped
    # surrogate / KL term.
    for bad in [float("nan"), float("inf"), 0.0, -0.1, True]:
        with pytest.raises(ValueError, match="epsilon must be a finite positive"):
            GRPOLoss(epsilon=bad)
    for bad in [float("nan"), float("inf"), -0.1, True]:
        with pytest.raises(ValueError, match="beta must be a finite non-negative"):
            GRPOLoss(epsilon=0.2, beta=bad)
    for bad in [float("nan"), float("inf"), 0.0, -0.1, True]:                  # eps = the group_std floor
        with pytest.raises(ValueError, match="eps must be a finite positive"):
            GRPOLoss(epsilon=0.2, eps=bad)


def test_preference_losses_reject_non_finite_hyperparameters():
    # codex 10-pass: the SIBLING loss constructors must reject non-finite/bool hyperparameters like GRPOLoss --
    # bare `<= 0` / `< 0` let NaN/inf/bool through.
    for bad in [float("nan"), float("inf"), 0.0, -0.1, True]:
        with pytest.raises(ValueError, match="DPOLoss: beta must be a finite positive"):
            DPOLoss(beta=bad)
    for bad in [float("nan"), float("inf"), 0.5, -0.1, True]:                  # incl. bool (False->0.0 pre-fix)
        with pytest.raises(ValueError, match="label_smoothing must be a non-bool number"):
            DPOLoss(label_smoothing=bad)
    for bad in [float("nan"), float("inf"), -0.1, True]:
        with pytest.raises(ValueError, match="lambda_or must be a finite non-negative"):
            ORPOLoss(lambda_or=bad)
    for bad in [float("nan"), float("inf"), 0.0, -1.0, 0.5, 1.0, True]:           # incl. >=0.5 clamp-domain invariant
        with pytest.raises(ValueError, match=r"ORPOLoss: eps must be a finite number in \(0, 0\.5\)"):
            ORPOLoss(eps=bad)
    for bad in [float("nan"), float("inf"), 0.0, -0.1, True]:
        with pytest.raises(ValueError, match="DualClipPPOLoss: epsilon must be a finite positive"):
            DualClipPPOLoss(epsilon=bad)
    for bad in [float("nan"), float("inf"), 1.0, 0.5, True]:                   # c must be strictly > 1
        with pytest.raises(ValueError, match="c must be a finite number strictly greater than 1"):
            DualClipPPOLoss(c=bad)


def test_grpo_loss_rejects_non_finite_rewards():
    # codex MED-HIGH: a non-finite reward -> NaN group mean/std -> NaN advantages -> corrupt gradient through the
    # whole policy. Reject before advantage normalization.
    loss_fn = GRPOLoss(epsilon=0.2)
    logps = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    for bad in [float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="non-finite values"):
            loss_fn(logps, logps.detach(), torch.tensor([[1.0, 2.0, bad, 4.0]]))


def test_grpo_ratio_does_not_overflow_to_nan():
    # A large logprob gap must NOT produce inf/NaN (the clamp fix).
    loss_fn = GRPOLoss(epsilon=0.2)
    logps = torch.tensor([[50.0, -50.0, 0.0, 1.0]], requires_grad=True)
    old = torch.zeros_like(logps).detach()
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    loss, _ = loss_fn(logps, old, rewards)
    assert torch.isfinite(loss).all()
    loss.backward(); assert torch.isfinite(logps.grad).all()


def test_grpo_ref_kl_penalty_applies_and_is_finite():
    loss_fn = GRPOLoss(epsilon=0.2, beta=0.5)
    logps = torch.tensor([[-1.0, -2.0, -3.0, -0.5]])
    ref = torch.tensor([[40.0, -40.0, 0.0, 0.0]])                  # large gap -> exp guard
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    loss, m = loss_fn(logps, logps.detach(), rewards, ref_logprobs=ref)
    assert torch.isfinite(loss).all() and "approx_kl" in m


# ----------------------------- Dual-Clip PPO ---------------------------------
def test_dualclip_floors_negative_advantages_and_is_overflow_safe():
    loss_fn = DualClipPPOLoss(epsilon=0.2, c=3.0)
    logps = torch.tensor([[0.0, 0.0]])
    old = torch.tensor([[0.0, 0.0]])
    adv = torch.tensor([[1.0, -1.0]])
    loss, m = loss_fn(logps, old, adv)
    assert torch.isfinite(loss).all()
    # overflow safety
    big, _ = loss_fn(torch.tensor([[60.0, -60.0]]), old, adv)
    assert torch.isfinite(big).all()


# ----------------------------- Muon ------------------------------------------
def test_newton_schulz_equalizes_singular_value_spectrum():
    # Muon's quintic (coeffs sum p(1)=0.701) is a SEMI-orthogonalizer: it equalizes the
    # singular values into a tight band (a near-scaled-orthonormal update direction),
    # not exactly 1. The guarantee that matters for the optimizer is an equalized, finite
    # spectrum so a few dominant directions can't dominate the update. (Seed in-test so the
    # input conditioning is independent of suite ordering.)
    torch.manual_seed(0)
    x = torch.randn(4, 6)
    in_cond = (lambda s: (s.max() / s.min()).item())(torch.linalg.svdvals(x))
    o = MuonOptimizer._newton_schulz_orthogonalize(x, steps=10)
    sv = torch.linalg.svdvals(o)
    out_cond = (sv.max() / sv.min()).item()
    assert torch.isfinite(o).all()
    # NS collapses the condition number into a tight band (~1.6) that oscillates with
    # step count; it never blows up and always improves on the input spectrum.
    assert out_cond < in_cond and out_cond < 2.0                     # spectrum equalized vs input
    assert torch.allclose(MuonOptimizer._newton_schulz_orthogonalize(torch.zeros(3, 3)),
                          torch.zeros(3, 3))                          # zero -> zero
    with pytest.raises(ValueError):
        MuonOptimizer._newton_schulz_orthogonalize(torch.randn(5))    # non-2D


def test_muon_updates_2d_params_only():
    w2d = torch.nn.Parameter(torch.randn(4, 4))
    w1d = torch.nn.Parameter(torch.randn(4))
    opt = MuonOptimizer([w2d, w1d], lr=0.1)
    (w2d.sum() + w1d.sum()).backward()
    before2d, before1d = w2d.detach().clone(), w1d.detach().clone()
    opt.step()
    assert not torch.allclose(w2d.detach(), before2d)                # 2D updated
    assert torch.allclose(w1d.detach(), before1d)                    # 1D skipped by Muon


# ----------------------------- SOAP ------------------------------------------
def test_soap_step_updates_2d_and_1d_params_and_builds_state():
    w2d = torch.nn.Parameter(torch.randn(4, 5))
    w1d = torch.nn.Parameter(torch.randn(6))
    opt = SOAPOptimizer([w2d, w1d], lr=1e-2, precondition_freq=2)
    for _ in range(3):                                               # exercise refresh cadence
        opt.zero_grad()
        (w2d.pow(2).sum() + w1d.pow(2).sum()).backward()
        opt.step()
    assert torch.isfinite(w2d).all() and torch.isfinite(w1d).all()
    st = opt.state[w2d]
    assert "q_left" in st and "left_preconditioner" in st            # preconditioned path
    assert "adam_exp_avg" in opt.state[w1d]                          # 1D -> adam fallback


def test_soap_eigh_failure_falls_back_to_identity(monkeypatch):
    import main as gem
    monkeypatch.setattr(gem.torch.linalg, "eigh",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no converge")))
    w = torch.nn.Parameter(torch.randn(3, 3))
    opt = SOAPOptimizer([w], lr=1e-2, precondition_freq=1)
    opt.zero_grad(); w.pow(2).sum().backward()
    opt.step()                                                       # must NOT raise
    assert torch.isfinite(w).all()


# --------------- Pass-30/31/32 fail-soft visibility + contract ---------------
def test_orpo_rejects_unshifted_inputs():
    """Pass-30 MED-1: a time-dim mismatch (forgot to trim one side of the
    pre-shift) must raise the PRE-SHIFTED contract error, not silently train."""
    logits = torch.randn(1, 5, 8)          # full length T=5 (not trimmed)
    labels = torch.randint(0, 8, (1, 4))   # shifted to T-1=4
    rlogits = torch.randn(1, 4, 8); rlabels = torch.randint(0, 8, (1, 4))
    with pytest.raises(ValueError, match="PRE-SHIFTED"):
        ORPOLoss(lambda_or=0.1)(logits, labels, rlogits, rlabels)


def test_orpo_accepts_pre_shifted_inputs():
    """Matched time dims (properly pre-shifted) must pass the new contract check."""
    full_logits = torch.randn(1, 5, 8); full_labels = torch.randint(0, 8, (1, 5))
    cl, clab = full_logits[:, :-1, :], full_labels[:, 1:]   # canonical pre-shift
    rl, rlab = torch.randn(1, 4, 8), torch.randint(0, 8, (1, 4))
    loss, _ = ORPOLoss(lambda_or=0.1)(cl, clab, rl, rlab)
    assert torch.isfinite(loss).all()


def test_soap_eigh_failure_increments_count_and_warns_once(monkeypatch, caplog):
    """Pass-31 MED-1: eigh-fail fallback stays soft but is now observable -- it
    increments a per-param counter and warns exactly once (no spam)."""
    import main as gem
    monkeypatch.setattr(gem.torch.linalg, "eigh",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no converge")))
    w = torch.nn.Parameter(torch.randn(3, 3))
    opt = SOAPOptimizer([w], lr=1e-2, precondition_freq=1)   # refresh every step
    with caplog.at_level("WARNING", logger="main"):
        for _ in range(3):
            opt.zero_grad(); w.pow(2).sum().backward(); opt.step()
    state = opt.state[w]
    assert state["eigh_fail_count"] >= 2                      # counted every failure
    assert state.get("eigh_fail_warned") is True
    assert sum("eigh failed to converge" in r.message for r in caplog.records) == 1


def test_doxastele_mask_warns_when_row0_decode_fails(caplog):
    """Pass-32 MED-LOW: a systematic decode failure (row 0 raises) must smoke-warn
    that doxastele masking is a no-op, while staying fail-soft (no exception)."""
    from main import create_doxastele_mask

    class _BrokenTokenizer:
        def decode(self, ids):
            raise RuntimeError("decode is broken")

    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    with caplog.at_level("WARNING", logger="main"):
        mask = create_doxastele_mask(ids, _BrokenTokenizer())
    assert mask.shape == ids.shape and not mask.any()         # no-op mask, no crash
    assert sum("doxastele up-weighting is disabled" in r.message for r in caplog.records) == 1


def test_soap_second_moment_stays_nonnegative_across_refresh():
    """c-strict optimizer audit MED-1 correctness pin: the SOAP element-wise second moment
    (soap_exp_avg_sq) must stay >= 0 across an eigenbasis refresh. Before the fix, line-880's matrix
    similarity transform rotated this per-coordinate variance and produced NEGATIVE entries (masked by a
    clamp(min=0) into outsized post-refresh steps). precondition_freq=2 forces a basis change within 4 steps."""
    import torch
    torch.manual_seed(0)
    from main import SOAPOptimizer
    w = torch.nn.Parameter(torch.randn(8, 8))
    opt = SOAPOptimizer([w], precondition_freq=2)
    for _ in range(4):
        opt.zero_grad()
        w.pow(2).sum().backward()
        opt.step()
    v = opt.state[w]["soap_exp_avg_sq"]
    assert (v >= 0).all(), f"second moment went negative (MED-1 regressed): min={float(v.min())}"
    assert torch.isfinite(w).all()
