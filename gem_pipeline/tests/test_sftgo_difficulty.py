"""iter-3 axis-C Phase 2a (lead lane): SFTGOLoss worst-DIFFICULTY-group DRO term + make_difficulty_groups.

Data-independent TDD against SYNTHETIC difficulty tensors (no stamped corpus needed) -- pins the three
spec.md §3.1 invariants for the I-7-revised separate-DRO-term composition:
  (a) alpha_diff=0 (default) is byte-identical to pre-axis-C SFTGOLoss -- the safe-default / no-op proof,
  (b) make_difficulty_groups bins per-SAMPLE difficulty monotonically (sample-level analog of
      make_token_groups, which bins per-POSITION importance),
  (c) alpha_diff>0 adds the worst-difficulty-group DRO emphasis (worst group's mean >= per-sample mean).

Difficulty is a SECOND, orthogonal DRO axis (over samples), a SEPARATE additive term -- not a joint
product with the token-position axis (joint optimizes worst-of-worst = outlier-chasing).
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import SFTGOLoss, make_difficulty_groups, cross_entropy_per_token


def test_make_difficulty_groups_buckets_monotonically():
    diff = torch.tensor([0.0, 0.33, 0.66, 1.0])
    g = make_difficulty_groups(diff, num_groups=4)
    assert g.tolist() == [0, 1, 2, 3]                       # min -> 0, max -> last bucket
    assert bool((g[1:] >= g[:-1]).all())                    # monotonic non-decreasing
    # all-equal difficulty -> all land in group 0 (no spurious spread from the 1e-8 guard)
    assert make_difficulty_groups(torch.tensor([0.5, 0.5, 0.5]), num_groups=4).tolist() == [0, 0, 0]


def test_make_difficulty_groups_boundary_values_land_in_upper_bucket():
    """Boundary-determinism +eps (Owner call 2026-07-03; hash-out sp/agent/c-models concur). A value sitting
    EXACTLY on a k-th bucket edge must deterministically land in the UPPER bucket k (the value-scaling design),
    not float32-flooring DOWN to k-1. Fixes the disc_strength 2.42 artifact -> 3.294 count-aligned, and removes
    the CPU-vs-GPU gate/consumer split. Uses a raw (non-robust) range [0,1] so scaled==value hits exact edges."""
    # 4 groups over [0,1] (0.0/1.0 anchor the range) -> interior edges 0.25/0.5/0.75 scale to *4 = 1/2/3,
    # exactly on floor() edges. Post-eps they land in the UPPER bucket (1/2/3), not floored down to 0/1/2.
    vals = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    g = make_difficulty_groups(vals, num_groups=4, robust=False)
    assert g.tolist() == [0, 1, 2, 3, 3], f"boundary values must floor UP to the intended bucket, got {g.tolist()}"
    # disc_strength shape (exact 0.1*count scalars) -> count-aligned buckets post-eps
    import collections
    counts = {1: 1, 2: 600, 3: 1047, 4: 2148, 5: 2078, 6: 19, 7: 12, 8: 54, 9: 11, 10: 30}
    scal = torch.tensor([c / 10.0 for c, n in counts.items() for _ in range(n)], dtype=torch.float)
    grp = make_difficulty_groups(scal, num_groups=4, robust=True)
    pops = collections.Counter(int(x) for x in grp.tolist())
    n = len(scal); neff = 1.0 / sum((c / n) ** 2 for c in pops.values())
    assert 3.25 < neff < 3.35, f"disc_strength post-eps N_eff must be ~3.294 (count-aligned), got {neff:.4f}"


def test_make_difficulty_groups_robust_to_outlier_tails():
    # sp (track iter_3_c_corpus_diversity P3): raw min-max is OUTLIER-SENSITIVE -- a concentrated-with-tails
    # distribution compresses the bulk into few bins -> N_eff collapses even with real spread. robust=True clips
    # [p2,p98] before scaling, recovering the bulk; a ~no-op on clean/uniform data (latent DRO-quality bug fix).
    import collections
    def neff(g, k=4):
        n = len(g); p = collections.Counter(int(x) for x in g.tolist())
        s = sum((c / n) ** 2 for c in p.values()); return 1.0 / s if s else 0.0
    torch.manual_seed(0)
    bulk = torch.rand(5800) * 0.20 + 0.40                          # tight bulk in [0.40, 0.60]
    d = torch.cat([bulk, torch.zeros(100), torch.ones(100)])       # + extreme outlier tails
    assert neff(make_difficulty_groups(d, 4, robust=False)) < 2.5  # raw: bulk compressed (~2.1)
    assert neff(make_difficulty_groups(d, 4, robust=True)) > 3.5   # robust: bulk recovered (~4.0)
    # robust must NOT hurt a clean uniform distribution (no-op when there are no tails)
    u = torch.rand(2000)
    raw_u = neff(make_difficulty_groups(u, 4, robust=False))
    rob_u = neff(make_difficulty_groups(u, 4, robust=True))
    assert abs(raw_u - rob_u) < 0.3


def test_alpha_diff_zero_is_byte_identical_to_pre_axisC():
    torch.manual_seed(0)
    logits = torch.randn(4, 6, 10)
    labels = torch.randint(0, 10, (4, 6))
    tok_imp = torch.linspace(0.0, 1.0, 6).repeat(4, 1)
    difficulty = torch.tensor([0.1, 0.4, 0.7, 0.95])
    # default alpha_diff=0: passing group_importance must NOT change the loss vs not passing it.
    loss_without, _ = SFTGOLoss(alpha=0.5, num_groups=4)(logits, labels, token_importance=tok_imp)
    loss_with_arg, m = SFTGOLoss(alpha=0.5, num_groups=4)(
        logits, labels, token_importance=tok_imp, group_importance=difficulty)
    assert torch.allclose(loss_without, loss_with_arg)      # alpha_diff=0 -> difficulty is a strict no-op
    assert m["worst_difficulty_group_id"] == -1             # term inactive


def test_alpha_diff_positive_adds_worst_difficulty_group_emphasis():
    torch.manual_seed(1)
    logits = torch.randn(4, 6, 10, requires_grad=True)
    labels = torch.randint(0, 10, (4, 6))
    difficulty = torch.tensor([0.05, 0.35, 0.7, 0.98])      # 4 distinct buckets -> one sample each
    off, _ = SFTGOLoss(alpha=0.5, num_groups=4, alpha_diff=0.0)(
        logits, labels, group_importance=difficulty)
    on, m = SFTGOLoss(alpha=0.5, num_groups=4, alpha_diff=0.5)(
        logits, labels, group_importance=difficulty)
    assert on.item() > off.item()                           # difficulty-DRO term adds positive emphasis
    # worst-group semantics: the worst difficulty group's loss >= the overall per-sample mean
    per_sample = torch.stack(
        [cross_entropy_per_token(logits[i:i + 1], labels[i:i + 1]).mean() for i in range(4)])
    assert m["worst_difficulty_group_loss"].item() >= per_sample.mean().item() - 1e-5
    assert m["worst_difficulty_group_id"] in (0, 1, 2, 3)
    on.backward()
    assert logits.grad is not None                          # differentiable end-to-end


def test_sftgo_loss_can_skip_metric_scalar_sync_on_accelerators():
    logits = torch.empty((2, 3, 8), device="meta")
    labels = torch.empty((2, 3), dtype=torch.long, device="meta")
    attention_mask = torch.empty((2, 3), dtype=torch.bool, device="meta")
    doxastele_mask = torch.empty((2, 3), dtype=torch.bool, device="meta")

    loss, metrics = SFTGOLoss(sync_metrics=False)(
        logits, labels, attention_mask=attention_mask,
        doxastele_mask=doxastele_mask)

    assert loss.device.type == "meta"
    assert metrics["worst_group_id"] is None
    assert metrics["num_active_groups"] is None
    assert metrics["group_counts"].device.type == "meta"
    assert metrics["group_loss_sums"].device.type == "meta"
    assert metrics["worst_group_selector"].device.type == "meta"


def test_sftgo_exposes_detached_group_telemetry_without_scalar_sync():
    logits = torch.tensor(
        [[[4.0, 0.0], [4.0, 0.0], [4.0, 0.0], [4.0, 0.0]]],
        requires_grad=True,
    )
    labels = torch.tensor([[0, 0, 1, 1]])
    groups = torch.tensor([[0, 0, 3, 3]])

    loss, metrics = SFTGOLoss(num_groups=4, sync_metrics=False)(
        logits,
        labels,
        group_ids=groups,
    )

    assert metrics["worst_group_id"] is None
    assert metrics["num_active_groups"] is None
    assert metrics["group_counts"].tolist() == [2.0, 0.0, 0.0, 2.0]
    assert metrics["group_loss_sums"].shape == (4,)
    assert metrics["worst_group_selector"].tolist() == [0.0, 0.0, 0.0, 1.0]
    for key in ("group_counts", "group_loss_sums", "worst_group_selector"):
        assert metrics[key].requires_grad is False
    loss.backward()
    assert logits.grad is not None


def test_alpha_diff_loss_can_skip_scalar_sync_on_accelerators():
    logits = torch.empty((4, 3, 8), device="meta")
    labels = torch.empty((4, 3), dtype=torch.long, device="meta")
    difficulty = torch.empty((4,), device="meta")

    loss, metrics = SFTGOLoss(alpha_diff=0.5, sync_metrics=False)(
        logits, labels, group_importance=difficulty)

    assert loss.device.type == "meta"
    assert metrics["worst_difficulty_group_id"] is None


def test_alpha_diff_negative_rejected():
    with pytest.raises(ValueError):
        SFTGOLoss(alpha=0.5, alpha_diff=-0.1)


def test_doxastele_alpha_out_of_range_rejected():
    # sp Pass E #3 + codex residual: doxastele_alpha is a [0,1] belief-blend weight ((1-da)*ce + da*dox);
    # NaN/inf/out-of-range -> NaN loss; bool/non-numeric -> silent 1.0 / raw TypeError. All -> clean ValueError.
    for bad in [float("nan"), float("inf"), 1.5, -0.1, True, "0.5", None]:
        with pytest.raises(ValueError, match="doxastele_alpha must be a finite number"):
            SFTGOLoss(alpha=0.5, doxastele_alpha=bad)


def test_alpha_blend_weight_rejects_bool_and_nonnumeric():
    # codex residual: alpha shares the [0,1] blend-weight validator now -> bool/non-numeric rejected cleanly
    # (was `not 0.0 <= alpha <= 1.0`, which accepted True==1.0 and raw-TypeError'd on non-numeric).
    for bad in [float("nan"), float("inf"), 1.5, -0.1, True, "x", None]:
        with pytest.raises(ValueError, match="alpha must be a finite number"):
            SFTGOLoss(alpha=bad)


def test_num_groups_must_be_positive_int():
    # codex: num_groups <1 silently disables the GO term; bool/float -> raw TypeError in range(num_groups).
    for bad in [0, -1, True, 2.0, "x"]:
        with pytest.raises(ValueError, match="num_groups must be a positive int"):
            SFTGOLoss(alpha=0.5, num_groups=bad)


def test_num_groups_three_remains_supported_by_generic_loss():
    torch.manual_seed(2)
    logits = torch.randn(2, 4, 7, requires_grad=True)
    labels = torch.randint(0, 7, (2, 4))

    loss, metrics = SFTGOLoss(num_groups=3, sync_metrics=False)(
        logits, labels)

    assert torch.isfinite(loss)
    assert metrics["group_counts"].shape == (3,)
    assert metrics["group_loss_sums"].shape == (3,)
    assert metrics["worst_group_selector"].shape == (3,)
    loss.backward()
    assert logits.grad is not None


def test_group_importance_boundary_validation():
    # sp Pass E #4 + codex residual: non-finite -> NaN corruption; out-of-range [0,1] -> min-max-distorted
    # bucketing; wrong-shape -> raw IndexError. All -> a clean boundary ValueError.
    logits = torch.randn(4, 6, 10)
    labels = torch.randint(0, 10, (4, 6))
    loss = SFTGOLoss(alpha=0.5, num_groups=4, alpha_diff=0.5)
    for bad in [torch.tensor([0.05, float("nan"), 0.7, 0.98]),      # non-finite
                torch.tensor([0.05, float("inf"), 0.7, 0.98]),
                torch.tensor([-1.0, 0.35, 0.7, 0.98]),              # out-of-range low
                torch.tensor([0.05, 0.35, 0.7, 2.0])]:              # out-of-range high
        with pytest.raises(ValueError, match="finite in"):
            loss(logits, labels, group_importance=bad)
    for bad in [torch.tensor([0.1, 0.2, 0.3]),                      # shape [3] != batch 4
                torch.tensor([[0.1], [0.2], [0.3], [0.4]])]:        # 2-D, not [batch]
        with pytest.raises(ValueError, match="1-D per-sample"):
            loss(logits, labels, group_importance=bad)
    for bad in [torch.tensor([True, False, True, False]),          # bool dtype (True/False pass finite+[0,1])
                torch.tensor([0, 1, 0, 1])]:                       # int dtype -- both violate the float contract
        with pytest.raises(ValueError, match="floating-point difficulty tensor"):
            loss(logits, labels, group_importance=bad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("groups", ["none", "inferred", "explicit"])
@pytest.mark.parametrize("alpha_diff", [0.0, 0.4])
@pytest.mark.parametrize("sync_metrics", [False, True])
def test_token_loss_reduction_preserves_loss_metrics_and_replay_gradients(
        dtype, groups, alpha_diff, sync_metrics):
    generator = torch.Generator().manual_seed(113)
    logits = torch.randn(4, 5, 7, generator=generator, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, 7, (4, 5), generator=generator)
    labels[0, 3:] = -100
    labels[2] = -100
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[1, 0] = False
    importance = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    kwargs = {
        "attention_mask": mask,
        "doxastele_mask": importance.remainder(3).eq(0),
        "group_importance": torch.tensor([0.05, 0.35, 0.7, 0.98]),
    }
    if groups == "inferred":
        kwargs["token_importance"] = importance
    elif groups == "explicit":
        kwargs["group_ids"] = importance.long().remainder(4)
    criterion = SFTGOLoss(alpha=0.6, alpha_diff=alpha_diff, sync_metrics=sync_metrics)
    reference, expected_metrics = criterion(logits, labels, **kwargs)
    expected_gradient, = torch.autograd.grad(reference, logits)

    token_losses = cross_entropy_per_token(logits.detach(), labels).requires_grad_()
    reduced, metrics = criterion.from_token_losses(token_losses, labels, **kwargs)
    torch.testing.assert_close(reduced, reference, rtol=0, atol=0)
    for key, expected in expected_metrics.items():
        actual = metrics[key]
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert not actual.requires_grad
        else:
            assert actual == expected
    coefficients, = torch.autograd.grad(reduced, token_losses)
    assert torch.count_nonzero(coefficients[~(mask & labels.ne(-100))]) == 0
    replay = logits.detach().clone().requires_grad_()
    # Recompute one microbatch at a time with full-window loss coefficients.
    for index in range(4):
        row_loss = cross_entropy_per_token(replay[index:index + 1], labels[index:index + 1])
        (row_loss * coefficients[index:index + 1]).sum().backward()
    torch.testing.assert_close(replay.grad, expected_gradient, rtol=0, atol=0)


def test_token_loss_reduction_full_window_is_not_average_of_microbatch_objectives():
    values = torch.tensor([[10.0, 0.0], [0.0, 6.0]], requires_grad=True)
    labels = torch.zeros((2, 2), dtype=torch.long)
    groups = torch.tensor([[0, 1], [0, 1]])
    criterion = SFTGOLoss(alpha=1.0, num_groups=2)
    full, _ = criterion.from_token_losses(values, labels, group_ids=groups)
    micro = sum(criterion.from_token_losses(values[i:i + 1], labels[i:i + 1],
                                           group_ids=groups[i:i + 1])[0]
                for i in range(2)) / 2
    assert full.item() == 5.0
    assert micro.item() == 8.0
    gradient, = torch.autograd.grad(full, values)
    torch.testing.assert_close(gradient, torch.tensor([[0.5, 0.0], [0.5, 0.0]]))


@pytest.mark.parametrize("values", [torch.ones(2, 3, dtype=torch.long),
                                   torch.ones(2, 3, dtype=torch.bool),
                                   torch.ones(2, 3, dtype=torch.complex64),
                                   torch.ones(2, 1), torch.ones(2, 3, 1)])
def test_token_loss_reduction_rejects_wrong_shape_or_dtype(values):
    with pytest.raises(ValueError, match="token_losses"):
        SFTGOLoss().from_token_losses(values, torch.zeros(2, 3, dtype=torch.long))


def test_token_loss_reduction_zero_targets_and_ties_preserve_existing_selection():
    criterion = SFTGOLoss(alpha=0.7, num_groups=2)
    values = torch.ones(2, 3, requires_grad=True)
    labels = torch.full((2, 3), -100, dtype=torch.long)
    loss, metrics = criterion.from_token_losses(values, labels)
    assert loss.item() == 0.0
    assert metrics["worst_group_id"] == -1
    assert torch.count_nonzero(torch.autograd.grad(loss, values)[0]) == 0
    groups = torch.tensor([[0, 1, 0], [1, 0, 1]])
    _, metrics = criterion.from_token_losses(values, labels.fill_(0), group_ids=groups)
    assert metrics["worst_group_id"] == 0


def test_token_loss_reduction_retains_no_sync_meta_path():
    values = torch.empty(2, 3, device="meta", requires_grad=True)
    labels = torch.empty(2, 3, dtype=torch.long, device="meta")
    loss, metrics = SFTGOLoss(sync_metrics=False).from_token_losses(values, labels)
    assert loss.device.type == "meta"
    assert metrics["worst_group_id"] is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("microbatch_size", [1, 2, 4])
@pytest.mark.parametrize("groups", ["none", "inferred", "explicit"])
def test_window_replay_matches_stochastic_reference(dtype, microbatch_size, groups):
    from sftgo_window import backward_sftgo_window

    generator = torch.Generator().manual_seed(181)
    parameter = torch.randn(5, 4, 7, generator=generator, dtype=dtype, requires_grad=True)
    reference = parameter.detach().clone().requires_grad_()
    labels = torch.randint(0, 7, (5, 4), generator=generator)
    labels[0, 2:] = -100
    labels[2] = -100
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[1, 0] = False
    importance = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    kwargs = {"attention_mask": mask, "doxastele_mask": importance.remainder(3).eq(0),
              "group_importance": torch.tensor([0.05, 0.35, 0.7, 0.98, 0.5])}
    if groups == "inferred":
        kwargs["token_importance"] = importance
    elif groups == "explicit":
        kwargs["group_ids"] = importance.long().remainder(4)
    criterion = SFTGOLoss(alpha=0.6, alpha_diff=0.4, sync_metrics=False)

    def compute(value, start, stop):
        logits = torch.nn.functional.dropout(value[start:stop], p=0.3, training=True)
        return cross_entropy_per_token(logits, labels[start:stop])

    with torch.random.fork_rng(devices=[], device_type="cpu"):
        start_rng = torch.get_rng_state()
        losses = torch.cat([compute(reference, start, min(start + microbatch_size, 5))
                            for start in range(0, 5, microbatch_size)])
        expected_loss, expected_metrics = criterion.from_token_losses(losses, labels, **kwargs)
        expected_loss.backward()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(start_rng)
        result = backward_sftgo_window(criterion, labels,
            lambda start, stop: compute(parameter, start, stop), lambda loss: loss.backward(),
            microbatch_size=microbatch_size, **kwargs)
        assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)
    torch.testing.assert_close(result.loss, expected_loss, rtol=0, atol=0)
    assert not result.loss.requires_grad
    assert result.rows == 5 and result.supervised_tokens == int((mask & labels.ne(-100)).sum())
    assert result.backward_calls == (5 + microbatch_size - 1) // microbatch_size
    for key, expected in expected_metrics.items():
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(result.metrics[key], expected, rtol=0, atol=0)
        else:
            assert result.metrics[key] == expected


@pytest.mark.parametrize("autocast", [False, True])
def test_window_replay_composes_with_stochastic_dense_checkpointing(monkeypatch, autocast):
    import copy
    import types
    from main import TinyLanguageModel, _LlamaBlock
    from sftgo_window import backward_sftgo_window

    reference = TinyLanguageModel(vocab_size=17, d_model=16, num_heads=2, n_layers=1,
                                 d_ff=32, activation_checkpointing=True)
    def stochastic_forward(self, hidden, cos, sin, **kwargs):
        hidden = torch.nn.functional.dropout(hidden, p=0.25, training=True)
        return _LlamaBlock.forward(self, hidden, cos, sin, **kwargs)
    for block in reference.blocks:
        monkeypatch.setattr(block, "forward", types.MethodType(stochastic_forward, block))
    actual = copy.deepcopy(reference)
    inputs = torch.arange(4 * 7).reshape(4, 7).remainder(16) + 1
    labels = inputs[:, 1:].clone()
    labels[:, :2] = -100
    criterion = SFTGOLoss(alpha=0.7)
    def compute(model, start, stop):
        return cross_entropy_per_token(model(inputs[start:stop])[:, :-1], labels[start:stop])
    with torch.random.fork_rng(devices=[], device_type="cpu"):
        start_rng = torch.get_rng_state()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast, cache_enabled=False):
            losses = torch.cat([compute(reference, i, i + 1) for i in range(4)])
            expected, _ = criterion.from_token_losses(losses, labels)
        expected.backward()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(start_rng)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            result = backward_sftgo_window(criterion, labels,
                lambda start, stop: compute(actual, start, stop), lambda loss: loss.backward())
        assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(result.loss, expected, rtol=0, atol=0)
    for left, right in zip(reference.parameters(), actual.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize("kind", ["zero_rows", "ignored_labels", "masked_labels"])
def test_window_replay_empty_supervision_does_not_forward_or_backward(kind):
    from sftgo_window import backward_sftgo_window
    labels = torch.zeros((0 if kind == "zero_rows" else 2, 3), dtype=torch.long)
    mask = torch.ones_like(labels, dtype=torch.bool)
    if kind == "ignored_labels":
        labels.fill_(-100)
    if kind == "masked_labels":
        mask.fill_(False)
    def forbidden(*args):
        pytest.fail("empty window must not execute model or backward")
    before = torch.get_rng_state()
    result = backward_sftgo_window(SFTGOLoss(), labels, forbidden, forbidden, attention_mask=mask)
    assert result.loss is None and result.metrics == {}
    assert result.backward_calls == result.supervised_tokens == 0
    assert result.rows == labels.shape[0]
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("fault", ["measure", "replay_first", "replay_second", "backward"])
def test_window_replay_failures_restore_rng_and_require_discard(fault):
    from sftgo_window import backward_sftgo_window
    parameter = torch.nn.Parameter(torch.ones(3, 2))
    labels = torch.zeros(3, 2, dtype=torch.long)
    calls, backwards = [], []
    def compute(start, stop):
        calls.append(start)
        loss = parameter[start:stop].square() * (torch.rand(stop-start, 2) + 1.0)
        if fault == "measure" and len(calls) == 2:
            raise RuntimeError("injected measurement failure")
        if ((fault == "replay_first" and len(calls) == 4)
                or (fault == "replay_second" and len(calls) == 5)):
            loss = loss + 0.25
        return loss
    def backward(loss):
        backwards.append(True)
        loss.backward()
        if fault == "backward":
            raise RuntimeError("injected backward failure")
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError) as caught:
        backward_sftgo_window(SFTGOLoss(), labels, compute, backward)
    assert torch.equal(before, torch.get_rng_state())
    assert any("discard" in note.lower() for note in caught.value.__notes__)
    expected_backwards = 0 if fault in ("measure", "replay_first") else 1
    assert len(backwards) == expected_backwards
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)
    if expected_backwards:
        assert parameter.grad is not None  # caller must discard this incomplete accumulation


@pytest.mark.parametrize("kind", ["nonfinite", "negative", "bf16", "shape", "replay_detached"])
def test_window_replay_rejects_invalid_token_losses_before_backward(kind):
    from sftgo_window import backward_sftgo_window
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    labels = torch.zeros(2, 3, dtype=torch.long)
    calls = []
    def compute(start, stop):
        loss = parameter[start:stop].square()
        if kind == "nonfinite":
            loss = loss * float("nan")
        elif kind == "negative":
            loss = -loss
        elif kind == "bf16":
            loss = loss.to(torch.bfloat16)
        elif kind == "shape":
            loss = loss[:, :1]
        elif kind == "replay_detached":
            loss = loss.detach()
        return loss
    with pytest.raises((ValueError, RuntimeError)):
        backward_sftgo_window(SFTGOLoss(), labels, compute, lambda loss: calls.append(loss))
    assert not calls


@pytest.mark.parametrize("microbatch_size", [0, -1, True, 1.0])
def test_window_replay_rejects_invalid_chunk_size(microbatch_size):
    from sftgo_window import backward_sftgo_window
    def forbidden(*args):
        pytest.fail("invalid input reached callbacks")
    with pytest.raises(ValueError):
        backward_sftgo_window(SFTGOLoss(), torch.zeros(2, 3, dtype=torch.long),
                             forbidden, forbidden, microbatch_size=microbatch_size)


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_window_replay_requires_grad_enabled_entry(mode):
    from sftgo_window import backward_sftgo_window
    def forbidden(*args):
        pytest.fail("disabled grad context reached callbacks")
    with mode(), pytest.raises(ValueError):
        backward_sftgo_window(SFTGOLoss(), torch.zeros(2, 3, dtype=torch.long), forbidden, forbidden)


def test_window_replay_zero_loss_with_targets_still_backwards(monkeypatch):
    from sftgo_window import backward_sftgo_window
    parameter = torch.nn.Parameter(torch.zeros(2, 3))
    labels = torch.zeros(2, 3, dtype=torch.long)
    def forbidden(*args, **kwargs):
        pytest.fail("CPU replay must not read or set CUDA RNG")
    monkeypatch.setattr(torch.cuda, "get_rng_state", forbidden)
    monkeypatch.setattr(torch.cuda, "set_rng_state", forbidden)
    result = backward_sftgo_window(SFTGOLoss(), labels,
        lambda start, stop: parameter[start:stop].square(), lambda loss: loss.backward())
    assert result.loss.item() == 0.0
    assert result.backward_calls == 2 and result.supervised_tokens == 6
    assert torch.count_nonzero(parameter.grad) == 0


@pytest.mark.parametrize("name", ["attention_mask", "doxastele_mask", "group_ids",
                                 "token_importance", "group_importance"])
@pytest.mark.parametrize("fault", ["shape", "dtype", "layout", "device", "not_tensor"])
def test_window_replay_rejects_invalid_metadata_before_forward(name, fault):
    from sftgo_window import backward_sftgo_window
    labels = torch.zeros(2, 3, dtype=torch.long)
    shape = (2,) if name == "group_importance" else (2, 3)
    dtype = (torch.bool if name.endswith("mask") else
             torch.long if name == "group_ids" else torch.float32)
    value = torch.zeros(shape, dtype=dtype)
    if fault == "shape":
        value = value[:1]
    elif fault == "dtype":
        value = value.float() if dtype in (torch.bool, torch.long) else value.long()
    elif fault == "layout":
        value = value.to_sparse()
    elif fault == "device":
        value = value.to("meta")
    else:
        value = value.tolist()
    def forbidden(*args):
        pytest.fail("invalid metadata reached callbacks")
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match=name):
        backward_sftgo_window(SFTGOLoss(), labels, forbidden, forbidden, **{name: value})
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("name,value", [(name, value)
    for name in ("token_importance", "group_importance")
    for value in (float("nan"), float("inf"))] +
    [("group_importance", -0.1), ("group_importance", 1.1)])
def test_window_replay_rejects_nonfinite_or_out_of_range_importance(name, value):
    from sftgo_window import backward_sftgo_window
    labels = torch.zeros(2, 3, dtype=torch.long)
    shape = (2,) if name == "group_importance" else (2, 3)
    def forbidden(*args):
        pytest.fail("invalid importance reached callbacks")
    with pytest.raises(ValueError, match=name):
        backward_sftgo_window(SFTGOLoss(), labels, forbidden, forbidden,
                             **{name: torch.full(shape, value)})


@pytest.mark.parametrize("kind", ["criterion", "forward", "backward", "rank", "width",
                                 "dtype", "layout", "device", "negative", "not_tensor"])
def test_window_replay_rejects_invalid_contract_before_forward(kind):
    from sftgo_window import backward_sftgo_window
    def forbidden(*args):
        pytest.fail("invalid contract reached callbacks")
    criterion = object() if kind == "criterion" else SFTGOLoss()
    labels = torch.zeros(2, 3, dtype=torch.long)
    if kind == "rank":
        labels = labels.unsqueeze(0)
    elif kind == "width":
        labels = labels[:, :0]
    elif kind == "dtype":
        labels = labels.float()
    elif kind == "layout":
        labels = labels.to_sparse()
    elif kind == "device":
        labels = labels.to("meta")
    elif kind == "negative":
        labels[0, 0] = -1
    elif kind == "not_tensor":
        labels = labels.tolist()
    with pytest.raises(ValueError):
        backward_sftgo_window(criterion, labels,
            None if kind == "forward" else forbidden, None if kind == "backward" else forbidden)


@pytest.mark.parametrize("fault", ["mixed_dtype", "replay_dtype", "measure_grad", "objective"])
def test_window_replay_rejects_invalid_measurement_with_rng_restored(monkeypatch, fault):
    from sftgo_window import backward_sftgo_window
    criterion = SFTGOLoss()
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    labels = torch.zeros(2, 3, dtype=torch.long)
    def compute(start, stop):
        result = parameter[start:stop].square() * (torch.rand(stop - start, 3) + 1)
        if ((fault == "mixed_dtype" and start == 1) or
                (fault == "replay_dtype" and torch.is_grad_enabled())):
            result = result.double()
        if fault == "measure_grad":
            result.requires_grad_()
        return result
    if fault == "objective":
        monkeypatch.setattr(criterion, "from_token_losses",
                            lambda losses, *args, **kwargs: (losses.sum() * float("inf"), {}))
    def forbidden(*args):
        pytest.fail("invalid measurement reached backward")
    before = torch.get_rng_state()
    with pytest.raises((ValueError, RuntimeError)) as caught:
        backward_sftgo_window(criterion, labels, compute, forbidden)
    assert torch.equal(before, torch.get_rng_state())
    assert parameter.grad is None
    assert "0 completed backward calls" in caught.value.__notes__[0]


def test_window_replay_cuda_rng_helpers_use_only_explicit_device(monkeypatch):
    from sftgo_window import _capture_rng, _restore_rng
    calls = []
    state = torch.tensor([1, 2], dtype=torch.uint8)
    device = torch.device("cuda:3")
    def capture(actual):
        calls.append(("get", actual))
        return state.clone()
    def restore(actual_state, actual):
        calls.append(("set", actual))
        assert torch.equal(actual_state, state)
    monkeypatch.setattr(torch.cuda, "get_rng_state", capture)
    monkeypatch.setattr(torch.cuda, "set_rng_state", restore)
    before = torch.get_rng_state()
    _restore_rng(_capture_rng(device), device)
    assert calls == [("get", device), ("set", device)]
    assert torch.equal(before, torch.get_rng_state())


def test_window_replay_success_is_not_a_finite_model_gradient_gate():
    from sftgo_window import backward_sftgo_window
    parameter = torch.nn.Parameter(torch.zeros(1, 1))
    result = backward_sftgo_window(SFTGOLoss(), torch.zeros(1, 1, dtype=torch.long),
        lambda start, stop: parameter[start:stop].sqrt() + 1, lambda loss: loss.backward())
    assert torch.isfinite(result.loss) and result.backward_calls == 1
    assert not torch.isfinite(parameter.grad).all()
