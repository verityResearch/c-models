"""axis-C iter-3 F5 steps 2-3 (lead lane): SFTBatch carries a per-SAMPLE difficulty tensor.

make_sft_batch builds SFTBatch.difficulty from an optional `difficulties` list; _move_sft_batch carries it
to device. Back-compatible (no difficulties -> None, so alpha_diff=0 training is byte-unchanged); difficulty
NEVER alters the encoded input_ids/labels (I-4 at the batch layer). The SFT loop (step 4) will pass it as
SFTGOLoss(group_importance=...) only when alpha_diff>0.
"""
import json
import os
import random
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as main_module
from main import create_train_from_scratch_trainer, TrainingRunConfig
from tokenizer import ReasoningTokenizer
from train_tokenizer import train_to_file


def _trainer():
    d = tempfile.mkdtemp()
    corpus = os.path.join(d, "c.jsonl")
    with open(corpus, "w") as f:
        for i in range(20):
            f.write(json.dumps({"instruction": f"task {i}",
                                "response": f"<thought>x{i}</thought> int f(){{return {i};}}"}) + "\n")
    tok_path = os.path.join(d, "tok.json")
    train_to_file([corpus], tok_path, vocab_size=512)
    tok = ReasoningTokenizer.load(tok_path)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                            n_layers=1, seq_len=32)
    return create_train_from_scratch_trainer(cfg, tokenizer=tok)


def test_no_difficulties_yields_none():
    b = _trainer().make_sft_batch(["a\nb", "c\nd"], seq_len=32)
    assert b.difficulty is None  # back-compat: alpha_diff=0 path byte-unchanged


def test_difficulties_build_per_sample_tensor():
    b = _trainer().make_sft_batch(["a\nb", "c\nd", "e\nf"], seq_len=32, difficulties=[0.1, 0.5, 0.9])
    assert b.difficulty is not None and b.difficulty.shape == (3,)
    assert torch.allclose(b.difficulty, torch.tensor([0.1, 0.5, 0.9]))


def test_none_entry_defaults_to_zero():
    b = _trainer().make_sft_batch(["a\nb", "c\nd"], seq_len=32, difficulties=[None, 0.7])
    assert torch.allclose(b.difficulty, torch.tensor([0.0, 0.7]))


def test_difficulties_coerced_to_sidecar_policy():
    # codex: make_sft_batch must coerce each difficulty through _coerce_difficulty like the JSONL loaders + the
    # DPO direct entry -- bool/str/NaN/inf -> missing -> 0.0 (lowest-diff bucket), finite out-of-range -> clamped
    # [0,1]. Pre-fix raw float(d) let True->1.0, "0.5"->0.5, and NaN/inf/out-of-range through.
    b = _trainer().make_sft_batch(["a\nb"] * 6, seq_len=32,
                                  difficulties=[True, "0.5", float("nan"), float("inf"), 1.5, -0.2])
    #                              True  "0.5" NaN   inf   1.5->clamp  -0.2->clamp
    assert torch.allclose(b.difficulty, torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        _trainer().make_sft_batch(["a\nb", "c\nd"], seq_len=32, difficulties=[0.1])


def test_difficulty_does_not_change_encoded_content():
    # codex regression pin: difficulty is a control channel -- passing it must NOT alter input_ids/labels.
    tr = _trainer()
    texts = ["a\nb", "c\nd"]
    without = tr.make_sft_batch(texts, seq_len=32)
    withd = tr.make_sft_batch(texts, seq_len=32, difficulties=[0.3, 0.6])
    assert torch.equal(without.input_ids, withd.input_ids)
    assert torch.equal(without.labels, withd.labels)


def test_move_sft_batch_carries_difficulty():
    tr = _trainer()
    moved = tr._move_sft_batch(tr.make_sft_batch(["a\nb"], seq_len=32, difficulties=[0.42]))
    assert moved.difficulty is not None
    assert torch.allclose(moved.difficulty.cpu(), torch.tensor([0.42]))


def test_move_sft_batch_rejects_malformed_difficulty():
    # codex: the device move is the FIRST touch -- a caller-provided SFTBatch (bypassing make_sft_batch's coerce)
    # with a malformed difficulty must fail clean HERE, before batch.difficulty.to() raw-AttributeErrors on a
    # non-tensor (SFT analog of the DPO _move_preference_batch first-touch guard).
    tr = _trainer()
    for bad in [0.5, "x", torch.tensor([True, False]), torch.tensor([[0.1, 0.2]]),
                torch.tensor([1.5, 0.2]), torch.tensor([-0.1, 0.2])]:
        b = tr.make_sft_batch(["a\nb", "c\nd"], seq_len=32, difficulties=[0.3, 0.6])
        b.difficulty = bad
        with pytest.raises(ValueError, match=r"1-D float tensor|finite in"):
            tr._move_sft_batch(b)


def test_move_sft_batch_rejects_length_mismatch():
    # codex: a wrong-LENGTH 1-D difficulty tensor (direct caller) must fail at the device move (against the batch
    # size), not slip past the shape-agnostic helper to SFTGOLoss only when alpha_diff>0.
    tr = _trainer()
    b = tr.make_sft_batch(["a\nb", "c\nd"], seq_len=32, difficulties=[0.3, 0.6])  # 2-sample batch
    b.difficulty = torch.tensor([0.3, 0.6, 0.9])                                   # length 3 != batch 2
    with pytest.raises(ValueError, match="length 3 != batch size 2"):
        tr._move_sft_batch(b)


# --- step 4 (activation): cold_start_sft_phase turns on the worst-difficulty-group DRO term ---
def test_cold_start_disables_sftgo_scalar_metric_sync(monkeypatch):
    captured = []
    original = main_module.SFTGOLoss

    def wrapped_sftgo_loss(*args, **kwargs):
        captured.append(kwargs.get("sync_metrics", True))
        return original(*args, **kwargs)

    monkeypatch.setattr(main_module, "SFTGOLoss", wrapped_sftgo_loss)
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32)

    hist = tr.cold_start_sft_phase([batch])

    assert hist
    assert captured == [False]


def test_cold_start_uses_causal_forward_fast_path_but_keeps_loss_mask(monkeypatch):
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32)
    expected_shift_mask = batch.attention_mask[:, 1:].clone()
    forward_masks = []
    loss_masks = []
    original_forward = tr.forward_logits
    original_loss = main_module.SFTGOLoss

    def wrapped_forward(input_ids, attention_mask=None):
        forward_masks.append(attention_mask)
        return original_forward(input_ids, attention_mask)

    def wrapped_sftgo_loss(*args, **kwargs):
        criterion = original_loss(*args, **kwargs)

        class CapturingLoss:
            def __call__(self, *call_args, **call_kwargs):
                loss_masks.append(call_kwargs.get("attention_mask"))
                return criterion(*call_args, **call_kwargs)

        return CapturingLoss()

    monkeypatch.setattr(tr, "forward_logits", wrapped_forward)
    monkeypatch.setattr(main_module, "SFTGOLoss", wrapped_sftgo_loss)

    hist = tr.cold_start_sft_phase([batch])

    assert hist
    assert forward_masks == [None]
    assert len(loss_masks) == 1
    assert torch.equal(loss_masks[0].cpu(), expected_shift_mask)


def test_cold_start_skips_all_masked_batches_before_device_move(monkeypatch):
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nb"], seq_len=32)
    batch.labels.fill_(main_module.IGNORE_INDEX)
    move_calls = 0
    original_move = tr._move_sft_batch

    def counting_move(candidate):
        nonlocal move_calls
        move_calls += 1
        return original_move(candidate)

    monkeypatch.setattr(tr, "_move_sft_batch", counting_move)

    hist = tr.cold_start_sft_phase([batch])

    assert hist == []
    assert move_calls == 0


def test_cold_start_activates_difficulty_term_when_alpha_diff_positive(monkeypatch):
    monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", "1")  # unlock the fail-close gate for this measurement test
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd", "e\nfff", "g\nhhh"], seq_len=32,
                              difficulties=[0.1, 0.4, 0.7, 0.95])
    hist = tr.cold_start_sft_phase([batch], alpha_diff=0.5)
    assert hist[0]["worst_difficulty_group_id"] != -1  # the difficulty-DRO term fired


def test_cold_start_alpha_diff_fail_closes_without_unlock(monkeypatch):
    # sp gate (T01:45Z): alpha_diff>0 must REFUSE (not just warn) unless explicitly unlocked.
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)  # HARDENED also unlocks -> delenv both
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32, difficulties=[0.1, 0.9])
    with pytest.raises(RuntimeError, match="LOCKED"):
        tr.cold_start_sft_phase([batch], alpha_diff=0.5)


def test_alpha_diff_training_gate_unlocked_by_phase4_hardened(monkeypatch):
    # c-strict gate-coherence MED @54d950a: HARDENED SUBSUMES EXPERIMENTAL. PHASE4_DIFFICULTY_HARDENED must
    # ALSO unlock the TRAINING gate -- else a post-hardening A/B deadlocks (harness run-gate passes, but the
    # training arms stay LOCKED on ALPHA_DIFF_EXPERIMENTAL). The A/B run-gate stays HARDENED-only (asymmetric).
    from main import _alpha_diff_curriculum_unlocked
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)
    assert not _alpha_diff_curriculum_unlocked()                     # neither flag -> locked
    monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", "1")
    assert _alpha_diff_curriculum_unlocked()                         # HARDENED alone unlocks training
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32, difficulties=[0.1, 0.9])
    tr.cold_start_sft_phase([batch], alpha_diff=0.5)                 # no raise under HARDENED


def test_alpha_diff_training_gate_treats_string_zero_and_false_as_closed(monkeypatch):
    """Per sp 22nd-pass T03:47Z carry-over (codex 03:31Z secondary MED):
    pre-fix `bool(os.environ.get(...))` evaluated '0' / 'false' as True since
    they are non-empty strings → operator setting either env var to a falsy
    spelling to CLOSE the training gate would silently OPEN it. _env_truthy
    parses operator-intent vocabulary explicitly so '0' / 'false' / 'no' /
    'off' CLOSE.

    Bug class: same as the c-strict T00:14Z gate-coherence MED at the parsing
    layer — one level down from the cross-gate fragmentation lead closed at
    c0b86af."""
    from main import _alpha_diff_curriculum_unlocked
    for falsy in ["0", "false", "False", "FALSE", "no", "off", "  "]:
        monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", falsy)
        monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", falsy)
        assert not _alpha_diff_curriculum_unlocked(), (
            f"falsy env value {falsy!r} must CLOSE the training gate "
            "(pre-fix: bool(os.environ.get()) returned True for non-empty '0')")


def test_alpha_diff_training_gate_opens_for_truthy_vocabulary(monkeypatch):
    """Defensive: truthy vocabulary ('1', 'true', 'yes', 'on' case-insensitive)
    all OPEN. Ensures the operator-intent surface accepts common spellings, not
    just literal '1'."""
    from main import _alpha_diff_curriculum_unlocked
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)
    for truthy in ["1", "true", "TRUE", "Yes", "on"]:
        monkeypatch.setenv("PHASE4_DIFFICULTY_HARDENED", truthy)
        assert _alpha_diff_curriculum_unlocked(), (
            f"truthy env value {truthy!r} must OPEN the training gate")


def test_cold_start_default_alpha_diff_is_noop_even_with_difficulty():
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32, difficulties=[0.1, 0.9])
    hist = tr.cold_start_sft_phase([batch])  # alpha_diff=0 default -> byte-unchanged
    assert hist[0]["worst_difficulty_group_id"] == -1


def test_cold_start_noop_when_no_difficulty_even_if_alpha_diff_positive(monkeypatch):
    monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", "1")  # unlock the fail-close; testing the no-difficulty no-op
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32)  # batch.difficulty is None
    hist = tr.cold_start_sft_phase([batch], alpha_diff=0.5)
    assert hist[0]["worst_difficulty_group_id"] == -1  # group_importance None -> term skipped


# --- step 4b (end-to-end): JSONL difficulty sidecar -> run_synthetic_sft -> activation ---
def _sft_jsonl(with_difficulty=True):
    path = os.path.join(tempfile.mkdtemp(), "sft.jsonl")
    with open(path, "w") as f:
        for i, d in enumerate([0.1, 0.4, 0.7, 0.95]):
            row = {"instruction": f"q{i}", "response": f"<thought>r{i}</thought> int f(){{return {i};}}"}
            if with_difficulty:
                row["difficulty"] = d
            f.write(json.dumps(row) + "\n")
    return path


def test_load_jsonl_pairs_with_difficulty_reads_sidecar_and_keeps_2tuple_backcompat():
    tr = _trainer()
    path = os.path.join(tempfile.mkdtemp(), "m.jsonl")
    with open(path, "w") as f:
        f.write(json.dumps({"instruction": "a", "response": "<thought>x</thought>y", "difficulty": 0.3}) + "\n")
        f.write(json.dumps({"instruction": "b", "response": "<thought>z</thought>w"}) + "\n")  # no stamp
    rows = tr.load_jsonl_pairs_with_difficulty(path)
    assert rows[0][2] == 0.3 and rows[1][2] is None       # sidecar read; absent -> None
    assert all(len(p) == 2 for p in tr.load_jsonl_pairs(path))  # back-compat: still 2-tuples


def test_run_synthetic_sft_end_to_end_activates_difficulty(monkeypatch):
    monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", "1")  # unlock the fail-close gate for this measurement test
    tr = _trainer()
    hist = tr.run_synthetic_sft(_sft_jsonl(with_difficulty=True), seq_len=32, alpha_diff=0.5)
    assert any(h["worst_difficulty_group_id"] != -1 for h in hist)  # difficulty term fired end-to-end


def test_run_synthetic_sft_default_ignores_sidecar_when_alpha_diff_off():
    tr = _trainer()
    hist = tr.run_synthetic_sft(_sft_jsonl(with_difficulty=True), seq_len=32)  # alpha_diff=0 default
    assert all(h["worst_difficulty_group_id"] == -1 for h in hist)  # sidecar present but ignored


def test_run_synthetic_sft_shuffles_rows_before_batching(monkeypatch):
    tr = _trainer()
    path = _sft_jsonl(with_difficulty=True)
    seen_batches = []

    def fake_make_sft_batch(texts, seq_len=None, prompts=None, difficulties=None):
        del seq_len, prompts, difficulties
        seen_batches.append(list(texts))
        return list(texts)

    monkeypatch.setattr(tr, "make_sft_batch", fake_make_sft_batch)
    captured = {}

    def fake_cold_start(batches, **kwargs):
        captured.update(kwargs)
        return list(batches)

    monkeypatch.setattr(tr, "cold_start_sft_phase", fake_cold_start)

    tr.run_synthetic_sft(
        path,
        seq_len=32,
        batch_size=2,
        learning_rate=0.0003,
        group_alpha=0.4,
        num_groups=3,
        doxastele_alpha=0.2,
        sync_metrics=True,
        gradient_clip_norm=0.75,
    )

    expected = [
        f"q{i}\n<thought>r{i}</thought> int f(){{return {i};}}"
        for i in range(4)
    ]
    random.Random(0).shuffle(expected)
    assert [row for batch in seen_batches for row in batch] == expected
    assert captured == {
        "alpha_diff": 0.0,
        "learning_rate": 0.0003,
        "group_alpha": 0.4,
        "num_groups": 3,
        "doxastele_alpha": 0.2,
        "sync_metrics": True,
        "gradient_clip_norm": 0.75,
    }


def test_run_synthetic_sft_can_reproduce_legacy_file_order(monkeypatch):
    tr = _trainer()
    path = _sft_jsonl(with_difficulty=True)
    seen_batches = []

    def fake_make_sft_batch(texts, seq_len=None, prompts=None, difficulties=None):
        del seq_len, prompts, difficulties
        seen_batches.append(list(texts))
        return list(texts)

    monkeypatch.setattr(tr, "make_sft_batch", fake_make_sft_batch)
    monkeypatch.setattr(tr, "cold_start_sft_phase",
                        lambda batches, **_kwargs: list(batches))

    tr.run_synthetic_sft(path, seq_len=32, batch_size=2, shuffle_seed=None)

    assert [row for batch in seen_batches for row in batch] == [
        f"q{i}\n<thought>r{i}</thought> int f(){{return {i};}}"
        for i in range(4)
    ]


# --- c-strict gate (T00:54Z): alpha_diff>0 must emit a code-visible POC-signals warning ---
def test_alpha_diff_positive_emits_gate_warning(caplog, monkeypatch):
    import logging
    monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", "1")  # get past the fail-close to reach the warn
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb", "c\nddd"], seq_len=32, difficulties=[0.1, 0.9])
    with caplog.at_level(logging.WARNING):
        tr.cold_start_sft_phase([batch], alpha_diff=0.5)
    assert any("curriculum ACTIVE" in r.message for r in caplog.records)


def test_alpha_diff_zero_no_gate_warning(caplog):
    import logging
    tr = _trainer()
    batch = tr.make_sft_batch(["a\nbbb"], seq_len=32)
    with caplog.at_level(logging.WARNING):
        tr.cold_start_sft_phase([batch])
    assert not any("curriculum ACTIVE" in r.message for r in caplog.records)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
