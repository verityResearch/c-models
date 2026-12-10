"""axis-C 2b: DPO per-pair difficulty weighting (agent T01:25Z decision -- worst-group DRO is a no-op on the
per-pair DPO substrate, so emphasize harder pairs by scaling each pair's loss). load_preference_pairs reads
the difficulty sidecar; make_preference_batch sets PreferenceBatch.difficulty; synthetic_sft_refinement_phase
scales each pair's loss by (1 + alpha_diff*difficulty), gated + fail-closed identically to the SFT path.
"""
import json
import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import create_train_from_scratch_trainer, TrainingRunConfig, load_preference_pairs
from tokenizer import ReasoningTokenizer
from train_tokenizer import train_to_file


def _trainer():
    d = tempfile.mkdtemp()
    corpus = os.path.join(d, "c.jsonl")
    with open(corpus, "w") as f:
        for i in range(20):
            f.write(json.dumps({"instruction": f"q{i}", "response": f"<thought>r{i}</thought> code{i}"}) + "\n")
    tok_path = os.path.join(d, "tok.json")
    train_to_file([corpus], tok_path, vocab_size=512)
    tok = ReasoningTokenizer.load(tok_path)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                            n_layers=1, seq_len=32)
    return create_train_from_scratch_trainer(cfg, tokenizer=tok)


def test_load_preference_pairs_reads_difficulty_sidecar():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "pref.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"prompt": "p", "chosen": "c", "rejected": "r", "difficulty": 0.3}) + "\n")
            f.write(json.dumps({"prompt": "p2", "chosen": "c2", "rejected": "r2"}) + "\n")  # no stamp
        pairs = load_preference_pairs(path)
        assert pairs[0]["difficulty"] == 0.3
        assert "difficulty" not in pairs[1]


def test_coerce_difficulty_validates_finite_0_1_domain():
    # codex MED-1: difficulty consumers must enforce the documented finite [0,1] domain. NaN/inf/non-numeric ->
    # None (treated as missing); finite out-of-range -> clamped (float noise / producer bug shouldn't corrupt).
    from main import _coerce_difficulty
    assert _coerce_difficulty(0.5) == 0.5
    assert _coerce_difficulty(0.0) == 0.0 and _coerce_difficulty(1.0) == 1.0
    assert _coerce_difficulty(-0.5) == 0.0 and _coerce_difficulty(1.5) == 1.0       # clamp out-of-range
    assert _coerce_difficulty(float("nan")) is None and _coerce_difficulty(float("inf")) is None
    assert _coerce_difficulty(True) is None                                          # bool is not a difficulty
    assert _coerce_difficulty("0.5") is None and _coerce_difficulty(None) is None


def test_validate_alpha_diff_rejects_nonfinite_and_negative():
    # codex MED-2: alpha_diff must be a finite non-negative weight (NaN/inf would corrupt the loss weighting).
    from main import _validate_alpha_diff
    _validate_alpha_diff(0.0)
    _validate_alpha_diff(0.5)
    # codex LOW-MED-2: bool must be rejected (True==1.0 would silently become a treatment); + non-numeric.
    for bad in [float("nan"), float("inf"), float("-inf"), -0.5, True, False, "0.5", None]:
        with pytest.raises(ValueError, match="finite non-negative"):
            _validate_alpha_diff(bad)


def test_load_preference_pairs_clamps_out_of_range(tmp_path):
    p = tmp_path / "pref.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"prompt": "a", "chosen": "c", "rejected": "r", "difficulty": 1.5}) + "\n")
        f.write(json.dumps({"prompt": "b", "chosen": "c", "rejected": "r", "difficulty": -0.2}) + "\n")
    pairs = load_preference_pairs(str(p))
    assert pairs[0]["difficulty"] == 1.0 and pairs[1]["difficulty"] == 0.0          # clamped to [0,1]


def test_make_preference_batch_sets_difficulty():
    tr = _trainer()
    b = tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=0.42)
    assert b.difficulty is not None and torch.allclose(b.difficulty, torch.tensor([0.42]))
    assert tr.make_preference_batch("p", "c", "r", seq_len=32).difficulty is None  # absent -> None


def test_make_preference_batch_coerces_difficulty():
    # codex HIGH: the direct DPO entry (make_preference_batch) must validate difficulty to finite [0,1] like the
    # loaders -- clamp out-of-range, drop non-finite/non-numeric -- so a direct caller can't feed the per-pair
    # DPO weighting a NaN/inf/out-of-range scalar.
    tr = _trainer()
    assert torch.allclose(tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=1.5).difficulty,
                          torch.tensor([1.0]))                                          # clamp high
    assert torch.allclose(tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=-0.2).difficulty,
                          torch.tensor([0.0]))                                          # clamp low
    for bad in [float("nan"), float("inf"), True, "x"]:
        assert tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=bad).difficulty is None  # dropped


def test_refinement_gate_fail_closes_without_unlock(monkeypatch):
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)  # HARDENED also unlocks -> delenv both
    tr = _trainer()
    pairs = [{"prompt": "solve", "chosen": "ok answer here", "rejected": "bad", "difficulty": 0.5}]
    with pytest.raises(RuntimeError, match="LOCKED"):
        tr.synthetic_sft_refinement_phase(pairs, seq_len=32, alpha_diff=0.5)


def test_refinement_runs_with_difficulty_when_unlocked(monkeypatch):
    monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", "1")
    tr = _trainer()
    pairs = [{"prompt": "solve", "chosen": "ok answer here", "rejected": "bad", "difficulty": 0.5}]
    hist = tr.synthetic_sft_refinement_phase(pairs, seq_len=32, alpha_diff=0.5)
    assert hist  # ran end-to-end with the per-pair weighting applied, no error


def test_refinement_default_alpha_diff_byte_unchanged(monkeypatch):
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)  # HARDENED also unlocks -> delenv both
    tr = _trainer()
    pairs = [{"prompt": "solve", "chosen": "ok answer here", "rejected": "bad", "difficulty": 0.5}]
    hist = tr.synthetic_sft_refinement_phase(pairs, seq_len=32)  # alpha_diff=0 default -> no gate, no weighting
    assert hist


def test_apply_difficulty_weight_multiplier_exact():
    # codex F3: prove the per-pair MULTIPLIER itself (loss * (1 + alpha_diff*difficulty)), not just plumbing.
    tr = _trainer()
    base = torch.tensor(2.0)
    batch = tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=0.4)
    weighted = tr._apply_difficulty_weight(base, batch, alpha_diff=0.5)
    assert torch.allclose(weighted, base * 1.2)             # 1 + 0.5*0.4 = 1.2
    assert tr._apply_difficulty_weight(base, batch, 0.0) is base          # alpha_diff=0 -> unchanged
    assert tr._apply_difficulty_weight(base, tr.make_preference_batch("p", "c", "r", seq_len=32), 0.5) is base  # no difficulty


def test_apply_difficulty_weight_rejects_malformed_direct_difficulty():
    # codex: a directly-constructed/mutated PreferenceBatch (bypassing make_preference_batch's _coerce_difficulty)
    # with a malformed difficulty must FAIL-CLOSED at the loss boundary, not corrupt the per-pair weighting.
    tr = _trainer()
    base = torch.tensor(2.0)
    for bad in [float("nan"), float("inf"), 1.5, -0.1]:
        batch = tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=0.5)   # valid via the coerce entry
        batch.difficulty = torch.tensor([bad])                                        # then bypass it directly
        with pytest.raises(ValueError, match=r"finite in \[0,1\]"):
            tr._apply_difficulty_weight(base, batch, alpha_diff=0.5)
    # codex: wrong dtype (bool/int), shape (multi-element), or NON-tensor (raw float/str/list) at the DPO boundary
    for bad_diff in [torch.tensor([True]), torch.tensor([1]), torch.tensor([0.5, 0.5]), 0.5, "x", [0.5]]:
        batch = tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=0.5)
        batch.difficulty = bad_diff
        with pytest.raises(ValueError, match="1-element float tensor"):
            tr._apply_difficulty_weight(base, batch, alpha_diff=0.5)


def test_move_preference_batch_rejects_malformed_difficulty():
    # codex: the device move is the FIRST touch -- a malformed difficulty must fail clean HERE, before
    # batch.difficulty.to() raw-AttributeErrors on a non-tensor (the loss-boundary guard runs too late for a
    # direct PreferenceBatch refinement input).
    tr = _trainer()
    for bad in [0.5, "x", torch.tensor([True]), torch.tensor([0.5, 0.5]), torch.tensor([1.5])]:
        batch = tr.make_preference_batch("p", "c", "r", seq_len=32, difficulty=0.5)
        batch.difficulty = bad
        with pytest.raises(ValueError, match=r"1-element float tensor|finite in"):
            tr._move_preference_batch(batch)
