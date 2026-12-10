"""axis-C Phase 4 PR 3 (lead lane): HardBucketEarlyStop trigger + its train_scaled wiring.

The trigger is pure (unit-tested without training). The wiring test runs a TINY real train_scaled.run with an
injected plateauing metric and asserts the loop stops early. Default (no metric_fn) -> no early-stop, byte-
unchanged. The RUN of a real Phase 4 measurement still gates on compute_difficulty #1 (check_run_gate).
"""
import json
import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import HardBucketEarlyStop
from train_scaled import run


# --- pure trigger logic ---
def test_improvement_resets_counter():
    es = HardBucketEarlyStop(patience=2)
    assert not es.update(0.5)      # best=0.5
    assert not es.update(0.6)      # improved -> reset
    assert not es.update(0.6)      # no improve -> 1
    assert es.update(0.6)          # no improve -> 2 >= patience -> STOP


def test_plateau_triggers_after_patience():
    es = HardBucketEarlyStop(patience=3)
    es.update(0.5)                 # best
    assert not es.update(0.5)      # 1
    assert not es.update(0.5)      # 2
    assert es.update(0.5)          # 3 -> STOP


def test_min_delta_treats_tiny_gain_as_no_improvement():
    es = HardBucketEarlyStop(patience=1, min_delta=0.1)
    es.update(0.5)
    assert es.update(0.55)         # +0.05 < min_delta -> not improvement -> STOP (patience 1)
    es2 = HardBucketEarlyStop(patience=1, min_delta=0.1)
    es2.update(0.5)
    assert not es2.update(0.7)     # +0.2 > min_delta -> improvement -> reset


def test_patience_must_be_positive():
    with pytest.raises(ValueError):
        HardBucketEarlyStop(patience=0)


# --- train_scaled wiring (tiny real run) ---
def _tiny_jsonl(d):
    p = os.path.join(d, "data.jsonl")
    with open(p, "w") as f:
        for i in range(8):
            f.write(json.dumps({"instruction": f"q{i}", "response": f"<thought>r{i}</thought> code{i}"}) + "\n")
    return p


def test_train_scaled_early_stops_on_plateau_metric():
    with tempfile.TemporaryDirectory() as d:
        jsonl = _tiny_jsonl(d)
        calls = []

        def plateau_metric():
            calls.append(1)
            return 0.5  # constant -> plateau -> stop after `patience` no-improvement epochs

        run(os.path.join(d, "unused.json"), jsonl, os.path.join(d, "tok.json"),
            os.path.join(d, "m.pt"), epochs=10, batch_size=4, seq_len=32, d_model=32,
            num_heads=4, n_layers=1, prebuilt_jsonl=True, rebuild_tokenizer=True,
            hard_bucket_metric_fn=plateau_metric, early_stop_patience=2)
        # epoch1 sets best; epoch2 no-improve(1); epoch3 no-improve(2>=patience)->STOP. So 3 calls, not 10.
        assert len(calls) == 3


def test_train_scaled_default_no_early_stop_runs_all_epochs():
    with tempfile.TemporaryDirectory() as d:
        jsonl = _tiny_jsonl(d)
        # no hard_bucket_metric_fn -> early-stop OFF -> byte-unchanged (runs all epochs, saves a checkpoint)
        ckpt = os.path.join(d, "m.pt")
        run(os.path.join(d, "unused.json"), jsonl, os.path.join(d, "tok.json"), ckpt,
            epochs=3, batch_size=4, seq_len=32, d_model=32, num_heads=4, n_layers=1,
            prebuilt_jsonl=True, rebuild_tokenizer=True)
        assert os.path.exists(ckpt)


def test_train_scaled_saves_only_on_hard_bucket_best(monkeypatch):
    # codex residual @3d167e3: early-stop must PRESERVE the BEST hard-bucket checkpoint, not overwrite it with
    # the last (degraded) epoch. So when early-stop is active, train_scaled saves ONLY on a new hard-bucket best.
    import train_scaled as ts
    saves = []
    real_publish = ts._atomic_torch_save_pair_with_sha256

    def _tracked_publish(state, path, **kwargs):
        saves.append(os.fspath(path))
        return real_publish(state, path, **kwargs)

    monkeypatch.setattr(
        ts, "_atomic_torch_save_pair_with_sha256", _tracked_publish)
    with tempfile.TemporaryDirectory() as d:
        jsonl = _tiny_jsonl(d)
        seq = iter([0.5, 0.6, 0.6, 0.6, 0.6])  # improve epoch1->2, then plateau
        checkpoint = os.path.join(d, "m.pt")
        run(os.path.join(d, "u.json"), jsonl, os.path.join(d, "tok.json"), checkpoint,
            epochs=10, batch_size=4, seq_len=32, d_model=32, num_heads=4, n_layers=1,
            prebuilt_jsonl=True, rebuild_tokenizer=True,
            hard_bucket_metric_fn=lambda: next(seq), early_stop_patience=2)
        # ep1 best=0.5 SAVE; ep2 best=0.6 SAVE; ep3 no-improve(1); ep4 no-improve(2>=patience)->STOP.
        # 2 saves (only the improving epochs), NOT 4 -> on-disk checkpoint is ep2 (the BEST), not a degraded ep4.
        assert saves.count(checkpoint) == 2
        state = torch.load(
            os.path.join(d, "m.train_state.pt"),
            map_location="cpu",
            weights_only=True,
        )
        observation = state["run_config"]["milestone1_stage_observation"]
        assert state["completed_epochs"] == 2
        assert state["step"] == 4
        assert observation["update_count"] == 4
        assert observation["segments"][-1]["end_epoch"] == 2
        assert observation["segments"][-1]["end_step"] == 4
        assert observation["checkpoint_sha256"] == state["checkpoint_sha256"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
