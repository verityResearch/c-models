"""End-to-end bootstrap smoke: dataset.json -> CoT-gated convert -> build tokenizer
(if missing) -> SFT-GO -> checkpoint. Proves the Milestone-1 entrypoint composes from
a bare dataset.json with no pre-existing tokenizer artifact. CI-safe (synthetic data)."""
import os, sys, json, tempfile
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))   # src.generation.converter
sys.path.insert(0, GEM)                                       # main, tokenizer, train_tokenizer

import train_synthetic_weights as tsw
from main import create_train_from_scratch_trainer, TrainingRunConfig
from tokenizer import ReasoningTokenizer
from checkpoint_metadata import training_state_path
from stage_observation_validation import validate_stage_observation


def _dataset(path):
    # A few verified-shaped quadruplets with substantive (list + str) reasoning. Each row carries
    # a passing verification marker so the now-fail-closed-by-default converter (CONVDEFAULT;
    # require_verification=True in tsw.run) admits it -- the bootstrap smoke runs on VERIFIED data,
    # which is the realistic production shape.
    records = [
        {"verification": {"success": True},
         "quadruplet": {"instruction": f"Write function {i}",
                        "reasoning": ["1. Define the function.", "2. Return the computed value."],
                        "code": f"int f{i}(void){{ return {i}; }}", "testbench": "int main(void){return 0;}"}}
        for i in range(6)
    ]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(records, handle)


def test_milestone1_bootstraps_from_dataset_json():
    with tempfile.TemporaryDirectory() as tmp:
        dj = os.path.join(tmp, "dataset.json")
        jl = os.path.join(tmp, "dataset.jsonl")
        tok = os.path.join(tmp, "artifacts", "tokenizer.json")     # absent -> must be built
        ckpt = os.path.join(tmp, "checkpoints", "m1.pt")
        _dataset(dj)

        history = tsw.run(dataset_json=dj, dataset_jsonl=jl, tokenizer_path=tok,
                          checkpoint_path=ckpt, seq_len=64, d_model=32,
                          num_heads=4, vocab_size=512, seed=2**32)

        assert os.path.exists(tok), "tokenizer artifact should have been built when missing"
        assert os.path.exists(ckpt), "milestone checkpoint should have been saved"
        assert os.path.exists(jl), "converted JSONL should exist"
        assert history and torch.isfinite(torch.tensor(float(history[-1]["loss"])))
        state = torch.load(
            training_state_path(ckpt), map_location="cpu", weights_only=True)
        run_config = state["run_config"]
        observation = run_config["milestone1_stage_observation"]
        assert observation["schema"] == "milestone1-stage-observation-v1"
        assert observation["producer"] == "train_synthetic_weights"
        assert run_config["mode"] == "scratch"
        assert observation["initialization"] == {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        }
        assert observation["checkpoint_sha256"] == state["checkpoint_sha256"]
        assert observation["tokenizer_sha256"] == run_config["tokenizer_sha256"]
        assert observation["inputs"]["training_jsonl_sha256"] == run_config[
            "jsonl_sha256"]
        assert observation["execution"]["seed"] == 2**32
        assert observation["execution"]["numpy_random_seed"] == 2**32
        assert observation["execution"]["cudnn_benchmark"] is False
        assert observation["execution"]["cudnn_deterministic"] is True
        assert observation["update_count"] == len(history)
        assert observation["updates"]
        assert all(
            update["learning_rate"] == tsw.SYNTHETIC_SFT_LEARNING_RATE
            for update in observation["updates"]
        )
        assert [
            (update["batch"], update["source_batch_index"])
            for update in observation["updates"]
        ] == [
            (index + 1, index)
            for index in range(len(observation["updates"]))
        ]
        assert len(observation["segments"]) == 1
        segment = observation["segments"][0]
        assert segment["kind"] == "fresh"
        assert (segment["start_epoch"], segment["end_epoch"]) == (0, 1)
        assert segment["start_step"] == 0
        assert segment["end_step"] == len(history)
        assert segment["update_start_index"] == 0
        assert segment["update_end_index"] == len(history)
        assert segment["runtime"][
            "cudnn_benchmark"] is False
        assert segment["runtime"][
            "cudnn_deterministic"] is True
        assert run_config["milestone1_stage_observation_sha256"] == observation[
            "observation_sha256"]
        evidence = validate_stage_observation(
            "milestone1",
            run_config,
            checkpoint_sha256=state["checkpoint_sha256"],
            tokenizer_sha256=run_config["tokenizer_sha256"],
            reasoning_format=run_config["reasoning_format"],
        )
        assert evidence["milestone_run_config_semantics_bound"] is True
        assert evidence["milestone_run_config_bound_field_count"] == 6


def _tiny_trainer(seq_len=32):
    with pytest.warns(
            UserWarning,
            match="requested vocab_size=256 is below the byte-level floor"):
        tok = ReasoningTokenizer.train(iter(["alpha beta gamma"] * 80), vocab_size=256)
    cfg = TrainingRunConfig(
        mode="scratch",
        vocab_size=tok.vocab_size,
        d_model=32,
        num_heads=4,
        n_layers=2,
        seq_len=seq_len,
    )
    return create_train_from_scratch_trainer(
        cfg, tokenizer=tok, with_reference=False)


def _write_sft_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_legacy_synthetic_alpha_diff_refuses_flat_difficulty(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPHA_DIFF_EXPERIMENTAL", "1")
    jsonl = tmp_path / "flat.jsonl"
    _write_sft_jsonl(jsonl, [
        {"instruction": f"i{i}", "response": "short answer", "difficulty": 1.0}
        for i in range(8)
    ])
    trainer = _tiny_trainer(seq_len=32)

    with pytest.raises(RuntimeError, match="production gradient gate REFUSED"):
        trainer.run_synthetic_sft(
            str(jsonl), seq_len=32, alpha_diff=0.5, batch_size=4)


def test_legacy_synthetic_sft_refuses_truncated_targets_by_default(tmp_path):
    jsonl = tmp_path / "long.jsonl"
    _write_sft_jsonl(jsonl, [
        {
            "instruction": "i",
            "response": " ".join(["alpha beta gamma delta"] * 40),
            "difficulty": 0.5,
        }
    ])
    trainer = _tiny_trainer(seq_len=16)

    with pytest.raises(RuntimeError, match="SFT truncation"):
        trainer.run_synthetic_sft(
            str(jsonl), seq_len=8, alpha_diff=0.0, batch_size=1)
