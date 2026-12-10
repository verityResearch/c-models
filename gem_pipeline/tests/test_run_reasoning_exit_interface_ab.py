"""Deterministic and default-safe runner tests for the reasoning-exit A/B."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import torch

from main import ReasoningModelTrainer, TinyLanguageModel
from tokenizer import ReasoningTokenizer

import run_reasoning_exit_interface_ab as runner


def _tokenizer() -> ReasoningTokenizer:
    corpus = [
        "Implement int paired_target(int value).",
        "Implement int pointer_target(const int *values, int count).",
        "<think>Use the declared contract and preserve the boundary.</think>",
        "int paired_target(int value) { return value + 1; }",
        "int pointer_target(const int *values, int count) { return count; }",
    ] * 32
    return ReasoningTokenizer.train(corpus, vocab_size=300)


def _architecture() -> dict[str, object]:
    return {
        "d_model": 16,
        "num_heads": 4,
        "n_layers": 1,
        "n_kv_heads": 4,
        "seq_len": 256,
        "rope_theta": 10000.0,
        "d_ff": 32,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }


def _rows(*, diverse: bool = False) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(4):
        if diverse:
            instruction = (
                f"Implement int pointer_target_{index}(const int *values, int count)."
            )
            answer = (
                f"int pointer_target_{index}(const int *values, int count) "
                "{ (void)values; return count; }"
            )
        else:
            instruction = f"Implement int paired_target_{index}(int value)."
            answer = f"int paired_target_{index}(int value) {{ return value + 1; }}"
        rows.append(
            {
                "instruction": instruction,
                "response": (
                    "<think>Use the declared contract and preserve the boundary.</think>"
                    + answer
                ),
                "pair_id": f"pair-{index}",
                "semantic_ir_sha256": f"{index + 1:064x}",
            }
        )
    return rows


def _definition() -> dict[str, object]:
    return {
        "experiment": {
            "arm_orders": {
                "7": ["control", "exit", "interface", "joint"],
                "11": ["joint", "interface", "exit", "control"],
            },
            "arms": {
                "control": {
                    "dataset": "canonical",
                    "loss_profile": "ordinary-sft-v1",
                },
                "exit": {
                    "dataset": "canonical",
                    "loss_profile": "boundary-v1",
                },
                "interface": {
                    "dataset": "diverse_interface",
                    "loss_profile": "ordinary-sft-v1",
                },
                "joint": {
                    "dataset": "diverse_interface",
                    "loss_profile": "boundary-v1",
                },
            },
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "updates": 2,
                "learning_rate": 1e-4,
            },
            "boundary_loss": {"multiplier": 4.0},
        }
    }


def test_pair_order_is_deterministic_content_bound_and_seed_distinct() -> None:
    rows = _rows()
    first = runner.pair_order_indices(rows, seed=7, epoch=0)
    assert first == runner.pair_order_indices(copy.deepcopy(rows), seed=7, epoch=0)
    assert sorted(first) == list(range(len(rows)))
    assert first != runner.pair_order_indices(rows, seed=11, epoch=0)
    assert runner.pair_order_sha256(rows, seed=7, epoch=0) != (
        runner.pair_order_sha256(rows, seed=7, epoch=1)
    )


def test_active_prefix_removes_only_common_right_padding() -> None:
    tokenizer = _tokenizer()
    trainer = ReasoningModelTrainer(
        TinyLanguageModel(vocab_size=tokenizer.vocab_size, **_architecture()),
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )
    rows = _rows()[:2]
    batch = trainer.make_sft_batch(
        [f"{row['instruction']}\n{row['response']}" for row in rows],
        seq_len=256,
        prompts=[str(row["instruction"]) for row in rows],
    )
    cropped, width = runner.active_prefix_batch(batch)
    assert width == int(batch.attention_mask.sum(dim=1).max())
    assert width < 256
    assert torch.equal(cropped.input_ids, batch.input_ids[:, :width])
    assert torch.equal(cropped.labels, batch.labels[:, :width])
    assert torch.equal(cropped.attention_mask, batch.attention_mask[:, :width])


def test_cpu_dry_run_executes_one_step_per_arm_from_identical_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = _tokenizer()
    architecture = _architecture()
    torch.manual_seed(3)
    base = TinyLanguageModel(vocab_size=tokenizer.vocab_size, **architecture)
    base_state = copy.deepcopy(base.state_dict())
    monkeypatch.setattr(runner.contract, "definition_sha256", lambda _value: "d" * 64)

    report = runner.run_seed(
        seed=7,
        definition=_definition(),
        architecture=architecture,
        tokenizer=tokenizer,
        base_state=base_state,
        canonical_rows=_rows(),
        diverse_rows=_rows(diverse=True),
        device=torch.device("cpu"),
        dry_run=True,
    )

    assert report["arm_order"] == ["control", "exit", "interface", "joint"]
    assert [record["completed_updates"] for record in report["arms"]] == [1] * 4
    assert {record["initial_state_sha256"] for record in report["arms"]} == {
        report["base_state_sha256"]
    }
    assert all(record["final_state_sha256"] != report["base_state_sha256"] for record in report["arms"])
    assert all(record["steps"][0]["active_width"] < 256 for record in report["arms"])


def test_full_arm_runs_exact_updates_and_publishes_bound_checkpoint(
    tmp_path: Path,
) -> None:
    tokenizer = _tokenizer()
    architecture = _architecture()
    torch.manual_seed(5)
    base = TinyLanguageModel(vocab_size=tokenizer.vocab_size, **architecture)
    base_state = copy.deepcopy(base.state_dict())
    definition = _definition()
    definition.update(
        {
            "source": {"revision": "a" * 40},
            "base": {
                "architecture": architecture,
                "checkpoint": {"sha256": "b" * 64},
                "tokenizer": {"path": "/bound/tokenizer.json", "sha256": "c" * 64},
                "tokenizer_manifest": {
                    "path": "/bound/tokenizer.manifest.json",
                    "sha256": "d" * 64,
                },
            },
            "datasets": {
                "canonical": {
                    "jsonl": {"path": "/bound/canonical.jsonl", "sha256": "e" * 64}
                }
            },
        }
    )
    model, record = runner.run_arm(
        arm="control",
        arm_spec=definition["experiment"]["arms"]["control"],
        seed=7,
        rows=_rows(),
        definition=definition,
        architecture=architecture,
        tokenizer=tokenizer,
        base_state=base_state,
        base_state_sha256=runner.state_dict_sha256(base_state),
        device=torch.device("cpu"),
        dry_run=False,
    )
    assert record["completed_updates"] == 2
    assert [step["active_width"] for step in record["steps"]] == [256, 256]

    output_root = tmp_path / "outputs"
    output_root.mkdir()
    published = runner._save_trained_arm(
        output_root=output_root,
        model=model,
        record=record,
        definition=definition,
        definition_sha256="f" * 64,
        tokenizer=tokenizer,
    )
    assert runner.sha256_file(published["checkpoint"]) == published["checkpoint_sha256"]
    assert runner.sha256_file(published["sidecar"]) == published["sidecar_sha256"]
    assert os.lstat(published["checkpoint"]).st_nlink == 1
    sidecar = torch.load(published["sidecar"], map_location="cpu", weights_only=True)
    assert sidecar["checkpoint_sha256"] == published["checkpoint_sha256"]
    assert sidecar["run_config"]["arm"] == "control"
    assert sidecar["run_config"]["updates"] == 2
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        runner._save_trained_arm(
            output_root=output_root,
            model=model,
            record=record,
            definition=definition,
            definition_sha256="f" * 64,
            tokenizer=tokenizer,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "mode": "train",
                "execute_training": False,
                "device": "cuda:0",
                "output_dir": "/tmp/output",
            },
            "explicit --execute-training",
        ),
        (
            {
                "mode": "train",
                "execute_training": True,
                "device": "cpu",
                "output_dir": "/tmp/output",
            },
            "CUDA-only",
        ),
        (
            {
                "mode": "dry-run",
                "execute_training": False,
                "device": "cuda:0",
                "output_dir": None,
            },
            "CPU-only",
        ),
        (
            {
                "mode": "dry-run",
                "execute_training": False,
                "device": "cpu",
                "output_dir": "/tmp/output",
            },
            "writes no output",
        ),
    ],
)
def test_execution_request_is_default_safe(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        runner.validate_execution_request(**kwargs)


def test_state_dict_fingerprint_is_stable_and_load_bearing() -> None:
    state = {
        "b": torch.tensor([[1.0, 2.0]]),
        "a": torch.tensor([3], dtype=torch.int64),
    }
    first = runner.state_dict_sha256(state)
    assert first == runner.state_dict_sha256({"a": state["a"], "b": state["b"]})
    changed = copy.deepcopy(state)
    changed["b"][0, 0] += 1
    assert runner.state_dict_sha256(changed) != first
