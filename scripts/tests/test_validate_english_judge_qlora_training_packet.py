"""Tests for independent English-judge full-training packet replay."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
import stat
import sys

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import validate_english_judge_qlora_training_packet as validator  # noqa: E402


def _publish_immutable(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    for path in sorted(
            (item for item in root.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts), reverse=True):
        path.chmod(0o555)
    root.chmod(0o555)


def _write_corpus(root: Path) -> tuple[list[dict], str]:
    root.mkdir()
    records = []
    for index, source in enumerate(("0" * 64, "1" * 64), start=1):
        target = {"derives": True, "errors": [], "rule_used": True}
        target_text = validator.canonical_bytes(target).decode()
        records.append({
            "schema": validator.RECORD_SCHEMA,
            "record_id": f"thought:thought:case-{index}",
            "role": validator.THOUGHT_ROLE,
            "layer": "thought",
            "source_fingerprint": source,
            "family_name": "modus_ponens",
            "mutation": "valid",
            "marker": f"{index:016x}",
            "expected": target,
            "target_sha256": hashlib.sha256(target_text.encode()).hexdigest(),
            "messages": [
                {"role": "system", "content": "Judge."},
                {"role": "user", "content": f"Case {index}."},
                {"role": "assistant", "content": target_text},
            ],
        })
    corpus_bytes = b"".join(
        validator.canonical_bytes(record) + b"\n" for record in records)
    corpus_path = root / "thought.sft.jsonl"
    corpus_path.write_bytes(corpus_bytes)
    semantic_target = {"errors": [], "passed": True}
    semantic_target_text = validator.canonical_bytes(semantic_target).decode()
    semantic_records = [{
        "schema": validator.RECORD_SCHEMA,
        "record_id": "semantic_adversarial:semantic:case-1",
        "role": validator.SEMANTIC_ROLE,
        "layer": "semantic",
        "source_fingerprint": "0" * 64,
        "family_name": "modus_ponens",
        "mutation": "valid",
        "marker": "f" * 16,
        "expected": semantic_target,
        "target_sha256": hashlib.sha256(
            semantic_target_text.encode()).hexdigest(),
        "messages": [
            {"role": "system", "content": "Judge."},
            {"role": "user", "content": "Semantic case."},
            {"role": "assistant", "content": semantic_target_text},
        ],
    }]
    semantic_bytes = b"".join(
        validator.canonical_bytes(record) + b"\n"
        for record in semantic_records)
    semantic_path = root / "semantic-adversarial.sft.jsonl"
    semantic_path.write_bytes(semantic_bytes)
    body = {
        "schema": validator.CORPUS_SCHEMA,
        "non_authoritative": True,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        "training_run_authority": False,
        "model_authority": False,
        "source_count": 2,
        "corpora": {
            validator.SEMANTIC_ROLE: {
                "file_name": semantic_path.name,
                "records": len(semantic_records),
                "records_sha256": validator.canonical_sha256(
                    semantic_records),
                "byte_length": len(semantic_bytes),
                "sha256": hashlib.sha256(semantic_bytes).hexdigest(),
            },
            validator.THOUGHT_ROLE: {
                "file_name": corpus_path.name,
                "records": len(records),
                "records_sha256": validator.canonical_sha256(records),
                "byte_length": len(corpus_bytes),
                "sha256": hashlib.sha256(corpus_bytes).hexdigest(),
            },
        },
    }
    manifest = {
        **body,
        "manifest_sha256": validator.canonical_sha256(body),
    }
    (root / "manifest.json").write_bytes(
        validator.canonical_bytes(manifest) + b"\n")
    _publish_immutable(root)
    root.chmod(0o700)
    return records, manifest["manifest_sha256"]


def test_strict_json_rejects_duplicate_keys_and_nonfinite_numbers():
    with pytest.raises(ValueError, match="repeats key"):
        validator.strict_loads('{"a":1,"a":2}')
    with pytest.raises(ValueError, match="non-finite"):
        validator.strict_loads('{"a":NaN}')


def test_independent_corpus_replay_checks_canonical_records_and_authority(
        tmp_path):
    root = tmp_path / "corpus"
    records, digest = _write_corpus(root)

    observed_records, binding = validator.validate_corpus(
        root,
        role=validator.THOUGHT_ROLE,
        expected_manifest_sha256=digest,
    )

    assert observed_records == records
    assert binding["manifest"]["manifest_sha256"] == digest
    assert binding["protected_fixture_consumed"] is False
    assert binding["scored_failure_rows_consumed"] is False

    manifest_path = root / "manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text())
    manifest["model_authority"] = True
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    manifest["manifest_sha256"] = validator.canonical_sha256(body)
    manifest_path.write_bytes(validator.canonical_bytes(manifest) + b"\n")
    manifest_path.chmod(0o444)
    with pytest.raises(ValueError, match="model_authority"):
        validator.validate_corpus(
            root,
            role=validator.THOUGHT_ROLE,
            expected_manifest_sha256=manifest["manifest_sha256"],
        )


def test_independent_corpus_replay_accepts_publisher_private_root(tmp_path):
    root = tmp_path / "corpus"
    records, digest = _write_corpus(root)

    observed_records, binding = validator.validate_corpus(
        root,
        role=validator.THOUGHT_ROLE,
        expected_manifest_sha256=digest,
    )

    assert observed_records == records
    assert binding["manifest"]["manifest_sha256"] == digest

    extra = root / "extra.jsonl"
    extra.write_text("{}\n", encoding="utf-8")
    extra.chmod(0o444)
    with pytest.raises(ValueError, match="file set"):
        validator.validate_corpus(
            root,
            role=validator.THOUGHT_ROLE,
            expected_manifest_sha256=digest,
        )


def test_packet_inventory_rejects_mutable_files_and_symlinks(tmp_path):
    root = tmp_path / "packet"
    root.mkdir()
    artifact = root / "artifact.bin"
    artifact.write_bytes(b"artifact")
    root.chmod(0o555)

    try:
        with pytest.raises(ValueError, match="mode 0444"):
            validator.immutable_inventory(root)

        root.chmod(0o755)
        artifact.chmod(0o444)
        (root / "link").symlink_to(artifact)
        root.chmod(0o555)
        with pytest.raises(ValueError, match="symlink"):
            validator.immutable_inventory(root)
    finally:
        # Restore directory permissions even when an assertion fails. Pytest's
        # read-only cleanup cannot reliably recover a directory with symlinks.
        root.chmod(0o755)


def test_packet_inventory_fixture_can_be_removed(tmp_path):
    test_packet_inventory_rejects_mutable_files_and_symlinks(tmp_path)
    assert stat.S_IMODE((tmp_path / "packet").stat().st_mode) == 0o755
    shutil.rmtree(tmp_path / "packet")
    assert not (tmp_path / "packet").exists()


@pytest.mark.parametrize("failure_call", [1, 2])
def test_packet_inventory_fixture_restores_permissions_on_failure(
        tmp_path, monkeypatch, failure_call):
    original = validator.immutable_inventory
    calls = 0

    def fail_inventory(root):
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise RuntimeError("injected validator failure")
        return original(root)

    monkeypatch.setattr(validator, "immutable_inventory", fail_inventory)
    with pytest.raises(RuntimeError, match="injected validator failure"):
        test_packet_inventory_rejects_mutable_files_and_symlinks(tmp_path)
    assert stat.S_IMODE((tmp_path / "packet").stat().st_mode) == 0o755
    shutil.rmtree(tmp_path / "packet")


def test_source_split_is_deterministic_and_source_disjoint():
    role = validator.THOUGHT_ROLE
    records = []
    for index in range(200):
        records.append({
            "record_id": f"r-{index}",
            "source_fingerprint": hashlib.sha256(
                f"source-{index}".encode()).hexdigest(),
        })

    training, evaluation, binding = validator.source_disjoint_split(
        records, role=role, modulus=20)

    assert training
    assert evaluation
    assert ({row["source_fingerprint"] for row in training}
            .isdisjoint(row["source_fingerprint"] for row in evaluation))
    assert binding["source_count"] == 200
    assert binding["training_source_count"] + \
        binding["evaluation_source_count"] == 200


def _balanced_tokenized_records(records_per_stratum=2):
    return [
        {
            "record_id": f"{stratum}-{index}",
            "stratum": stratum,
            "input_ids": [index + 1],
            "labels": [index + 1],
            "sequence_tokens": 1,
            "target_tokens": 1,
            "assistant_boundary_token_overlaps_prefix": False,
        }
        for stratum in (
            "adversarial:passed=false",
            "adversarial:passed=true",
            "semantic:passed=false",
            "semantic:passed=true",
        )
        for index in range(records_per_stratum)
    ]


def test_independent_stratum_order_replays_balanced_optimizer_groups():
    records = _balanced_tokenized_records()
    ordered, binding = validator.stratum_round_robin_order(
        records, seed=23, gradient_accumulation_steps=4)

    assert binding["schema"] == validator.STRATUM_ORDER_SCHEMA
    assert binding["optimizer_groups"] == 2
    assert binding["records_per_stratum"] == 2
    assert binding["dataset_record_ids_sha256"] == (
        "e1253187b715f345271bdca4a2914c0d051222b954c52a1e044bade045035d04")
    assert binding["optimizer_group_strata_sha256"] == (
        "a93112561f2012141eeb3b591a42e44c8db424631075e7373fb9854718b9dbd4")
    for index in range(0, len(ordered), 4):
        assert len({record["stratum"]
                    for record in ordered[index:index + 4]}) == 4
    with pytest.raises(ValueError, match="equal stratum counts"):
        validator.stratum_round_robin_order(
            records[:-1], seed=23, gradient_accumulation_steps=4)


def test_training_config_accepts_v2_sequential_and_retains_v1_replay():
    common = {
        "seed": 7,
        "epochs": 1,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "expected_optimizer_updates": 2,
        "learning_rate": 0.00005,
        "optimizer": "adamw_torch_fused",
        "scheduler": "constant",
        "save_steps": 100,
        "save_total_limit": 2,
        "logging_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_use_reentrant": False,
        "bf16": True,
        "tf32": True,
        "auto_find_batch_size": False,
        "full_kernel_determinism": False,
    }
    legacy = {**common, "train_sampling_strategy": "group_by_length"}
    balanced = {
        **common,
        "train_sampling_strategy": "stratum_round_robin",
        "trainer_sampling_strategy": "sequential",
    }

    assert validator._training_config(
        legacy, 8, validator.RUN_CONFIG_SCHEMA) == 2
    assert validator._training_config(
        balanced, 8, validator.BALANCED_RUN_CONFIG_SCHEMA) == 2
    with pytest.raises(ValueError, match="trainer_sampling_strategy"):
        validator._training_config(
            {**balanced, "trainer_sampling_strategy": "random"},
            8,
            validator.BALANCED_RUN_CONFIG_SCHEMA,
        )


def test_adapter_replay_counts_finite_lora_elements(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {
        "base_model_name_or_path": "example/base",
        "revision": "7" * 40,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "use_rslora": True,
        "target_modules": list(validator.TARGET_MODULES),
    }
    config_path = adapter / "adapter_config.json"
    config_path.write_text(json.dumps(config))
    weights_path = adapter / "adapter_model.safetensors"
    safetensors.save_file({
        "layer.lora_A.weight": torch.ones((2, 3), dtype=torch.bfloat16),
        "layer.lora_B.weight": torch.ones((3, 2), dtype=torch.bfloat16),
    }, weights_path)

    result = validator.validate_adapter(
        adapter,
        base_repository="example/base",
        base_revision="7" * 40,
        expected_config_sha256=hashlib.sha256(
            config_path.read_bytes()).hexdigest(),
        expected_trainable_parameters=12,
    )

    assert result == {"tensor_count": 2, "tensor_elements": 12}
    assert stat.S_ISREG(weights_path.stat().st_mode)

    safetensors.save_file({
        "layer.lora_A.weight": torch.tensor([float("nan")]),
    }, weights_path)
    with pytest.raises(ValueError, match="non-finite"):
        validator.validate_adapter(
            adapter,
            base_repository="example/base",
            base_revision="7" * 40,
            expected_config_sha256=hashlib.sha256(
                config_path.read_bytes()).hexdigest(),
            expected_trainable_parameters=1,
        )


def _binding(path: Path) -> dict:
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
    }


def _summary(records: int) -> dict:
    return {
        "records": records,
        "sequence_tokens_min": 8,
        "sequence_tokens_p50": 8,
        "sequence_tokens_p95": 8,
        "sequence_tokens_max": 8,
        "target_tokens_min": 2,
        "target_tokens_p50": 2,
        "target_tokens_max": 2,
        "assistant_boundary_overlap_records": 0,
        "strata": {"thought:derives=true:rule_used=true": records},
    }


def _write_full_packet(
    root: Path, *, modern_evaluation: bool = False,
) -> dict:
    (root / "adapter").mkdir(parents=True)
    (root / "tokenizer").mkdir()
    (root / "evidence").mkdir()
    (root / "adapter" / "adapter_config.json").write_text("{}\n")
    (root / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    (root / "tokenizer" / "tokenizer.json").write_text("{}\n")
    implementation = {
        "commit": "5" * 40,
        "tree": "6" * 40,
        "training_script": {
            "path": "scripts/run_english_judge_qlora_training.py",
            "sha256": "7" * 64,
            "byte_length": 100,
        },
        "fit_script": {
            "path": "scripts/run_english_judge_qlora_fit_probe.py",
            "sha256": "8" * 64,
            "byte_length": 100,
        },
        "requirements": {
            "path": "scripts/requirements-english-judge-training.txt",
            "sha256": "9" * 64,
            "byte_length": 100,
        },
    }
    corpus_binding = {
        "manifest": {
            "sha256": "a" * 64,
            "byte_length": 100,
            "manifest_sha256": "b" * 64,
        },
        "corpus": {
            "sha256": "c" * 64,
            "byte_length": 200,
            "records": 2,
            "records_sha256": "d" * 64,
            "file_name": "thought.sft.jsonl",
        },
        "source_count": 2,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
    }
    base_binding = {
        "repository": "example/base",
        "revision": "4" * 40,
        "files": [{
            "path": "model-00001-of-00001.safetensors",
            "sha256": "e" * 64,
            "byte_length": 100,
        }],
        "files_sha256": "f" * 64,
        "weight_shards": 1,
        "total_bytes": 100,
    }
    fit_binding = {
        "schema": validator.FIT_SCHEMA,
        "path": "/fit",
        "manifest_file": {"sha256": "1" * 64, "byte_length": 100},
        "manifest_sha256": "2" * 64,
        "implementation": {"commit": "3" * 40},
        "base_model": base_binding,
        "qlora": {**validator.QLORA_CONTRACT, "trainable_parameters": 12},
        "runtime": {"visible_gpu_count": 1},
        "artifacts": {"files": [], "files_sha256": "0" * 64},
        "authority": False,
    }
    split = {
        "schema": validator.SPLIT_SCHEMA,
        "modulus": 20,
        "evaluation_residue": 0,
        "source_count": 2,
        "training_source_count": 1,
        "evaluation_source_count": 1,
        "training_sources_sha256": "1" * 64,
        "evaluation_sources_sha256": "2" * 64,
    }
    selection = {
        "training_record_ids_sha256": "3" * 64,
        "evaluation_record_ids_sha256": "4" * 64,
        "training": _summary(1),
        "evaluation": _summary(1),
        "full_corpus": _summary(2),
    }
    tokenizer_contract = {
        "max_seq_length": 2048,
        "assistant_prefix_masked": True,
        "assistant_target_exact": True,
        "assistant_boundary_policy": "label_first_token_overlapping_target_v1",
        "truncation_allowed": False,
    }
    training_config = {
        "seed": 7,
        "epochs": 1,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "expected_optimizer_updates": 1,
        "learning_rate": 0.0002,
        "optimizer": "adamw_torch_fused",
        "scheduler": "constant",
        "save_steps": 100,
        "save_total_limit": 2,
        "logging_steps": 1,
        "train_sampling_strategy": "group_by_length",
        "gradient_checkpointing": True,
        "gradient_checkpointing_use_reentrant": False,
        "bf16": True,
        "tf32": True,
        "auto_find_batch_size": False,
        "full_kernel_determinism": False,
    }
    if modern_evaluation:
        training_config.update({
            "evaluation_strategy": validator.EVALUATION_STRATEGY,
            "evaluation_metrics_source": (
                validator.TERMINAL_EVALUATION_SOURCE),
        })
    false_authority = {key: False for key in validator.AUTHORITY_FIELDS}
    run_config = {
        "schema": validator.RUN_CONFIG_SCHEMA,
        "implementation": implementation,
        "role": validator.THOUGHT_ROLE,
        "source_corpus": corpus_binding,
        "fit_probe": fit_binding,
        "base_model": base_binding,
        "source_split": split,
        "selection": selection,
        "tokenizer": tokenizer_contract,
        "qlora": validator.QLORA_CONTRACT,
        "training": training_config,
        "runtime": {"packages": {"torch": "test"},
                    "visible_gpu_count_required": 1},
        "work_dir": "/work",
        "output_dir": str(root),
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **false_authority,
    }
    run_path = root / "evidence" / "run-config.json"
    run_path.write_bytes(validator.canonical_bytes(run_config, pretty=True))
    trainer_state = {
        "global_step": 1,
        "epoch": 1.0,
        "max_steps": 1,
        "num_train_epochs": 1,
        "log_history": ([{"eval_loss": 0.5, "step": 1}]
                        if modern_evaluation else []),
        "best_model_checkpoint": None,
        "best_metric": None,
        "total_flos": 1.0,
    }
    state_path = root / "evidence" / "trainer-state.json"
    state_path.write_bytes(validator.canonical_bytes(trainer_state, pretty=True))
    artifacts = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            artifacts.append({"path": path.relative_to(root).as_posix(),
                              **_binding(path)})
    body = {
        "schema": validator.SCHEMA,
        "non_authoritative": True,
        "role": validator.THOUGHT_ROLE,
        "mode": "full_role_qlora_training",
        "implementation": implementation,
        "run_config": {
            "sha256": validator.canonical_sha256(run_config),
            "file": {"path": "evidence/run-config.json", **_binding(run_path)},
            "work_file": _binding(run_path),
        },
        "source_corpus": corpus_binding,
        "fit_probe": fit_binding,
        "base_model": base_binding,
        "source_split": split,
        "selection": selection,
        "tokenizer": {
            **tokenizer_contract,
            "class": "FakeTokenizer",
            "chat_template_sha256": "5" * 64,
            "original_pad_token_id": None,
            "effective_pad_token_id": 1,
            "eos_token_id": 2,
        },
        "qlora": {**validator.QLORA_CONTRACT,
                  "trainable_parameters": 12, "total_parameters": 100},
        "training": {
            **training_config,
            "resumed": False,
            "resume_checkpoint": None,
            "train_metrics": {"train_loss": 1.0},
            "evaluation_metrics": {"eval_loss": 0.5},
            "trainer_state": trainer_state,
        },
        "runtime": {
            "python": "test",
            "packages": {"torch": "test"},
            "cuda_runtime": "test",
            "visible_gpu_count": 1,
            "gpu_name": "test",
            "gpu_compute_capability": [12, 0],
            "gpu_total_memory": 100,
            "peak_allocated_memory": 50,
            "peak_reserved_memory": 75,
        },
        "artifacts": {
            "files": artifacts,
            "files_sha256": validator.canonical_sha256(artifacts),
            "adapter_config_sha256": _binding(
                root / "adapter" / "adapter_config.json")["sha256"],
        },
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **false_authority,
    }
    manifest = {**body, "manifest_sha256": validator.canonical_sha256(body)}
    (root / "manifest.json").write_bytes(
        validator.canonical_bytes(manifest, pretty=True))
    _publish_immutable(root)
    return {
        "manifest": manifest,
        "corpus_binding": corpus_binding,
        "fit_binding": fit_binding,
        "fit_manifest": {
            "source_split": split,
            "tokenizer": {"original_pad_token_id": None},
        },
        "base_binding": base_binding,
        "selection": selection,
        "split": split,
    }


@pytest.mark.parametrize("modern_evaluation", [False, True])
def test_full_packet_composition_fails_closed_and_stays_non_authoritative(
        tmp_path, monkeypatch, modern_evaluation):
    packet = tmp_path / "packet"
    fixture = _write_full_packet(
        packet, modern_evaluation=modern_evaluation)
    records = [{"record_id": "train"}, {"record_id": "eval"}]
    monkeypatch.setattr(
        validator, "validate_corpus",
        lambda *args, **kwargs: (records, fixture["corpus_binding"]),
    )
    monkeypatch.setattr(
        validator, "validate_fit_probe",
        lambda *args, **kwargs: (
            fixture["fit_binding"], fixture["fit_manifest"]),
    )
    monkeypatch.setattr(
        validator, "validate_base_snapshot",
        lambda *args, **kwargs: {"files": 1, "weight_shards": 1},
    )
    monkeypatch.setattr(
        validator, "validate_implementation", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        validator, "replay_tokenizer_selection",
        lambda *args, **kwargs: ({
            "class": "FakeTokenizer",
            "chat_template_sha256": "5" * 64,
            "effective_pad_token_id": 1,
            "eos_token_id": 2,
        }, fixture["selection"], fixture["split"]),
    )
    monkeypatch.setattr(
        validator, "validate_adapter",
        lambda *args, **kwargs: {"tensor_count": 2, "tensor_elements": 12},
    )

    result = validator.validate_training_packet(
        packet,
        expected_manifest_sha256=fixture["manifest"]["manifest_sha256"],
        corpus_dir=tmp_path / "corpus",
        expected_corpus_manifest_sha256="b" * 64,
        fit_probe_dir=tmp_path / "fit",
        expected_fit_probe_manifest_sha256="2" * 64,
        base_snapshot_dir=tmp_path / "base",
        role=validator.THOUGHT_ROLE,
        base_repository="example/base",
        base_revision="4" * 40,
        implementation_repo=tmp_path,
        expected_implementation_commit="5" * 40,
        expected_implementation_tree="6" * 40,
    )

    assert result["manifest_sha256"] == fixture["manifest"]["manifest_sha256"]
    assert result["optimizer_updates"] == 1
    assert all(result[key] is False for key in validator.AUTHORITY_FIELDS)

    manifest_path = packet / "manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text())
    manifest["judge_authority"] = True
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    manifest["manifest_sha256"] = validator.canonical_sha256(body)
    manifest_path.write_bytes(validator.canonical_bytes(manifest, pretty=True))
    manifest_path.chmod(0o444)
    with pytest.raises(ValueError, match="judge_authority"):
        validator.validate_training_packet(
            packet,
            expected_manifest_sha256=manifest["manifest_sha256"],
            corpus_dir=tmp_path / "corpus",
            expected_corpus_manifest_sha256="b" * 64,
            fit_probe_dir=tmp_path / "fit",
            expected_fit_probe_manifest_sha256="2" * 64,
            base_snapshot_dir=tmp_path / "base",
            role=validator.THOUGHT_ROLE,
            base_repository="example/base",
            base_revision="4" * 40,
            implementation_repo=tmp_path,
            expected_implementation_commit="5" * 40,
            expected_implementation_tree="6" * 40,
        )


def test_terminal_epoch_metric_replay_rejects_missing_duplicate_and_drift():
    state = {
        "log_history": [
            {"eval_loss": 0.5, "eval_runtime": 2.0, "step": 3},
        ],
    }
    assert validator._terminal_epoch_evaluation_metrics(
        state, expected_global_step=3) == {
            "eval_loss": 0.5,
            "eval_runtime": 2.0,
        }

    with pytest.raises(ValueError, match="exactly one terminal"):
        validator._terminal_epoch_evaluation_metrics(
            {"log_history": []}, expected_global_step=3)
    with pytest.raises(ValueError, match="exactly one terminal"):
        validator._terminal_epoch_evaluation_metrics(
            {"log_history": [*state["log_history"], *state["log_history"]]},
            expected_global_step=3,
        )
    with pytest.raises(ValueError, match="finite"):
        validator._terminal_epoch_evaluation_metrics(
            {"log_history": [{"eval_loss": float("inf"), "step": 3}]},
            expected_global_step=3,
        )
    with pytest.raises(ValueError, match="drifted"):
        validator._require_terminal_epoch_evaluation_metrics(
            {"eval_loss": 0.6, "eval_runtime": 2.0},
            state,
            expected_global_step=3,
        )
