"""Tests for governed full-role English-judge QLoRA training."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_english_judge_qlora_training as training  # noqa: E402


def _canonical_bytes(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_binding(path: Path) -> dict:
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
    }


def _corpus_binding() -> dict:
    return {
        "manifest": {
            "sha256": "1" * 64,
            "byte_length": 100,
            "manifest_sha256": "2" * 64,
        },
        "corpus": {
            "sha256": "3" * 64,
            "byte_length": 200,
            "records": 40,
            "records_sha256": "4" * 64,
            "file_name": "thought.sft.jsonl",
        },
        "source_count": 20,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
    }


def _write_fit_packet(root: Path, corpus_binding: dict) -> tuple[Path, str]:
    root.mkdir()
    adapter = root / "adapter_model.safetensors"
    adapter.write_bytes(b"adapter")
    adapter_binding = {
        "path": adapter.name,
        **_file_binding(adapter),
    }
    body = {
        "schema": "english-judge-qlora-fit-probe-v1",
        "non_authoritative": True,
        "role": training.THOUGHT_ROLE,
        "mode": "bounded_fit_probe",
        "implementation": {
            "commit": "5" * 40,
            "tree": "6" * 40,
        },
        "source_corpus": corpus_binding,
        "source_split": {
            "schema": "english-judge-fit-probe-source-split-v1",
            "modulus": 20,
            "evaluation_residue": 0,
        },
        "selection": {
            "full_corpus": {
                "records": corpus_binding["corpus"]["records"],
                "sequence_tokens_max": 512,
            },
        },
        "base_model": {
            "repository": "example/base",
            "revision": "7" * 40,
            "files_sha256": "8" * 64,
        },
        "tokenizer": {
            "max_seq_length": 2048,
            "assistant_prefix_masked": True,
            "assistant_target_exact": True,
            "truncation_allowed": False,
        },
        "qlora": dict(training.QLORA_CONTRACT),
        "training": {
            "max_steps": 2,
            "train_metrics": {"train_loss": 1.5},
            "evaluation_metrics": {"eval_loss": 1.25},
        },
        "runtime": {"visible_gpu_count": 1},
        "artifacts": {
            "files": [adapter_binding],
            "files_sha256": _canonical_sha256([adapter_binding]),
        },
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        "training_run_authority": False,
        "historical_execution_authority": False,
        "judge_authority": False,
        "model_authority": False,
        "certificate_authority": False,
        "capability_authority": False,
        "promotion_authority": False,
    }
    manifest = {**body, "manifest_sha256": _canonical_sha256(body)}
    manifest_path = root / "manifest.json"
    manifest_path.write_bytes(
        json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
    for path in root.iterdir():
        path.chmod(0o444)
    root.chmod(0o555)
    return root, manifest["manifest_sha256"]


def test_fit_packet_validation_replays_bindings_and_false_authority(tmp_path):
    corpus_binding = _corpus_binding()
    packet, digest = _write_fit_packet(tmp_path / "fit", corpus_binding)

    observed = training.validate_fit_probe_packet(
        packet,
        expected_manifest_sha256=digest,
        role=training.THOUGHT_ROLE,
        base_repository="example/base",
        base_revision="7" * 40,
        corpus_binding=corpus_binding,
        eval_modulus=20,
        max_seq_length=2048,
    )

    assert observed["manifest_sha256"] == digest
    assert observed["manifest_file"]["sha256"] == _file_binding(
        packet / "manifest.json")["sha256"]
    assert observed["authority"] is False


def test_full_run_gate_requires_saved_tokenizer_replay_evidence(tmp_path):
    corpus_binding = _corpus_binding()
    packet, digest = _write_fit_packet(tmp_path / "fit", corpus_binding)

    with pytest.raises(ValueError, match="lacks required saved-tokenizer"):
        training.validate_fit_probe_packet(
            packet,
            expected_manifest_sha256=digest,
            role=training.THOUGHT_ROLE,
            base_repository="example/base",
            base_revision="7" * 40,
            corpus_binding=corpus_binding,
            eval_modulus=20,
            max_seq_length=2048,
            corpus_records=[],
        )


def test_fit_packet_validation_rejects_authority_and_artifact_drift(tmp_path):
    corpus_binding = _corpus_binding()
    packet, digest = _write_fit_packet(tmp_path / "fit", corpus_binding)
    manifest_path = packet / "manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text())
    manifest["judge_authority"] = True
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    manifest["manifest_sha256"] = _canonical_sha256(body)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    manifest_path.chmod(0o444)

    with pytest.raises(ValueError, match="judge_authority"):
        training.validate_fit_probe_packet(
            packet,
            expected_manifest_sha256=manifest["manifest_sha256"],
            role=training.THOUGHT_ROLE,
            base_repository="example/base",
            base_revision="7" * 40,
            corpus_binding=corpus_binding,
            eval_modulus=20,
            max_seq_length=2048,
        )

    manifest_path.chmod(0o644)
    manifest["judge_authority"] = False
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    manifest["manifest_sha256"] = _canonical_sha256(body)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    manifest_path.chmod(0o444)
    (packet / "adapter_model.safetensors").chmod(0o644)
    (packet / "adapter_model.safetensors").write_bytes(b"tampered")
    (packet / "adapter_model.safetensors").chmod(0o444)

    with pytest.raises(ValueError, match="artifact inventory drifted"):
        training.validate_fit_probe_packet(
            packet,
            expected_manifest_sha256=manifest["manifest_sha256"],
            role=training.THOUGHT_ROLE,
            base_repository="example/base",
            base_revision="7" * 40,
            corpus_binding=corpus_binding,
            eval_modulus=20,
            max_seq_length=2048,
        )


def test_work_directory_requires_exact_immutable_run_config(tmp_path):
    work = tmp_path / "work"
    config = {
        "schema": training.RUN_CONFIG_SCHEMA,
        "role": training.THOUGHT_ROLE,
        "seed": 7,
    }

    binding = training.initialize_or_validate_work_directory(
        work, config, resume=False)

    config_path = work / "run-config.json"
    assert stat.S_IMODE(config_path.stat().st_mode) == 0o444
    assert binding["sha256"] == _file_binding(config_path)["sha256"]
    training.initialize_or_validate_work_directory(work, config, resume=True)
    with pytest.raises(ValueError, match="run config drifted"):
        training.initialize_or_validate_work_directory(
            work, {**config, "seed": 8}, resume=True)
    with pytest.raises(FileExistsError, match="work directory"):
        training.initialize_or_validate_work_directory(
            work, config, resume=False)


def test_checkpoint_seal_and_resume_validation_are_exact(tmp_path):
    trainer_dir = tmp_path / "work" / "trainer"
    checkpoint = trainer_dir / "checkpoint-12"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 12}) + "\n")

    manifest = training.seal_checkpoint(
        checkpoint, run_config_sha256="9" * 64, global_step=12)
    binding = training.validate_resume_checkpoint(
        trainer_dir,
        checkpoint,
        expected_manifest_sha256=manifest["manifest_sha256"],
        run_config_sha256="9" * 64,
    )

    assert binding["global_step"] == 12
    assert binding["manifest_sha256"] == manifest["manifest_sha256"]
    for path in checkpoint.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o444

    weights = checkpoint / "adapter_model.safetensors"
    weights.chmod(0o644)
    weights.write_bytes(b"changed")
    weights.chmod(0o444)
    with pytest.raises(ValueError, match="checkpoint inventory drifted"):
        training.validate_resume_checkpoint(
            trainer_dir,
            checkpoint,
            expected_manifest_sha256=manifest["manifest_sha256"],
            run_config_sha256="9" * 64,
        )


def test_checkpoint_validation_rejects_path_escape(tmp_path):
    trainer_dir = tmp_path / "trainer"
    trainer_dir.mkdir()
    outside = tmp_path / "checkpoint-1"
    outside.mkdir()

    with pytest.raises(ValueError, match="direct child"):
        training.validate_resume_checkpoint(
            trainer_dir,
            outside,
            expected_manifest_sha256="a" * 64,
            run_config_sha256="b" * 64,
        )


def test_expected_optimizer_updates_uses_ceiling_accumulation():
    assert training.expected_optimizer_updates(9, 4, 1) == 3
    assert training.expected_optimizer_updates(8, 4, 2) == 4


def _balanced_records(records_per_stratum=3):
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


def test_stratum_round_robin_is_seeded_and_balances_every_update():
    records = _balanced_records()
    ordered, binding = training.stratum_round_robin_order(
        records, seed=17, gradient_accumulation_steps=4)
    repeated, repeated_binding = training.stratum_round_robin_order(
        list(reversed(records)), seed=17, gradient_accumulation_steps=4)
    changed, changed_binding = training.stratum_round_robin_order(
        records, seed=18, gradient_accumulation_steps=4)

    assert ordered == repeated
    assert binding == repeated_binding
    assert [record["record_id"] for record in ordered] != [
        record["record_id"] for record in changed]
    assert binding != changed_binding
    assert binding["schema"] == training.STRATUM_ORDER_SCHEMA
    assert binding["optimizer_groups"] == 3
    assert binding["records_per_stratum"] == 3
    for index in range(0, len(ordered), 4):
        assert {record["stratum"] for record in ordered[index:index + 4]} == {
            "adversarial:passed=false",
            "adversarial:passed=true",
            "semantic:passed=false",
            "semantic:passed=true",
        }
    _contract_order, contract = training.stratum_round_robin_order(
        _balanced_records(2), seed=23, gradient_accumulation_steps=4)
    assert contract["dataset_record_ids_sha256"] == (
        "e1253187b715f345271bdca4a2914c0d051222b954c52a1e044bade045035d04")
    assert contract["optimizer_group_strata_sha256"] == (
        "a93112561f2012141eeb3b591a42e44c8db424631075e7373fb9854718b9dbd4")


def test_stratum_round_robin_rejects_unbalanced_or_misaligned_inputs():
    records = _balanced_records()
    with pytest.raises(ValueError, match="equal stratum counts"):
        training.stratum_round_robin_order(
            records[:-1], seed=17, gradient_accumulation_steps=4)
    with pytest.raises(ValueError, match="multiple of the stratum count"):
        training.stratum_round_robin_order(
            records, seed=17, gradient_accumulation_steps=6)
    with pytest.raises(ValueError, match="record IDs are not unique"):
        training.stratum_round_robin_order(
            [*records, dict(records[0])],
            seed=17,
            gradient_accumulation_steps=4,
        )


def test_validate_only_uses_live_balanced_selection(monkeypatch):
    records = _balanced_records(2)
    evaluation = [dict(record) for record in records[:4]]
    split = {"schema": "test-split", "modulus": 20}
    monkeypatch.setattr(
        training.fit, "tokenize_records",
        lambda tokenizer, values, maximum: list(values),
    )
    monkeypatch.setattr(
        training.fit, "split_source_disjoint",
        lambda values, role, modulus: (list(values), evaluation, split),
    )
    args = training.argparse.Namespace(
        max_seq_length=2048,
        role=training.SEMANTIC_ROLE,
        eval_modulus=20,
        train_sampling_strategy=training.STRATUM_ROUND_ROBIN,
        seed=23,
        gradient_accumulation_steps=4,
        learning_rate=0.00005,
    )

    prepared = training.prepare_training_selection(object(), records, args)
    summary = training.validate_only_summary(
        args,
        tokenized=prepared[0],
        training_records=prepared[1],
        evaluation_records=prepared[2],
        split_binding=prepared[3],
        sampling_binding=prepared[4],
        fit_binding={"manifest_sha256": "a" * 64},
        base_binding={
            "repository": "example/base",
            "revision": "b" * 40,
            "files_sha256": "c" * 64,
            "total_bytes": 100,
        },
    )

    assert summary["schema"] == training.BALANCED_RUN_CONFIG_SCHEMA
    assert summary["selection"]["sampling"] == prepared[4]
    assert summary["training"] == {
        "seed": 23,
        "gradient_accumulation_steps": 4,
        "learning_rate": 0.00005,
        "train_sampling_strategy": training.STRATUM_ROUND_ROBIN,
        "evaluation_strategy": training.EVALUATION_STRATEGY,
        "evaluation_metrics_source": training.TERMINAL_EVALUATION_SOURCE,
        "trainer_sampling_strategy": "sequential",
    }


def test_training_arguments_keywords_match_pinned_transformers_contract():
    from transformers import TrainingArguments

    source = ast.parse(Path(training.__file__).read_text("utf-8"))
    calls = [
        node for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TrainingArguments"
    ]
    assert len(calls) == 1
    keywords = {keyword.arg for keyword in calls[0].keywords
                if keyword.arg is not None}
    supported = set(inspect.signature(TrainingArguments).parameters)
    assert keywords <= supported
    assert "train_sampling_strategy" in keywords
    assert "group_by_length" not in keywords

    explicit_evaluate_calls = [
        node for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "evaluate"
    ]
    assert explicit_evaluate_calls == []


@pytest.mark.parametrize("module", [training, training.fit])
def test_adapter_save_call_passes_a_string_path(tmp_path, module):
    """Execute only the real save-call expression with an inert fake adapter."""
    source = ast.parse(Path(module.__file__).read_text("utf-8"))
    calls = [node for node in ast.walk(source)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "save_pretrained"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "model"]
    assert len(calls) == 1
    observed = []
    model = SimpleNamespace(save_pretrained=lambda *a, **kw: observed.append((a, kw)))
    destination = tmp_path / "adapter"
    expression = ast.fix_missing_locations(ast.Expression(body=calls[0]))
    eval(compile(expression, module.__file__, "eval"),
         {"model": model, "adapter_dir": destination})
    assert observed == [((str(destination),), {"safe_serialization": True})]
    assert not destination.exists()


@pytest.mark.parametrize("output_dir", [None, "", 0, []])
def test_checkpoint_callback_rejects_missing_output_dir(monkeypatch, output_dir):
    monkeypatch.setattr(training, "seal_checkpoint",
                        lambda *a, **kw: pytest.fail("sealed without an output directory"))
    callback = training._checkpoint_callback("a" * 64)
    with pytest.raises(ValueError, match="nonempty output_dir"):
        callback.on_save(SimpleNamespace(output_dir=output_dir),
                         SimpleNamespace(global_step=12), object())


def test_checkpoint_callback_keeps_seal_and_control_semantics(tmp_path):
    checkpoint = tmp_path / "checkpoint-12"
    checkpoint.mkdir()
    (checkpoint / "adapter_model.safetensors").write_bytes(b"synthetic weights")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 12}))
    callback = training._checkpoint_callback("a" * 64)
    control = object()
    assert callback.on_save(SimpleNamespace(output_dir=str(tmp_path)),
                            SimpleNamespace(global_step=12), control) is control
    manifest = json.loads((checkpoint / "checkpoint-manifest.json").read_text())
    assert manifest["global_step"] == 12
    training.validate_resume_checkpoint(
        tmp_path, checkpoint, expected_manifest_sha256=manifest["manifest_sha256"],
        run_config_sha256="a" * 64,
    )


def test_terminal_epoch_metrics_are_reused_once_and_strip_step():
    state = SimpleNamespace(log_history=[
        {"loss": 1.0, "step": 1},
        {"eval_loss": 0.25, "eval_runtime": 3.0, "step": 2},
    ])

    assert training._terminal_epoch_evaluation_metrics(
        state, expected_global_step=2) == {
            "eval_loss": 0.25,
            "eval_runtime": 3.0,
        }

    state.log_history.append(
        {"eval_loss": 0.25, "eval_runtime": 3.1, "step": 2})
    with pytest.raises(ValueError, match="exactly one terminal"):
        training._terminal_epoch_evaluation_metrics(
            state, expected_global_step=2)


def test_terminal_epoch_metrics_reject_missing_or_nonfinite_loss():
    with pytest.raises(ValueError, match="exactly one terminal"):
        training._terminal_epoch_evaluation_metrics(
            SimpleNamespace(log_history=[]), expected_global_step=2)
    with pytest.raises(ValueError, match="exactly one terminal"):
        training._terminal_epoch_evaluation_metrics(
            SimpleNamespace(log_history=[
                {"eval_loss": 0.25, "step": 1},
            ]),
            expected_global_step=2,
        )
    with pytest.raises(ValueError, match="not finite"):
        training._terminal_epoch_evaluation_metrics(
            SimpleNamespace(log_history=[
                {"eval_loss": float("inf"), "step": 2},
            ]),
            expected_global_step=2,
        )


def test_parse_args_requires_explicit_resume_pair_and_absent_output(tmp_path):
    common = [
        "--corpus-dir", str(tmp_path / "corpus"),
        "--role", training.THOUGHT_ROLE,
        "--base-repository", "example/base",
        "--base-revision", "7" * 40,
        "--model-cache-dir", str(tmp_path / "cache"),
        "--fit-probe-dir", str(tmp_path / "fit"),
        "--fit-probe-manifest-sha256", "8" * 64,
        "--work-dir", str(tmp_path / "work"),
        "--output-dir", str(tmp_path / "output"),
    ]
    with pytest.raises(SystemExit):
        training._parse_args([
            *common,
            "--resume-checkpoint", str(tmp_path / "checkpoint-1"),
        ])

    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(SystemExit):
        training._parse_args(common)
