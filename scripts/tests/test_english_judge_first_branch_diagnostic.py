"""Tests for the protected-free English-judge first-branch diagnostic."""

from __future__ import annotations

import json
import math
from pathlib import Path
import stat
import sys

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import english_judge_first_branch_diagnostic as diagnostic  # noqa: E402


def _record(
    layer: str,
    passed: bool,
    sequence: list[int],
    target_digit: str,
    *,
    suffix: str = "a",
) -> dict:
    return {
        "record_id": f"{layer}-{str(passed).lower()}-{suffix}",
        "layer": layer,
        "expected": {"passed": passed},
        "target_sha256": target_digit * 64,
        "input_ids": [7, 8, *sequence],
        "labels": [-100, -100, *sequence],
    }


def _records() -> list[dict]:
    return [
        _record("semantic", False, [20, 30, 99], "1"),
        _record("semantic", True, [20, 31, 99], "2"),
        _record("adversarial", False, [40, 50, 60], "3"),
        _record("adversarial", True, [40, 51, 61], "4"),
    ]


def test_contract_finds_first_distinct_token_per_layer():
    contract = diagnostic.derive_first_branch_contract(_records())

    assert contract["schema"] == diagnostic.CONTRACT_SCHEMA
    assert contract["records"] == 4
    assert contract["unique_target_count"] == 4
    assert contract["layers"] == {
        "adversarial": {
            "common_prefix_tokens": 1,
            "false_branch_token_id": 50,
            "false_records": 1,
            "false_scored_tokens": 3,
            "false_target_sha256": "3" * 64,
            "true_branch_token_id": 51,
            "true_records": 1,
            "true_scored_tokens": 3,
            "true_target_sha256": "4" * 64,
        },
        "semantic": {
            "common_prefix_tokens": 1,
            "false_branch_token_id": 30,
            "false_records": 1,
            "false_scored_tokens": 3,
            "false_target_sha256": "1" * 64,
            "true_branch_token_id": 31,
            "true_records": 1,
            "true_scored_tokens": 3,
            "true_target_sha256": "2" * 64,
        },
    }


def test_contract_requires_one_target_sequence_per_layer_and_class():
    records = _records()
    records.append(_record(
        "semantic", False, [20, 32, 99], "5", suffix="second"))

    with pytest.raises(ValueError, match="exactly one target"):
        diagnostic.derive_first_branch_contract(records)


def test_contract_rejects_identical_pass_fail_sequences():
    records = _records()
    records[1] = _record("semantic", True, [20, 30, 99], "2")

    with pytest.raises(ValueError, match="do not diverge"):
        diagnostic.derive_first_branch_contract(records)


def test_branch_examples_stop_before_class_revealing_token():
    records = _records()
    contract = diagnostic.derive_first_branch_contract(records)

    examples = diagnostic.prepare_branch_examples(records, contract)

    semantic_false = next(
        item for item in examples
        if item["layer"] == "semantic" and item["passed"] is False)
    assert semantic_false == {
        "layer": "semantic",
        "passed": False,
        "prefix_input_ids": [7, 8, 20],
        "correct_token_id": 30,
        "alternate_token_id": 31,
    }
    assert 30 not in semantic_false["prefix_input_ids"]
    assert 99 not in semantic_false["prefix_input_ids"]


def test_branch_examples_reject_token_drift():
    records = _records()
    contract = diagnostic.derive_first_branch_contract(records)
    records[0]["input_ids"][3] = 77
    records[0]["labels"][3] = 77

    with pytest.raises(ValueError, match="branch token drifted"):
        diagnostic.prepare_branch_examples(records, contract)


def test_observation_summary_keeps_full_and_pairwise_metrics_separate():
    summary = diagnostic.summarize_observations([
        {
            "layer": "semantic",
            "passed": False,
            "full_vocabulary_nll": 0.4,
            "two_branch_nll": 0.2,
            "top1_correct": True,
            "pairwise_outcome": "correct",
        },
        {
            "layer": "semantic",
            "passed": True,
            "full_vocabulary_nll": 0.8,
            "two_branch_nll": 0.6,
            "top1_correct": False,
            "pairwise_outcome": "tie",
        },
        {
            "layer": "adversarial",
            "passed": False,
            "full_vocabulary_nll": 0.2,
            "two_branch_nll": 0.1,
            "top1_correct": True,
            "pairwise_outcome": "correct",
        },
        {
            "layer": "adversarial",
            "passed": True,
            "full_vocabulary_nll": 1.0,
            "two_branch_nll": 0.7,
            "top1_correct": False,
            "pairwise_outcome": "incorrect",
        },
    ])

    assert summary["overall"] == {
        "records": 4,
        "mean_full_vocabulary_nll": pytest.approx(0.6),
        "mean_two_branch_nll": pytest.approx(0.4),
        "top1_correct": 2,
        "top1_accuracy": pytest.approx(0.5),
        "pairwise_correct": 2,
        "pairwise_ties": 1,
        "pairwise_accuracy": pytest.approx(0.5),
    }
    assert sorted(summary["strata"]) == [
        "adversarial:passed=false",
        "adversarial:passed=true",
        "semantic:passed=false",
        "semantic:passed=true",
    ]


def test_observation_summary_requires_all_four_strata():
    with pytest.raises(ValueError, match="four layer/pass strata"):
        diagnostic.summarize_observations([{
            "layer": "semantic",
            "passed": True,
            "full_vocabulary_nll": 0.2,
            "two_branch_nll": 0.1,
            "top1_correct": True,
            "pairwise_outcome": "correct",
        }])


def test_observation_summary_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="finite"):
        diagnostic.summarize_observations([{
            "layer": "semantic",
            "passed": True,
            "full_vocabulary_nll": math.inf,
            "two_branch_nll": 0.1,
            "top1_correct": True,
            "pairwise_outcome": "correct",
        }])


def test_report_publication_is_self_digested_immutable_and_no_clobber(
        tmp_path):
    output = tmp_path / "report.json"
    body = {
        "schema": diagnostic.REPORT_SCHEMA,
        "mode": diagnostic.MODE,
        "non_authoritative": True,
        "row_identifiers_published": False,
        "row_bodies_published": False,
        "generation_performed": False,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **{key: False for key in diagnostic.AUTHORITY_FIELDS},
    }

    report = diagnostic.publish_report(output, body)

    observed = json.loads(output.read_text(encoding="utf-8"))
    assert observed == report
    assert report["report_sha256"] == diagnostic.canonical_sha256(body)
    assert stat.S_IMODE(output.stat().st_mode) == 0o444
    with pytest.raises(FileExistsError):
        diagnostic.publish_report(output, body)


def test_report_publication_rejects_authority_and_row_material(tmp_path):
    body = {
        "schema": diagnostic.REPORT_SCHEMA,
        "mode": diagnostic.MODE,
        "non_authoritative": True,
        "row_identifiers_published": False,
        "row_bodies_published": False,
        "generation_performed": False,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **{key: False for key in diagnostic.AUTHORITY_FIELDS},
    }
    authoritative = {**body, "judge_authority": True}
    with pytest.raises(ValueError, match="judge_authority"):
        diagnostic.publish_report(tmp_path / "authority.json", authoritative)

    row_bearing = {**body, "nested": {"record_id": "must-not-publish"}}
    with pytest.raises(ValueError, match="row-level key"):
        diagnostic.publish_report(tmp_path / "row.json", row_bearing)


def test_implementation_binding_must_match_named_commit(tmp_path, monkeypatch):
    script = tmp_path / "diagnostic.py"
    script.write_bytes(b"committed payload\n")
    identity = {"commit": "1" * 40, "tree": "2" * 40}
    monkeypatch.setattr(
        diagnostic.validator, "_git_output",
        lambda *_args: b"different payload\n",
    )

    with pytest.raises(ValueError, match="implementation blob drifted"):
        diagnostic._committed_file_binding(
            "scripts/diagnostic.py", script, identity)

    monkeypatch.setattr(
        diagnostic.validator, "_git_output",
        lambda *_args: b"committed payload\n",
    )
    binding = diagnostic._committed_file_binding(
        "scripts/diagnostic.py", script, identity)
    assert binding["path"] == "scripts/diagnostic.py"
    assert binding["byte_length"] == len(b"committed payload\n")


class _ReachedDiagnosticBoundary(RuntimeError):
    """Stop before any real packet replay or model loading in this fixture."""


def _diagnostic_snapshot(tmp_path, *, cached=False, fault=None):
    import os

    revision = "a" * 40
    root = tmp_path / "cache" / "snapshots" / revision if cached else tmp_path / revision
    root.mkdir(parents=True)
    shard = "model-00001-of-00001.safetensors"
    index = "model.safetensors.index.json"
    payloads = {
        shard: b"synthetic bytes, never loaded",
        index: json.dumps({"weight_map": {"synthetic_tensor": shard}}).encode(),
    }
    for name, raw in payloads.items():
        if cached:
            blobs = root.parent.parent / "blobs"
            blobs.mkdir(exist_ok=True)
            target = blobs / name
            target.write_bytes(raw)
            (root / name).symlink_to(target)
        else:
            (root / name).write_bytes(raw)
    if fault in {"traversal", "absolute", "nested"}:
        unsafe = {
            "traversal": "../outside.safetensors",
            "absolute": str(tmp_path / "outside.safetensors"),
            "nested": "nested/" + shard,
        }[fault]
        (root / index).write_text(json.dumps({"weight_map": {"w": unsafe}}))
    elif fault == "malformed":
        (root / index).write_text("{")
    elif fault == "extra_index":
        (root / "other.index.json").write_text("{}")
    elif fault == "alternate_weights":
        (root / "pytorch_model.bin").write_bytes(b"not a checkpoint")
    elif fault in {"symlink", "fifo"}:
        (root / shard).unlink()
        if fault == "symlink":
            outside = tmp_path / "outside.safetensors"
            outside.write_bytes(b"outside synthetic payload")
            (root / shard).symlink_to(outside)
        else:
            if not hasattr(os, "mkfifo"):
                pytest.skip("native FIFO fixture unavailable")
            os.mkfifo(root / shard)
    return root


def _diagnostic_boundary_args(tmp_path, root, monkeypatch):
    from types import SimpleNamespace

    args = SimpleNamespace(
        base_snapshot_dir=str(root), packet_dir=str(tmp_path / "packet"),
        expected_manifest_sha256="1" * 64, corpus_dir=str(tmp_path / "corpus"),
        fit_probe_dir=str(tmp_path / "fit"), implementation_repo=str(tmp_path),
        validate_only=True,
    )
    manifest = {
        "role": diagnostic.SEMANTIC_ROLE,
        "base_model": {"repository": "synthetic/base", "revision": "a" * 40},
        "source_corpus": {"manifest": {"manifest_sha256": "2" * 64}},
        "fit_probe": {"manifest_sha256": "3" * 64},
        "implementation": {"commit": "4" * 40, "tree": "5" * 40},
    }
    monkeypatch.setattr(diagnostic, "_packet_manifest", lambda *_: (tmp_path, manifest))
    monkeypatch.setattr(diagnostic, "_parse_args", lambda *_: args)

    def packet_replay(*_args, **_kwargs):
        raise _ReachedDiagnosticBoundary("packet validation")

    def model_load(path, **kwargs):
        assert Path(path) == root
        assert kwargs["local_files_only"] is True
        assert kwargs["trust_remote_code"] is False
        assert kwargs.get("use_safetensors") is True
        raise _ReachedDiagnosticBoundary("model loading")

    monkeypatch.setattr(diagnostic.validator, "validate_training_packet", packet_replay)
    monkeypatch.setattr(diagnostic.fit, "validate_package_versions", lambda: {})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(device_count=lambda: 1, is_bf16_supported=lambda: True,
                             reset_peak_memory_stats=lambda: None),
        bfloat16=object(),
    ))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=object()))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_load),
        BitsAndBytesConfig=lambda **_kwargs: object(),
    ))
    return args


def _enter_diagnostic_boundary(entry, args):
    if entry == "prepare":
        diagnostic._prepare_authenticated_examples(args)
    elif entry == "validate-only":
        diagnostic.main([])
    else:
        diagnostic._score_examples(args, [])


@pytest.mark.parametrize("entry", ["prepare", "validate-only", "score"])
@pytest.mark.parametrize("fault", [
    "traversal", "absolute", "nested", "malformed", "extra_index",
    "alternate_weights", "symlink", "fifo",
])
def test_diagnostic_checkpoint_preflight_refuses_before_downstream(
        tmp_path, monkeypatch, entry, fault):
    root = _diagnostic_snapshot(tmp_path, fault=fault)
    args = _diagnostic_boundary_args(tmp_path, root, monkeypatch)
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *arguments, **keywords):
        if name in {"torch", "peft", "transformers"}:
            pytest.fail("unsafe snapshot reached model-stack import")
        return original_import(name, *arguments, **keywords)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match="checkpoint index"):
        _enter_diagnostic_boundary(entry, args)


@pytest.mark.parametrize("entry", ["prepare", "validate-only", "score"])
@pytest.mark.parametrize("cached", [False, True])
def test_diagnostic_checkpoint_preflight_preserves_direct_and_hub_layouts(
        tmp_path, monkeypatch, entry, cached):
    root = _diagnostic_snapshot(tmp_path, cached=cached)
    args = _diagnostic_boundary_args(tmp_path, root, monkeypatch)
    with pytest.raises(_ReachedDiagnosticBoundary):
        _enter_diagnostic_boundary(entry, args)


@pytest.mark.parametrize("entry", ["prepare", "validate-only"])
def test_diagnostic_authenticates_packet_before_index_preflight(
        tmp_path, monkeypatch, entry):
    root = _diagnostic_snapshot(tmp_path)
    args = _diagnostic_boundary_args(tmp_path, root, monkeypatch)

    def refuse_packet(*_args):
        raise ValueError("unauthenticated packet envelope")

    def premature_index(*_args):
        pytest.fail("read base index before authenticating packet envelope")

    monkeypatch.setattr(diagnostic, "_packet_manifest", refuse_packet)
    monkeypatch.setattr(diagnostic.fit, "validate_snapshot_weight_index", premature_index)
    with pytest.raises(ValueError, match="unauthenticated packet envelope"):
        _enter_diagnostic_boundary(entry, args)
