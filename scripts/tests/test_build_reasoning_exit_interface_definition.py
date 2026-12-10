"""Tests for the exact reasoning-exit experiment-definition builder."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat

import pytest

import build_reasoning_exit_interface_definition as builder


def _architecture() -> dict[str, object]:
    return {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 1,
        "n_kv_heads": 4,
        "seq_len": 128,
        "rope_theta": 10000.0,
        "d_ff": 64,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }


def _digest(label: str) -> str:
    fixed = {
        "legacy_exclusion": builder.experiment.LEGACY_SCALE7000_CORPUS_SHA256,
        "external_v1_certificate": (
            builder.experiment.EXTERNAL_V1_CERTIFICATE_SHA256
        ),
        "protected_holdout_manifest": (
            builder.experiment.PROTECTED_HOLDOUT_CERTIFICATE_SHA256
        ),
    }
    return fixed.get(label, hashlib.sha256(label.encode("utf-8")).hexdigest())


def test_build_definition_derives_equal_geometry_and_fixed_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: list[str] = []

    def fake_binding(path: Path, *, label: str) -> dict[str, object]:
        observed.append(label)
        return {
            "path": os.fspath(tmp_path / f"{label}.bin"),
            "byte_length": 1,
            "sha256": _digest(label),
        }

    rows = [
        {
            "instruction": f"instruction {index}",
            "response": f"<think>reason {index}</think>answer {index}",
            "pair_id": f"pair-{index}",
            "semantic_ir_sha256": f"{index + 1:064x}",
        }
        for index in range(5)
    ]
    monkeypatch.setattr(builder, "snapshot_binding", fake_binding)
    monkeypatch.setattr(
        builder,
        "_base_bundle",
        lambda *_args, **_kwargs: (_architecture(), object()),
    )
    monkeypatch.setattr(builder, "_held_paired_rows", lambda *_a, **_k: rows)
    monkeypatch.setattr(
        builder.experiment,
        "shifted_supervised_token_count",
        lambda *_args, **_kwargs: 137,
    )
    monkeypatch.setattr(
        builder.experiment, "_verify_source_state", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        builder.experiment, "_verify_artifacts", lambda *_a, **_k: None
    )

    inputs = {
        name: tmp_path / name
        for name in (
            "checkpoint",
            "tokenizer_path",
            "training_jsonl",
            "tokenizer_manifest",
            "canonical_jsonl",
            "diverse_jsonl",
            "semantic_source",
            "pair_manifest",
            "paired_data_certificate",
            "legacy_exclusion",
            "external_v1_certificate",
            "fresh_external_certificate",
            "protected_holdout_manifest",
        )
    }
    definition = builder.build_definition(
        repo_root=tmp_path,
        source_revision="a" * 40,
        **inputs,
    )

    training = definition["experiment"]["training"]
    assert training["epochs"] == 12
    assert training["batch_size"] == 4
    assert training["updates"] == 24
    assert training["shifted_supervised_tokens_per_arm"] == 137
    assert definition["datasets"]["canonical"]["row_count"] == 5
    assert definition["experiment"]["arm_orders"]["11"] == [
        "joint",
        "interface",
        "exit",
        "control",
    ]
    assert set(observed) == {
        "checkpoint",
        "sidecar",
        "tokenizer",
        "training_jsonl",
        "tokenizer_manifest",
        "canonical",
        "diverse_interface",
        "semantic_source",
        "pair_manifest",
        "paired_data_certificate",
        "legacy_exclusion",
        "external_v1_certificate",
        "fresh_external_certificate",
        "protected_holdout_manifest",
    }


def test_snapshot_binding_is_exact_and_rejects_hardlinks(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"bound bytes\n")
    binding = builder.snapshot_binding(source, label="source")
    assert binding == {
        "path": os.fspath(source),
        "byte_length": 12,
        "sha256": hashlib.sha256(b"bound bytes\n").hexdigest(),
    }

    alias = tmp_path / "alias.bin"
    os.link(source, alias)
    with pytest.raises(ValueError, match="singly linked"):
        builder.snapshot_binding(source, label="source")


def test_publish_definition_is_0400_and_never_overwrites(tmp_path: Path) -> None:
    output = tmp_path / "definition.json"
    payload = b'{"schema_version":1}\n'
    builder.publish_definition(output, payload)
    assert output.read_bytes() == payload
    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o400
    assert os.lstat(output).st_nlink == 1
    with pytest.raises(FileExistsError):
        builder.publish_definition(output, b"different\n")
    assert output.read_bytes() == payload


def test_output_must_be_outside_source_checkout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside the Git checkout"):
        builder._output_path(tmp_path / "definition.json", repo_root=tmp_path)


def test_definition_bytes_are_stable_and_end_with_newline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = {"answer": 42}
    monkeypatch.setattr(
        builder.experiment,
        "validate_definition_document",
        lambda value: dict(value),
    )
    first = builder.definition_bytes(document)
    second = builder.definition_bytes(document)
    assert first == second == b'{\n  "answer": 42\n}\n'
