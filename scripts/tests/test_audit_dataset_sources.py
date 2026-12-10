"""Audit tools must resolve the live strict-C corpus or fail loudly."""

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_consolidate_snapshot", ROOT / "scripts" / "consolidate_snapshot.py"
)
assert SPEC is not None and SPEC.loader is not None
CONSOLIDATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONSOLIDATE)


def test_snapshot_uses_current_corpus_when_legacy_gold_is_absent(
    tmp_path, monkeypatch
):
    verified = tmp_path / "strict_c_pipeline" / "data" / "verified"
    verified.mkdir(parents=True)
    row = {"quadruplet": {"topic": "fixture"}}
    (verified / "dataset.json").write_text(
        json.dumps({"schema_version": 2, "samples": [row]}),
        encoding="utf-8",
    )
    english_verified = (
        tmp_path / "english_meaning_pipeline" / "data" / "verified"
    )
    english_verified.mkdir(parents=True)
    english_row = {"instruction": "fixture", "response": "valid"}
    (english_verified / "high_fidelity_eng_gold.json").write_text(
        json.dumps({"schema_version": 2, "samples": [english_row]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(CONSOLIDATE, "_REPO_ROOT", str(tmp_path))
    monkeypatch.delenv("AUDIT_DATASET", raising=False)

    CONSOLIDATE.consolidate()

    snapshot = json.loads(
        (tmp_path / "c-mod1.json").read_text(encoding="utf-8")
    )
    assert snapshot["metadata"]["total_c_samples"] == 1
    assert snapshot["metadata"]["total_eng_samples"] == 1
    assert snapshot["datasets"]["strict_c"] == [row]
    assert snapshot["datasets"]["english_meaning"] == [english_row]


def test_snapshot_refuses_to_publish_without_a_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(CONSOLIDATE, "_REPO_ROOT", str(tmp_path))
    monkeypatch.delenv("AUDIT_DATASET", raising=False)

    with pytest.raises(FileNotFoundError, match="no strict-C audit dataset"):
        CONSOLIDATE.consolidate()


def _write_c_source(root):
    verified = root / "strict_c_pipeline" / "data" / "verified"
    verified.mkdir(parents=True)
    (verified / "dataset.json").write_text(
        json.dumps([{"quadruplet": {"topic": "fixture"}}]),
        encoding="utf-8",
    )


def test_snapshot_refuses_missing_english_source_before_writing(
    tmp_path, monkeypatch
):
    _write_c_source(tmp_path)
    output = tmp_path / "c-mod1.json"
    sentinel = b'{"existing": true}\n'
    output.write_bytes(sentinel)
    monkeypatch.setattr(CONSOLIDATE, "_REPO_ROOT", str(tmp_path))
    monkeypatch.delenv("AUDIT_DATASET", raising=False)

    with pytest.raises(FileNotFoundError, match="English snapshot source"):
        CONSOLIDATE.consolidate()

    assert output.read_bytes() == sentinel


def test_snapshot_refuses_empty_english_source_before_writing(
    tmp_path, monkeypatch
):
    _write_c_source(tmp_path)
    english_verified = (
        tmp_path / "english_meaning_pipeline" / "data" / "verified"
    )
    english_verified.mkdir(parents=True)
    (english_verified / "high_fidelity_eng_gold.json").write_text(
        json.dumps({"schema_version": 2, "samples": []}),
        encoding="utf-8",
    )
    output = tmp_path / "c-mod1.json"
    sentinel = b'{"existing": true}\n'
    output.write_bytes(sentinel)
    monkeypatch.setattr(CONSOLIDATE, "_REPO_ROOT", str(tmp_path))
    monkeypatch.delenv("AUDIT_DATASET", raising=False)

    with pytest.raises(ValueError, match="English snapshot source is empty"):
        CONSOLIDATE.consolidate()

    assert output.read_bytes() == sentinel
