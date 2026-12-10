"""Replay identity controls; fake conversion does not establish admission."""
import asyncio
import importlib
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from checkpoint_metadata import CheckpointMetadataError
from continuation_inputs import snapshot_replayed_jsonl
from src_root_loader import activate_src_root


@pytest.fixture
def formal_english_inputs(tmp_path, monkeypatch):
    activate_src_root("english_meaning_pipeline")
    engine = importlib.import_module("src.verification.engine")
    converter = importlib.import_module("src.generation.converter").convert_english_to_jsonl
    oracle = engine._load_logic_oracle()
    from english_families import ENGLISH_FAMILIES
    from family_contract import render_oracle_family_triplet

    family = next(f for f in ENGLISH_FAMILIES if f.__name__ == "family_modus_ponens")
    raw = family(0, 0)
    sample = render_oracle_family_triplet(
        raw, family_name=family.__name__, global_index=0, complexity=0)
    check = oracle.bind_family_sample(
        raw["_check"], sample["instruction"], sample["thought"], sample["response"],
        family_name=family.__name__, global_index=0, complexity=0)
    verifier = engine.VerificationEngine(api_key="offline", base_url="http://judge.test")
    forbidden = AsyncMock(side_effect=AssertionError("replay fixture cannot call a judge"))
    monkeypatch.setattr(verifier, "_llm_judge", forbidden)
    monkeypatch.setattr(verifier, "_judge_thought", forbidden)
    monkeypatch.setattr(verifier.adv_judge, "judge_adversarial", forbidden)
    verification = asyncio.run(verifier.verify_english_response(
        sample["instruction"], sample["response"], thought=sample["thought"], check=check))
    assert verification["success"] is True
    forbidden.assert_not_called()
    source, prebuilt = tmp_path / "formal.json", tmp_path / "formal.jsonl"
    source.write_text(json.dumps([
        {"sample": {**sample, "_check": check}, "verification": verification}]))
    report = converter(str(source), str(prebuilt), require_verification=True)
    assert report["written_rows"] == 1
    return source, prebuilt, converter


def test_real_formal_english_replay_accepts(formal_english_inputs):
    source, prebuilt, converter = formal_english_inputs
    expected = prebuilt.read_bytes()
    with snapshot_replayed_jsonl(source, prebuilt, converter) as held:
        with held.converted.open_binary() as stream:
            assert stream.read() == expected


@pytest.mark.parametrize("field", ["instruction", "thought", "response"])
def test_real_formal_english_replay_rejects_source_tamper(formal_english_inputs, field):
    source, prebuilt, converter = formal_english_inputs
    rows = json.loads(source.read_text())
    rows[0]["sample"][field] += " Changed after verification."
    source.write_text(json.dumps(rows))
    with pytest.raises(CheckpointMetadataError, match="differs"):
        with snapshot_replayed_jsonl(source, prebuilt, converter):
            pytest.fail("tampered formal source was yielded")


def test_real_formal_english_replay_rejects_target_tamper(formal_english_inputs):
    source, prebuilt, converter = formal_english_inputs
    row = json.loads(prebuilt.read_text())
    row["response"] += " Changed after conversion."
    prebuilt.write_text(json.dumps(row) + "\n")
    with pytest.raises(CheckpointMetadataError, match="differs"):
        with snapshot_replayed_jsonl(source, prebuilt, converter):
            pytest.fail("tampered target was yielded")


def _convert(source, output, *, require_verification):
    assert require_verification is True
    rows = json.loads(Path(source).read_text())
    Path(output).write_bytes(b"".join(
        json.dumps(row).encode() + b"\n" for row in rows))

def _inputs(tmp_path):
    rows = [{"instruction": "A", "response": "one"},
            {"instruction": "B", "response": "two"}]
    source, prebuilt = tmp_path / "source.json", tmp_path / "input.jsonl"
    source.write_text(json.dumps(rows))
    _convert(source, prebuilt, require_verification=True)
    return source, prebuilt


def test_replay_preserves_inputs_and_yields_held_bytes(tmp_path):
    source, prebuilt = _inputs(tmp_path)
    original = prebuilt.read_bytes()
    with snapshot_replayed_jsonl(source, prebuilt, _convert) as held:
        with held.converted.open_binary() as stream:
            assert stream.read() == original
        assert held.converted.source_path == str(prebuilt)
    assert prebuilt.read_bytes() == original


@pytest.mark.parametrize("change", ["edit", "reorder", "duplicate", "missing", "space"])
def test_replay_rejects_nonidentical_prebuilt(tmp_path, change):
    source, prebuilt = _inputs(tmp_path)
    lines = prebuilt.read_bytes().splitlines(keepends=True)
    changed = {
        "edit": b"".join(lines).replace(b"one", b"wrong"),
        "reorder": b"".join(reversed(lines)),
        "duplicate": b"".join(lines + lines[:1]),
        "missing": lines[0],
        "space": b" " + b"".join(lines),
    }[change]
    prebuilt.write_bytes(changed)
    with pytest.raises(CheckpointMetadataError, match="differs"):
        with snapshot_replayed_jsonl(source, prebuilt, _convert):
            pytest.fail("mismatched input was yielded")
    assert prebuilt.read_bytes() == changed


@pytest.mark.parametrize("value", [False, 1, "true", None])
def test_replay_rejects_weakened_verification(tmp_path, value):
    source, prebuilt = _inputs(tmp_path)
    with pytest.raises(ValueError, match="requires"):
        with snapshot_replayed_jsonl(
            source, prebuilt, _convert,
            converter_kwargs={"require_verification": value},
        ):
            pytest.fail("unverified replay was yielded")


def test_replay_rejects_prebuilt_replacement_during_conversion(tmp_path):
    source, prebuilt = _inputs(tmp_path)

    def replacing_converter(src, dst, **kwargs):
        _convert(src, dst, **kwargs)
        replacement = tmp_path / "replacement.jsonl"
        replacement.write_bytes(prebuilt.read_bytes())
        replacement.replace(prebuilt)

    with pytest.raises(CheckpointMetadataError):
        with snapshot_replayed_jsonl(source, prebuilt, replacing_converter):
            pytest.fail("replaced input was yielded")
