"""Tests for protected-free English judge SFT corpus derivation."""

from __future__ import annotations

import copy
import hashlib
import json
import stat
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import admit_english_candidates as admission  # noqa: E402
import build_english_judge_training_corpus as builder  # noqa: E402
import english_diagnostic_exclusions as exclusions  # noqa: E402
import english_training_lineage as lineage  # noqa: E402
import generate_english_candidates as generator  # noqa: E402
from holdout_v2_builder_common import (  # noqa: E402
    read_regular_records_binding,
)
from verified_dataset_io import write_verified_dataset_atomic  # noqa: E402


def _fixture(tmp_path: Path):
    source_root = tmp_path / "candidates"
    source, _stats = generator.write_candidates_file(
        source_root,
        1,
        5,
        source="families",
        family_balance="registry",
        complexity=0,
    )
    candidates = [
        json.loads(line) for line in source.read_text().splitlines()
    ]
    cases = [{"source_fingerprint": candidates[0]["fingerprint"]}]
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({
        "schema": "english-judge-diagnostic-pilot-v2",
        "non_authoritative": True,
        "cases_sha256": exclusions.canonical_sha256(cases),
        "cases": cases,
    }), encoding="utf-8")
    seed = tmp_path / "seed.json"
    output = tmp_path / "training.json"
    audit = tmp_path / "audit.jsonl"
    write_verified_dataset_atomic(seed, [])
    assert admission.main([
        "--seed", str(seed),
        "--out", str(output),
        "--source", str(source),
        "--max-new", "0",
        "--audit-log", str(audit),
        "--exclude-pilot", str(pilot),
        "--diagnostic-source-corpus", str(source),
    ]) == 0
    rows, dataset_binding = read_regular_records_binding(output)
    diagnostic_set = exclusions.load_diagnostic_exclusion_set(
        [pilot], [source], generator.candidate_fingerprint
    )
    manifest = lineage.build_training_lineage(
        rows, dataset_binding, diagnostic_set)
    manifest_path = tmp_path / "lineage.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return output, rows, dataset_binding, manifest, manifest_path


def test_builds_exact_prompt_role_specific_records(tmp_path):
    _output, rows, dataset_binding, manifest, _manifest_path = _fixture(
        tmp_path)

    semantic, thought, derived = builder.build_training_corpora(
        rows, manifest, dataset_binding)

    assert len(semantic) == 16
    assert len(thought) == 12
    assert derived["protected_fixture_consumed"] is False
    assert derived["scored_failure_rows_consumed"] is False
    assert derived["training_run_authority"] is False
    assert derived["model_authority"] is False
    assert derived["source_count"] == 4
    assert {record["layer"] for record in semantic} == {
        "semantic", "adversarial"}
    assert {record["layer"] for record in thought} == {"thought"}
    assert len({record["record_id"] for record in semantic + thought}) == 28
    for record in semantic + thought:
        assert record["schema"] == builder.RECORD_SCHEMA
        assert len(record["marker"]) == 16
        assert [message["role"] for message in record["messages"]] == [
            "system", "user", "assistant"]
        target = record["messages"][-1]["content"]
        assert json.loads(target) == record["expected"]
        assert hashlib.sha256(target.encode()).hexdigest() == \
            record["target_sha256"]
        assert target.startswith("{") and target.endswith("}")


def test_portable_lineage_rejects_row_manifest_and_dataset_drift(tmp_path):
    _output, rows, dataset_binding, manifest, _manifest_path = _fixture(
        tmp_path)
    assert builder.validate_portable_lineage(
        manifest, rows, dataset_binding)["samples"]

    drifted_rows = copy.deepcopy(rows)
    drifted_rows[0]["response"] += " drift"
    with pytest.raises(ValueError, match="fingerprint is stale"):
        builder.validate_portable_lineage(
            manifest, drifted_rows, dataset_binding)

    drifted_manifest = copy.deepcopy(manifest)
    drifted_manifest["unexpected"] = True
    with pytest.raises(ValueError, match="keys are not exact"):
        builder.validate_portable_lineage(
            drifted_manifest, rows, dataset_binding)

    drifted_binding = dict(dataset_binding)
    drifted_binding["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="dataset binding drifted"):
        builder.validate_portable_lineage(
            manifest, rows, drifted_binding)


def test_cli_publishes_immutable_files_without_overwrite(tmp_path):
    output, _rows, _dataset_binding, _manifest, manifest_path = _fixture(
        tmp_path)
    destination = tmp_path / "derived"
    old_argv = sys.argv
    try:
        sys.argv = [
            "build_english_judge_training_corpus.py",
            "--training-corpus", str(output),
            "--training-lineage", str(manifest_path),
            "--output-dir", str(destination),
        ]
        builder.main()
    finally:
        sys.argv = old_argv

    expected = {
        builder.SEMANTIC_FILENAME,
        builder.THOUGHT_FILENAME,
        builder.MANIFEST_FILENAME,
    }
    assert {path.name for path in destination.iterdir()} == expected
    for path in destination.iterdir():
        status = path.stat()
        assert stat.S_ISREG(status.st_mode)
        assert status.st_nlink == 1
        assert stat.S_IMODE(status.st_mode) == 0o444
    manifest = json.loads(
        (destination / builder.MANIFEST_FILENAME).read_text())
    assert manifest["corpora"]["semantic_adversarial"]["records"] == 16
    assert manifest["corpora"]["thought"]["records"] == 12

    with pytest.raises(FileExistsError, match="output directory"):
        old_argv = sys.argv
        try:
            sys.argv = [
                "build_english_judge_training_corpus.py",
                "--training-corpus", str(output),
                "--training-lineage", str(manifest_path),
                "--output-dir", str(destination),
            ]
            builder.main()
        finally:
            sys.argv = old_argv
