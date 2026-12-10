"""Tests for replayable protected-disjoint English training lineage."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import admit_english_candidates as admission  # noqa: E402
import english_diagnostic_exclusions as exclusions  # noqa: E402
import english_training_lineage as lineage  # noqa: E402
import generate_english_candidates as generator  # noqa: E402
from holdout_v2_builder_common import (  # noqa: E402
    read_regular_records_binding,
)
from verified_dataset_io import write_verified_dataset_atomic  # noqa: E402


def _fixture(tmp_path: Path):
    root = tmp_path / "candidates"
    source, _stats = generator.write_candidates_file(
        root,
        1,
        3,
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
    return output, rows, dataset_binding, diagnostic_set


def test_training_lineage_replays_source_rows_and_exclusions(tmp_path):
    _output, rows, dataset_binding, diagnostic_set = _fixture(tmp_path)

    manifest = lineage.build_training_lineage(
        rows, dataset_binding, diagnostic_set
    )

    assert manifest["schema"] == lineage.LINEAGE_SCHEMA
    assert manifest["dataset"]["rows"] == 2
    assert manifest["sample_fingerprint_count"] == 2
    assert manifest["semantic_key_count"] == 2
    assert manifest["source_coordinate_count"] == 2
    assert manifest["complexity_counts"] == {"0": 2}
    assert manifest["structural_key_count"] >= 1
    assert manifest["structural_inverse_simpson_numerator"] == 4
    assert manifest["structural_inverse_simpson_denominator"] >= 2
    assert manifest["all_rows_oracle_verified"] is True
    assert manifest["all_rows_semantically_classifiable"] is True
    assert manifest["all_rows_diagnostic_disjoint"] is True
    assert manifest["diagnostic_exclusions_sha256"] == \
        diagnostic_set.binding_sha256
    assert manifest["source_shards"][0]["selected_rows"] == 2
    assert manifest["source_shards"][0]["file_name"] == \
        "english_candidates_0001.jsonl"
    assert "path" not in manifest["source_shards"][0]
    assert lineage.validate_training_lineage(
        manifest, rows, dataset_binding, diagnostic_set
    ) == manifest


@pytest.mark.parametrize("field,message", [
    ("source_fingerprints", "overlaps a diagnostic fingerprint"),
    ("source_coordinates", "overlaps a diagnostic source coordinate"),
])
def test_training_lineage_rejects_explicit_diagnostic_overlap(tmp_path, field, message):
    _output, rows, dataset_binding, diagnostic_set = _fixture(tmp_path)
    sample = lineage._sample_payload(rows[0], "fixture")
    overlap = (generator.candidate_fingerprint(sample) if field == "source_fingerprints"
               else lineage.source_coordinate(sample))
    # Inject a matching exclusion into the held set to exercise each consumer gate.
    contaminated = replace(diagnostic_set, **{
        field: frozenset(getattr(diagnostic_set, field)) | {overlap}})
    with pytest.raises(ValueError, match=message):
        lineage.build_training_lineage(rows, dataset_binding, contaminated)


@pytest.mark.parametrize("missing", ["--exclude-pilot", "--diagnostic-source-corpus"])
def test_training_lineage_cli_requires_both_exclusion_inputs(monkeypatch, capsys, missing):
    args = ["english_training_lineage.py", "--training-corpus", "unused",
            "--output", "unused-output"]
    remaining = ("--diagnostic-source-corpus" if missing == "--exclude-pilot"
                 else "--exclude-pilot")
    args += [remaining, "unused-evidence"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as stopped:
        lineage.main()
    assert stopped.value.code == 2
    assert missing in capsys.readouterr().err


def test_training_lineage_rejects_manifest_or_row_drift(tmp_path):
    _output, rows, dataset_binding, diagnostic_set = _fixture(tmp_path)
    manifest = lineage.build_training_lineage(
        rows, dataset_binding, diagnostic_set
    )
    drifted_manifest = copy.deepcopy(manifest)
    drifted_manifest["family_counts"] = {}
    with pytest.raises(ValueError, match="does not replay"):
        lineage.validate_training_lineage(
            drifted_manifest, rows, dataset_binding, diagnostic_set
        )

    drifted_rows = copy.deepcopy(rows)
    drifted_rows[0]["verification"]["source"][
        "diagnostic_exclusions_sha256"
    ] = "0" * 64
    with pytest.raises(ValueError, match="exclusion binding is stale"):
        lineage.build_training_lineage(
            drifted_rows, dataset_binding, diagnostic_set
        )


def test_training_lineage_cli_publishes_exclusively(tmp_path):
    output, rows, _dataset_binding, diagnostic_set = _fixture(tmp_path)
    pilot = next(
        path for path in diagnostic_set.input_paths if path.name == "pilot.json"
    )
    source = next(
        path
        for path in diagnostic_set.input_paths
        if path.name == "english_candidates_0001.jsonl"
    )
    manifest_path = tmp_path / "lineage.json"

    old_argv = sys.argv
    try:
        sys.argv = [
            "english_training_lineage.py",
            "--training-corpus", str(output),
            "--exclude-pilot", str(pilot),
            "--diagnostic-source-corpus", str(source),
            "--output", str(manifest_path),
        ]
        lineage.main()
    finally:
        sys.argv = old_argv

    value = json.loads(manifest_path.read_text())
    assert value["dataset"]["rows"] == len(rows)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        old_argv = sys.argv
        try:
            sys.argv = [
                "english_training_lineage.py",
                "--training-corpus", str(output),
                "--exclude-pilot", str(pilot),
                "--diagnostic-source-corpus", str(source),
                "--output", str(manifest_path),
            ]
            lineage.main()
        finally:
            sys.argv = old_argv
