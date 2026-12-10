"""Publication-seam integration tests for Strict-C holdout disjointness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from strict_c_admission_envelope import build_admission_envelope
from strict_c_holdout_guard import StrictCHoldoutOverlapError
from verified_dataset_io import load_verified_dataset, write_verified_dataset


REPO_ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
)


def _held_row() -> dict[str, object]:
    rows = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    assert isinstance(rows, list)
    return rows[0]


def test_shared_writer_rejects_overlap_and_preserves_existing_output(tmp_path):
    output = tmp_path / "dataset.json"
    original = [{"value": "preserve"}]
    write_verified_dataset(output, original)
    before = output.read_bytes()
    with pytest.raises(StrictCHoldoutOverlapError, match="exact fingerprint"):
        write_verified_dataset(output, [_held_row()])
    assert output.read_bytes() == before
    assert load_verified_dataset(output) == original
    publication_temps = [
        path
        for path in tmp_path.glob("*.tmp")
        if not path.name.startswith(".verified-dataset-")
    ]
    assert not publication_temps


def test_admission_envelope_rejects_overlap_before_hashing():
    with pytest.raises(StrictCHoldoutOverlapError, match="exact fingerprint"):
        build_admission_envelope(
            [_held_row()],
            {"run_contract": {}, "checkpoint": {}},
        )


def test_non_c_rows_retain_generic_writer_and_envelope_behavior(tmp_path):
    rows = [{"sample": {"instruction": "P therefore Q", "response": "Q"}}]
    output = tmp_path / "english.json"
    write_verified_dataset(output, rows)
    assert load_verified_dataset(output) == rows
    envelope = build_admission_envelope(
        rows,
        {"run_contract": {}, "checkpoint": {}},
    )
    assert envelope["samples"] == rows
