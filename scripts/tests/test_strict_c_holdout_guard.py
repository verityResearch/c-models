"""Hostile tests for the ongoing Strict-C holdout identity guard."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re

import pytest

import strict_c_holdout_guard as guard


REPO_ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
)
CERTIFICATE = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.cert.json"
)


def _rows() -> list[dict[str, object]]:
    value = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    assert isinstance(value, list)
    return value


def _skeleton_variant(row: dict[str, object]) -> dict[str, object]:
    varied = copy.deepcopy(row)
    quad = varied["quadruplet"]
    assert isinstance(quad, dict)
    quad["instruction"] = str(quad["instruction"]) + " Fresh wording."
    quad["testbench"] = str(quad["testbench"]) + "\n/* fresh */\n"
    quad["code"] = re.sub(
        r"\d+",
        lambda match: str(int(match.group(0)) + 7),
        str(quad["code"]),
    )
    return varied


def test_canonical_catalog_replays_pinned_case_evidence():
    catalog = guard.load_canonical_strict_c_holdout_catalog()
    assert catalog.dataset_sha256 == guard.PINNED_HOLDOUT_DATASET_SHA256
    assert catalog.certificate_sha256 == guard.PINNED_HOLDOUT_CERTIFICATE_SHA256
    assert catalog.row_count == 100
    assert len(catalog.exact_case_ids) == 100
    assert len(catalog.skeleton_case_ids) == 100
    assert sum(
        len(records)
        for records in catalog.embedded_prefix_case_ids.values()
    ) == 100


def test_canonical_rows_are_detached_after_full_catalog_replay():
    rows, catalog = guard.load_canonical_strict_c_holdout_rows()
    expected = _rows()

    assert rows == expected
    assert len(rows) == catalog.row_count == 100
    rows[0]["quadruplet"]["instruction"] = "mutated"
    assert expected[0]["quadruplet"]["instruction"] != "mutated"


def test_exact_holdout_row_is_rejected_without_exposing_code():
    row = _rows()[0]
    case_id = str(row["case_id"])
    with pytest.raises(
        guard.StrictCHoldoutOverlapError,
        match=rf"exact fingerprint.*{re.escape(case_id)}",
    ) as caught:
        guard.assert_strict_c_holdout_disjoint([row], source="training")
    assert str(row["quadruplet"]["code"]) not in str(caught.value)


def test_normalized_skeleton_variant_is_rejected():
    varied = _skeleton_variant(_rows()[0])
    with pytest.raises(
        guard.StrictCHoldoutOverlapError,
        match=r"code skeleton.*protected case",
    ):
        guard.assert_strict_c_holdout_disjoint([varied], source="training")


def test_mutation_reference_code_is_scanned():
    held = _rows()[0]
    held_quad = held["quadruplet"]
    assert isinstance(held_quad, dict)
    row = {
        "quadruplet": {
            "instruction": "Repair a new implementation.",
            "code": "int novel(int x) { return x ^ 85; }",
            "original_code": held_quad["code"],
            "testbench": "int main(void) { return 0; }",
        }
    }
    with pytest.raises(
        guard.StrictCHoldoutOverlapError,
        match=r"original_code.*code skeleton",
    ):
        guard.assert_strict_c_holdout_disjoint([row], source="mutation")


def test_structurally_new_code_passes_and_reports_scan_counts():
    row = {
        "quadruplet": {
            "instruction": "Implement a novel byte mixer.",
            "code": "int novel_mix(int x) { return (x ^ 85) + 3; }",
            "testbench": "int main(void) { return 0; }",
        }
    }
    result = guard.assert_strict_c_holdout_disjoint([row], source="training")
    assert result.scanned_rows == 1
    assert result.scanned_code_fields == 1
    assert result.catalog_rows == 100


def test_numeric_verifier_code_metadata_is_not_treated_as_c():
    row = {
        "quadruplet": {
            "instruction": "Implement a novel byte mixer.",
            "code": "int novel_mix(int x) { return (x ^ 85) + 3; }",
            "testbench": "int main(void) { return 0; }",
        },
        "verification": {
            "exit_code": 0,
            "si_code": 1,
        },
    }
    result = guard.assert_strict_c_holdout_disjoint([row], source="training")
    assert result.scanned_code_fields == 1


def test_rendered_sft_response_code_is_scanned():
    held = _rows()[0]
    held_quad = held["quadruplet"]
    assert isinstance(held_quad, dict)
    row = {
        "instruction": "Implement a fresh function.",
        "response": (
            "<think>\nA bounded derivation.\n</think>\n"
            + str(held_quad["code"])
        ),
    }
    with pytest.raises(
        guard.StrictCHoldoutOverlapError,
        match=r"response.*code skeleton",
    ):
        guard.assert_strict_c_holdout_disjoint([row], source="rendered SFT")


def test_rendered_preference_and_fenced_prompt_code_are_scanned():
    held = _rows()[0]
    held_quad = held["quadruplet"]
    assert isinstance(held_quad, dict)
    safe = "int novel(int x) { return x + 9; }"
    preference = {
        "prompt": f"Repair this program:\n\n```c\n{held_quad['code']}\n```",
        "chosen": f"<think>\nRepair.\n</think>\n{safe}",
        "rejected": f"<think>\nRepair.\n</think>\n{safe[:-1]} - 1; }}",
    }
    with pytest.raises(
        guard.StrictCHoldoutOverlapError,
        match=r"prompt.*code skeleton",
    ):
        guard.assert_strict_c_holdout_disjoint(
            [preference], source="rendered preference"
        )


def test_rendered_non_c_reasoning_row_does_not_activate_catalog():
    row = {
        "instruction": "If P then Q. P. What follows?",
        "response": "<think>\nApply modus ponens.\n</think>\nQ",
    }
    result = guard.assert_strict_c_holdout_disjoint(
        [row], source="English training"
    )
    assert result.scanned_code_fields == 0
    assert result.catalog_rows == 0


def test_pinned_dataset_byte_drift_fails_closed(tmp_path):
    dataset = tmp_path / "strict_c.json"
    certificate = tmp_path / "strict_c.cert.json"
    dataset.write_bytes(HOLDOUT.read_bytes() + b"\n")
    certificate.write_bytes(CERTIFICATE.read_bytes())
    with pytest.raises(
        guard.StrictCHoldoutCatalogError,
        match=r"dataset SHA-256 mismatch",
    ):
        guard.load_strict_c_holdout_catalog(
            dataset,
            certificate,
            expected_dataset_sha256=guard.PINNED_HOLDOUT_DATASET_SHA256,
            expected_certificate_sha256=guard.PINNED_HOLDOUT_CERTIFICATE_SHA256,
            expected_rows=100,
        )


def test_duplicate_certificate_key_fails_before_catalog_use(tmp_path):
    dataset = tmp_path / "strict_c.json"
    certificate = tmp_path / "strict_c.cert.json"
    dataset.write_bytes(HOLDOUT.read_bytes())
    raw = CERTIFICATE.read_text(encoding="utf-8")
    raw = raw.replace(
        '"schema_version": 2,',
        '"schema_version": 2, "schema_version": 2,',
        1,
    )
    certificate.write_text(raw, encoding="utf-8")
    certificate_sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    with pytest.raises(
        guard.StrictCHoldoutCatalogError,
        match=r"duplicate JSON key",
    ):
        guard.load_strict_c_holdout_catalog(
            dataset,
            certificate,
            expected_dataset_sha256=guard.PINNED_HOLDOUT_DATASET_SHA256,
            expected_certificate_sha256=certificate_sha256,
            expected_rows=100,
        )


def test_hardlinked_catalog_file_fails_closed(tmp_path):
    dataset = tmp_path / "strict_c.json"
    alias = tmp_path / "strict_c.alias.json"
    certificate = tmp_path / "strict_c.cert.json"
    dataset.write_bytes(HOLDOUT.read_bytes())
    os.link(dataset, alias)
    certificate.write_bytes(CERTIFICATE.read_bytes())
    with pytest.raises(
        guard.StrictCHoldoutCatalogError,
        match=r"singly linked regular file",
    ):
        guard.load_strict_c_holdout_catalog(
            dataset,
            certificate,
            expected_dataset_sha256=guard.PINNED_HOLDOUT_DATASET_SHA256,
            expected_certificate_sha256=guard.PINNED_HOLDOUT_CERTIFICATE_SHA256,
            expected_rows=100,
        )
