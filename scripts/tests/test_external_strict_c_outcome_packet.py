"""Hostile tests for the sealed outcome translation packet."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from external_strict_c_benchmark import canonical_sha256, read_json_file
import external_strict_c_outcome as selection
import external_strict_c_outcome_packet as packet


REPO_ROOT = Path(__file__).resolve().parents[2]


def _artifacts():
    source, seal, _evidence = selection.load_sealed_selection_artifacts(REPO_ROOT)
    translations = packet.build_translation_document(source, seal)
    return source, seal, translations


def test_translation_document_closes_exact_balanced_join() -> None:
    source, seal, translations = _artifacts()
    assert packet.validate_translation_document(
        translations, source, seal
    ) == translations
    assert [case["upstream_task_id"] for case in translations["cases"]] == list(
        selection.EXPECTED_SELECTED_TASK_IDS
    )
    assert packet.translation_summary(translations)["case_count"] == 16
    assert {
        family: sum(case["family"] == family for case in translations["cases"])
        for family in packet.EXPECTED_FAMILIES
    } == packet.EXPECTED_FAMILIES


def test_tracked_translation_bytes_and_git_lineage_are_pinned() -> None:
    source, seal, translations, evidence = (
        packet.load_sealed_translation_artifacts(REPO_ROOT)
    )
    assert len(source["rows"]) == 16
    assert seal["case_count"] == 16
    assert len(translations["cases"]) == 16
    assert (
        evidence["translations"]["sha256"]
        == packet.SEALED_TRANSLATIONS_SHA256
    )
    assert evidence["translation_git_lineage"]["treatment_artifacts_at_parent"] == 0


def test_translation_replay_rejects_any_case_drift() -> None:
    source, seal, translations = _artifacts()
    drifted = copy.deepcopy(translations)
    drifted["cases"][0]["instruction"] += " changed"
    with pytest.raises(ValueError, match="explicit source"):
        packet.validate_translation_document(drifted, source, seal)


def test_materialized_testbenches_bind_every_upstream_vector() -> None:
    source, seal, translations = _artifacts()
    cases = packet.materialize_cases(source, seal, translations)
    assert len(cases) == 16
    for case in cases:
        testbench = case["quadruplet"]["testbench"]
        for index, vector in enumerate(case["source_vectors"]):
            assert (
                f"upstream-vector {index:03d} {canonical_sha256(vector)}"
                in testbench
            )
        assert case["function"] in testbench
        assert case["reference_code"] != case["known_bad_code"]


def test_translated_packet_is_disjoint_from_real_external_v1() -> None:
    source, seal, translations = _artifacts()
    cases = packet.materialize_cases(source, seal, translations)
    external_v1 = read_json_file(
        REPO_ROOT
        / "docs/reports/external_strict_c_benchmark_20260818/certificate.json"
    )
    scan = packet.scan_external_v1_disjointness(cases, external_v1)
    assert set(scan.values()) == {0}


def test_training_scan_rejects_instruction_symbol_code_and_skeleton() -> None:
    source, seal, translations = _artifacts()
    cases = packet.materialize_cases(source, seal, translations)
    clean = packet.scan_training_disjointness(
        cases, [{"instruction": "unrelated", "response": "unrelated"}]
    )
    assert all(
        value == 0 for key, value in clean.items() if key.endswith("_hits")
    )

    with pytest.raises(ValueError, match="overlaps training"):
        packet.scan_training_disjointness(
            cases,
            [{
                "instruction": cases[0]["quadruplet"]["instruction"],
                "response": "unrelated",
            }],
        )
    with pytest.raises(ValueError, match="overlaps training"):
        packet.scan_training_disjointness(
            cases,
            [{
                "instruction": "unrelated",
                "response": cases[0]["quadruplet"]["code"],
            }],
        )
