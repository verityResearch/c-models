"""Tests for the fail-closed Strict-C holdout-v2 certificate builder."""

from __future__ import annotations

import json

import pytest

import build_holdout_v2_strict_c as builder
from supplemental_families import SUPPLEMENTAL_FAMILIES
from strict_c_family_authority import (
    canonical_sha256,
    family_case,
    supplemental_family_case,
)


def _rows():
    return [{
        "case_id": f"c-{family:02d}-{index:02d}",
        "family": f"family-{family:02d}",
        "quadruplet": {
            "instruction": f"Implement f_{family}_{index}.",
            "code": "int f(int x) { return x + 1; }",
            "testbench": "int main(void) { return f(1) != 2; }",
        },
    } for family in range(10) for index in range(10)]


def _supplemental_indices():
    return [
        index for index, family in enumerate(SUPPLEMENTAL_FAMILIES)
        if family.__name__.startswith("held_")
    ]


def _supplemental_rows():
    indices = _supplemental_indices()
    assert len(indices) == 4
    return [
        supplemental_family_case(registry_index, sample_index, 0)[0]
        for registry_index in indices
        for sample_index in range(8)
    ]


def _admit(_verifier, _quad, require_citation=False):
    assert require_citation is False
    return {"admitted": True, "verification": {"success": True}}


def _kills(_verifier, _quad):
    return {"mutation_outcomes": {
        mutation: {
            "killed": True,
            "conclusive": True,
            "failure_kind": "testbench_rejection",
        } for mutation in builder.MUTATION_CATALOG
    }}


def _training():
    return [([{
        "family": "training identity",
        "instruction": "Implement a separate training function.",
        "code": "int training(int x) { return x - 1; }",
        "testbench": "int main(void) { return training(2) != 1; }",
    }], "b" * 64)]


def test_build_certificate_binds_all_rows_and_evidence():
    rows = _rows()
    certificate = builder.build_certificate(
        rows, "a" * 64, object(), training_corpora=_training(),
        admission_fn=_admit, mutation_fn=_kills)

    assert certificate["mutation_catalog"] == list(builder.MUTATION_CATALOG)
    assert len(certificate["entries"]) == 100
    entry = certificate["entries"][0]
    assert entry["reference_admission"]["evidence_sha256"] == \
        builder.canonical_sha256(entry["reference_admission"]["evidence"])
    assert entry["oracle"]["sha256"] == \
        builder.canonical_sha256(entry["oracle"]["evidence"])
    assert [item["id"] for item in entry["mutations"]] == \
        list(builder.MUTATION_CATALOG)


def test_build_supplemental_certificate_uses_dedicated_contract():
    rows = _supplemental_rows()
    certificate = builder.build_supplemental_certificate(
        rows, "a" * 64, object(), training_corpora=_training(),
        admission_fn=_admit, mutation_fn=_kills)

    assert certificate["schema_version"] == 3
    assert certificate["kind"] == "validity_breadth_supplemental"
    assert len(certificate["entries"]) == 32
    assert certificate["generator_family_group_profile"] == \
        "strict-c-generator-family-group-v1"
    assert len(certificate["generator_family_groups"]) == 4


def test_full_holdout_contract_does_not_accept_supplemental_size():
    with pytest.raises(ValueError, match="100..500"):
        builder.build_certificate(
            _supplemental_rows(), "a" * 64, object(),
            training_corpora=_training(), admission_fn=_admit,
            mutation_fn=_kills)


def test_supplemental_contract_requires_at_least_four_families():
    indices = _supplemental_indices()[:3]
    rows = [
        supplemental_family_case(indices[index % 3], index, 0)[0]
        for index in range(32)
    ]
    with pytest.raises(ValueError, match="at least 4 families"):
        builder.build_supplemental_certificate(
            rows, "a" * 64, object(), training_corpora=_training(),
            admission_fn=_admit, mutation_fn=_kills)


def test_supplemental_contract_rejects_seen_callable_catalog_label():
    rows = _supplemental_rows()
    seen_family = rows[0]["family"]
    training = _training()
    training[0][0][0]["family"] = seen_family

    with pytest.raises(ValueError, match="present in bound training"):
        builder.build_supplemental_certificate(
            rows, "a" * 64, object(), training_corpora=training,
            admission_fn=_admit, mutation_fn=_kills)


def test_supplemental_contract_rejects_many_labels_from_one_callable():
    def one_group(provenance, _training, *, label):
        return {
            "schema": "strict-c-generator-family-group-v1",
            "group_id": "9" * 64,
            "registry_namespace": "supplemental",
            "registry_index": 0,
            "callable_module": "fixture.one_group",
            "callable_name": "one_group",
            "canonical_families": sorted({
                builder._canonical_family(row["family"], "fixture family")
                for row in _supplemental_rows()
            }),
        }

    with pytest.raises(ValueError, match="at least 4 generator-family groups"):
        builder.build_supplemental_certificate(
            _supplemental_rows(), "a" * 64, object(),
            training_corpora=_training(), admission_fn=_admit,
            mutation_fn=_kills, family_group_validator=one_group)


def test_certificate_entry_binds_generator_family_replay():
    row, provenance = family_case(0, 0, 0)
    entry = builder._certify_entry(
        row,
        object(),
        set(),
        set(),
        _admit,
        _kills,
        None,
    )
    assert entry["family_provenance_sha256"] == canonical_sha256(provenance)

    row["family"] = "relabeled-family"
    with pytest.raises(ValueError, match="does not match generator replay"):
        builder._certify_entry(
            row,
            object(),
            set(),
            set(),
            _admit,
            _kills,
            None,
        )


def test_build_certificate_rejects_training_overlap():
    rows = _rows()
    with pytest.raises(ValueError, match="overlaps bound training data"):
        builder.build_certificate(
            rows, "a" * 64, object(),
            training_corpora=[([rows[0]], "b" * 64)],
            admission_fn=_admit, mutation_fn=_kills)


def test_build_certificate_rejects_structural_training_overlap():
    rows = _rows()
    training = dict(rows[0]["quadruplet"])
    training["instruction"] = "A differently worded training instruction."
    training["testbench"] = "int main(void) { return f(7) != 8; }"

    with pytest.raises(ValueError, match="structurally overlaps"):
        builder.build_certificate(
            rows, "a" * 64, object(),
            training_corpora=[([training], "b" * 64)],
            admission_fn=_admit, mutation_fn=_kills)


def test_build_certificate_rejects_surviving_mutation():
    def survivor(verifier, quad):
        result = _kills(verifier, quad)
        result["mutation_outcomes"]["off_by_one"]["killed"] = False
        result["mutation_outcomes"]["off_by_one"]["failure_kind"] = \
            "mutant_survived"
        return result

    with pytest.raises(ValueError, match="was not conclusively killed"):
        builder.build_certificate(
            _rows(), "a" * 64, object(),
            training_corpora=_training(),
            admission_fn=_admit, mutation_fn=survivor)


def test_build_certificate_rejects_failed_reference_admission():
    def reject(_verifier, _quad, require_citation=False):
        return {"admitted": False, "verification": {"failure_kind": "compilation"}}

    with pytest.raises(ValueError, match="failed current admission"):
        builder.build_certificate(
            _rows(), "a" * 64, object(),
            training_corpora=_training(),
            admission_fn=reject, mutation_fn=_kills)


def test_build_certificate_rejects_unbalanced_families():
    rows = _rows()
    for row in rows[10:15]:
        row["family"] = "family-00"

    with pytest.raises(ValueError, match="balance"):
        builder.build_certificate(
            rows, "a" * 64, object(),
            training_corpora=_training(),
            admission_fn=_admit, mutation_fn=_kills)


def test_publish_certificate_is_exclusive(tmp_path):
    output = tmp_path / "certificate.json"
    builder.publish_json_exclusive(output, {"schema_version": 2})
    assert json.loads(output.read_text(encoding="utf-8")) == {"schema_version": 2}

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        builder.publish_json_exclusive(output, {"schema_version": 3})
