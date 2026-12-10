"""Tests for English holdout-v2 semantic-disjoint selection."""

from __future__ import annotations

import pytest

import select_holdout_v2_english as selector
import generate_english_candidates as generator


def _row(index, prefix):
    return {
        "instruction": f"Reason about {prefix} case {index}.",
        "thought": "The stated premises entail the conclusion through a valid inference rule.",
        "response": f"The {prefix} conclusion {index} follows.",
        "generation": {
            "source": "families",
            "family_name": f"{prefix}-family-{index}",
            "global_index": index,
            "complexity": 0,
            "structure_variant": f"variant-{index}",
            "tier": 1,
        },
    }


def test_select_english_rows_is_unique_and_training_disjoint():
    training = [_row(0, "training")]
    candidates = [_row(index, "holdout") for index in range(50)]
    descriptor = {
        "schema_version": 1,
        "kind": "english_holdout_deterministic_generator",
        "model_name": "repo-generator",
        "source_manifest_sha256": "a" * 64,
    }

    rows = selector.select_rows(
        candidates, [training], descriptor, count=50)

    assert len(rows) == 50
    assert len({row["case_id"] for row in rows}) == 50
    assert all(row["generator_descriptor"] == descriptor for row in rows)


def test_promote_oracle_reference_replays_exact_family_and_removes_stale_binding():
    source = generator.build_family_candidate(2401, complexity=0, family_index=10)
    source.update({"verified": True, "verification": {"success": True}})

    promoted = selector.promote_oracle_reference(source)

    assert promoted["response"].startswith("Yes, axiom T")
    assert promoted["reference_promotion"]["source_candidate_fingerprint"] == \
        generator.candidate_fingerprint(source)
    assert promoted["reference_promotion"]["policy_sha256"] == \
        selector.REFERENCE_PROMOTION_POLICY_SHA256
    assert "_check" not in promoted
    assert "verification" not in promoted
    assert "verified" not in promoted


def test_select_rows_excludes_diagnostic_source_fingerprint():
    candidates = [_row(index, "holdout") for index in range(51)]
    candidates[0]["reference_promotion"] = {
        "source_candidate_fingerprint": "a" * 64,
    }
    descriptor = {
        "schema_version": 1,
        "kind": "english_holdout_deterministic_generator",
        "model_name": "repo-generator",
        "source_manifest_sha256": "b" * 64,
    }

    rows = selector.select_rows(
        candidates, [[_row(0, "training")]], descriptor, count=50,
        excluded_source_fingerprints={"a" * 64})

    assert len(rows) == 50
    assert all(row.get("reference_promotion", {}).get(
        "source_candidate_fingerprint") != "a" * 64 for row in rows)


def test_select_rows_excludes_stable_diagnostic_source_coordinate():
    candidates = [_row(index, "holdout") for index in range(51)]
    excluded = {("holdout-family-0", 0, 0)}
    descriptor = {
        "schema_version": 1,
        "kind": "english_holdout_deterministic_generator",
        "model_name": "repo-generator",
        "source_manifest_sha256": "b" * 64,
        "excluded_diagnostic_source_coordinates_sha256":
            selector.source_coordinates_sha256(excluded),
    }

    rows = selector.select_rows(
        candidates, [[_row(0, "training")]], descriptor, count=50,
        excluded_source_coordinates=excluded)

    assert len(rows) == 50
    assert all(selector.source_coordinate(row) not in excluded for row in rows)


def test_select_rows_rejects_unbound_coordinate_exclusion():
    descriptor = {
        "schema_version": 1,
        "kind": "english_holdout_deterministic_generator",
        "model_name": "repo-generator",
        "source_manifest_sha256": "b" * 64,
    }

    with pytest.raises(ValueError, match="does not bind excluded source coordinates"):
        selector.select_rows(
            [_row(index, "holdout") for index in range(50)],
            [[_row(0, "training")]],
            descriptor,
            count=50,
            excluded_source_coordinates={("holdout-family-0", 0, 0)},
        )
