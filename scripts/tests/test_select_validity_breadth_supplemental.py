from __future__ import annotations

from collections import Counter

import pytest

import select_validity_breadth_supplemental as selector


COORDINATES = tuple((index, 0) for index in range(4))


def _family_case(registry_index, sample_index, complexity):
    family = f"held-family-{registry_index}"
    fn = f"f_{registry_index}_{sample_index}"
    quadruplet = {
        "instruction": f"Implement int {fn}(int value).",
        "reasoning": "The bounded operation is deterministic.",
        "code": f"int {fn}(int value) {{ return value + {registry_index + 1}; }}",
        "testbench": (
            f"int main(void) {{ return {fn}(1) != {registry_index + 2}; }}"),
    }
    provenance = {
        "schema": "strict-c-generator-family-replay-v2",
        "registry_namespace": "supplemental",
        "registry_index": registry_index,
        "sample_index": sample_index,
        "complexity": complexity,
        "callable_module": f"held.module_{registry_index}",
        "callable_name": f"held_family_{registry_index}",
        "family": family,
        "quadruplet_sha256": selector.family_authority.canonical_sha256(quadruplet),
    }
    row = {
        "case_id": f"held-{registry_index}-{sample_index}",
        "family": family,
        "quadruplet": quadruplet,
        "family_provenance": provenance,
    }
    return row, provenance


def _group_descriptor(registry_index):
    return {
        "schema": "strict-c-generator-family-group-v1",
        "group_id": f"{'a' * 63}{registry_index}",
        "registry_namespace": "supplemental",
        "registry_index": registry_index,
        "callable_module": f"held.module_{registry_index}",
        "callable_name": f"held_family_{registry_index}",
        "canonical_families": [f"held-family-{registry_index}"],
    }


def _training_rows(*, family: str = "training-family"):
    return [{
        "family": family,
        "instruction": "Implement int training_identity(int value).",
        "code": "int training_identity(int value) { return value; }",
        "testbench": (
            "int main(void) { return training_identity(7) != 7; }"),
    }]


def test_registry_selection_is_balanced_deterministic_and_replay_bound():
    first = selector.select_registry_rows(
        COORDINATES,
        [_training_rows()],
        cases_per_family=8,
        sample_limit=16,
        family_case_fn=_family_case,
        family_group_fn=_group_descriptor,
        family_projection_fn=lambda **_kwargs: None,
        mutation_applicable_fn=lambda _quad: True,
    )
    second = selector.select_registry_rows(
        COORDINATES,
        [_training_rows()],
        cases_per_family=8,
        sample_limit=16,
        family_case_fn=_family_case,
        family_group_fn=_group_descriptor,
        family_projection_fn=lambda **_kwargs: None,
        mutation_applicable_fn=lambda _quad: True,
    )

    assert first == second
    assert len(first) == 32
    assert set(Counter(row["family"] for row in first).values()) == {8}
    assert len({row["family"] for row in first}) == 4
    assert len({row["case_id"] for row in first}) == 32
    assert all(row["family_provenance"] for row in first)


def test_registry_selection_rejects_a_requested_family_seen_in_training():
    with pytest.raises(ValueError, match="present in bound training"):
        selector.select_registry_rows(
            COORDINATES,
            [_training_rows(family="held-family-0")],
            cases_per_family=8,
            sample_limit=16,
            family_case_fn=_family_case,
            family_group_fn=_group_descriptor,
            family_projection_fn=lambda **_kwargs: None,
            mutation_applicable_fn=lambda _quad: True,
        )


def test_registry_selection_requires_four_distinct_canonical_families():
    with pytest.raises(ValueError, match="at least four"):
        selector.select_registry_rows(
            COORDINATES[:3],
            [_training_rows()],
            cases_per_family=8,
            sample_limit=16,
            family_case_fn=_family_case,
            family_group_fn=_group_descriptor,
            family_projection_fn=lambda **_kwargs: None,
            mutation_applicable_fn=lambda _quad: True,
        )


def test_registry_selection_rejects_duplicate_coordinates():
    with pytest.raises(ValueError, match="duplicate generator coordinate plan"):
        selector.select_registry_rows(
            (*COORDINATES, COORDINATES[0]),
            [_training_rows()],
            cases_per_family=8,
            sample_limit=16,
            family_case_fn=_family_case,
            family_group_fn=_group_descriptor,
            family_projection_fn=lambda **_kwargs: None,
            mutation_applicable_fn=lambda _quad: True,
        )


def test_complexity_variants_of_one_callable_do_not_fake_four_groups():
    coordinates = tuple((0, complexity) for complexity in range(4))

    with pytest.raises(ValueError, match="distinct generator-family groups"):
        selector.select_registry_rows(
            coordinates,
            [_training_rows()],
            cases_per_family=8,
            sample_limit=16,
            family_case_fn=_family_case,
            family_group_fn=_group_descriptor,
            family_projection_fn=lambda **_kwargs: None,
            mutation_applicable_fn=lambda _quad: True,
        )


def test_callable_catalog_rejects_seen_sibling_complexity_label():
    def catalog_with_seen_sibling(registry_index):
        descriptor = _group_descriptor(registry_index)
        if registry_index == 0:
            descriptor["canonical_families"].append("seen-sibling-tier")
        return descriptor

    with pytest.raises(ValueError, match="present in bound training"):
        selector.select_registry_rows(
            COORDINATES,
            [_training_rows(family="seen-sibling-tier")],
            cases_per_family=8,
            sample_limit=16,
            family_case_fn=_family_case,
            family_group_fn=catalog_with_seen_sibling,
            family_projection_fn=lambda **_kwargs: None,
            mutation_applicable_fn=lambda _quad: True,
        )
