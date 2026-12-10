"""Tests for the protected thought-judge calibration builder."""

import build_holdout_v2_judge_pilot as semantic_builder
import build_holdout_v2_thought_pilot as thought_builder
import generate_english_candidates as generator
import pytest


def test_builds_three_distinct_thought_contract_cases_per_source():
    rows = [
        generator.build_family_candidate(index, complexity=0)
        for index in range(25)
    ]
    semantic = semantic_builder.build_pilot(
        rows, [], pair_count=4,
        valid_response_source="family_natural_response")

    pilot = thought_builder.build_thought_pilot(rows, semantic)

    assert pilot["source_count"] == 4
    assert pilot["case_count"] == 12
    derivation_mutations = set()
    rule_mutations = set()
    for sound, no_derivation, bad_rule in zip(
            pilot["cases"][::3], pilot["cases"][1::3], pilot["cases"][2::3]):
        assert sound["triplet_id"] == no_derivation["triplet_id"] \
            == bad_rule["triplet_id"]
        assert (sound["expected_derives"], sound["expected_rule_used"]) == (True, True)
        assert (
            no_derivation["expected_derives"],
            no_derivation["expected_rule_used"],
        ) == (False, True)
        assert no_derivation["response"] not in no_derivation["thought"]
        assert (
            bad_rule["expected_derives"], bad_rule["expected_rule_used"],
        ) == (True, False)
        assert bad_rule["thought"].startswith(sound["thought"] + " ")
        derivation_mutations.add(no_derivation["mutation"])
        rule_mutations.add(bad_rule["mutation"])

    assert derivation_mutations == set(
        thought_builder.DERIVATION_NEGATIVE_MUTATIONS)
    assert rule_mutations == set(thought_builder.RULE_NEGATIVE_MUTATIONS)
    assert pilot["derivation_negative_mutations"] \
        == list(thought_builder.DERIVATION_NEGATIVE_MUTATIONS)
    assert pilot["rule_negative_mutations"] \
        == list(thought_builder.RULE_NEGATIVE_MUTATIONS)


def test_rule_mutation_chooses_a_rule_absent_from_the_sound_trace():
    thought = "Use constructive dilemma and destructive dilemma correctly."

    mutated, mutation = thought_builder._rule_negative(thought, 0)

    assert mutation == "explicit_unused_rule_name_drop"
    assert mutated.startswith(thought + " ")
    assert "existential generalization" in mutated


def test_rejects_a_source_count_that_cannot_balance_mutation_catalogs():
    rows = [
        generator.build_family_candidate(index, complexity=0)
        for index in range(25)
    ]
    semantic = semantic_builder.build_pilot(
        rows, [], pair_count=3,
        valid_response_source="family_natural_response")

    with pytest.raises(ValueError, match="positive multiple"):
        thought_builder.build_thought_pilot(rows, semantic)
