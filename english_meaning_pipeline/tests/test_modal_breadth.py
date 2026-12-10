"""Regression tests for oracle-backed possibility and modal-system breadth."""

import sys
from pathlib import Path

import pytest


ENG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENG_ROOT.parent
for path in (ENG_ROOT, ENG_ROOT / "scripts", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from english_families import ENGLISH_FAMILIES  # noqa: E402
from english_topics.family_modal_necessity import family_modal_necessity  # noqa: E402
from english_topics.family_modal_possibility import family_modal_possibility  # noqa: E402
from english_topics.family_modal_system_distinction import (  # noqa: E402
    family_modal_system_distinction,
)
from logic_oracle import check_record  # noqa: E402
from scripts import generate_english_candidates as generator  # noqa: E402
from src.verification.thought_gate import verify_thought  # noqa: E402


MODAL_TOPIC = "Modal & Epistemic Logic: Normal Modal Axiom Recognition"
MODAL_FAMILIES = (
    family_modal_necessity,
    family_modal_possibility,
    family_modal_system_distinction,
)


def _formal_tuple(sample):
    check = sample["_check"]
    return check["axiom"], check["system"], check["claim"]


def test_modal_families_auto_register_with_correct_topic():
    registered = {family.__name__ for family in ENGLISH_FAMILIES}
    assert {
        "family_modal_necessity",
        "family_modal_possibility",
        "family_modal_system_distinction",
    } <= registered

    for family in MODAL_FAMILIES:
        for complexity in range(4):
            sample = family(17, complexity)
            assert sample["topic"] == MODAL_TOPIC
            assert sample["_check"]["kind"] == "modal_axiom"
            assert check_record(sample["_check"])
            gate = verify_thought(sample["thought"], require_citation=True)
            assert gate["passed"], gate["errors"]


def test_new_families_cover_possibility_and_system_boundaries():
    possibility = {
        _formal_tuple(family_modal_possibility(0, complexity))
        for complexity in range(4)
    }
    distinctions = {
        _formal_tuple(family_modal_system_distinction(0, complexity))
        for complexity in range(4)
    }

    assert possibility == {
        ("D", "K", False),
        ("D", "T", True),
        ("B", "T", False),
        ("B", "S5", True),
    }
    assert distinctions == {
        ("T", "K", False),
        ("T", "S4", True),
        ("4", "T", False),
        ("5", "S4", False),
    }


def test_all_modal_tiers_have_distinct_canonical_structures():
    samples = [
        family(31, complexity)
        for family in MODAL_FAMILIES
        for complexity in range(4)
    ]
    keys = {
        generator.sample_skeleton({"_check": sample["_check"]})
        for sample in samples
    }
    assert len(keys) == 12


@pytest.mark.parametrize(
    "family_name",
    ("family_modal_possibility", "family_modal_system_distinction"),
)
def test_new_modal_families_replay_through_bound_sample_contract(family_name):
    family_index = next(
        index for index, family in enumerate(generator._load_families())
        if family.__name__ == family_name
    )
    oracle = generator._load_logic_oracle()

    for complexity in range(4):
        index = 800 + complexity
        candidate = generator.build_family_candidate(
            index,
            complexity=complexity,
            family_index=family_index,
        )
        valid, errors = generator.validate_candidate(candidate)
        assert valid, errors
        assert candidate["topic"] == MODAL_TOPIC
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )

        corrupted_response = candidate["response"] + " Contradiction."
        assert not oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            corrupted_response,
        )
