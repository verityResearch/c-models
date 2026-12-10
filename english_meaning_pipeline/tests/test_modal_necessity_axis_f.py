"""Tests for axis F 3c: modal_axiom_valid lookup + family_modal_necessity.

Pins:
  - MODAL_AXIOMS table — full hierarchy K ⊂ T ⊂ S4 ⊂ S5 correctly encoded
  - modal_axiom_valid: per-axiom-per-system validity (positives + negatives)
  - check_record dispatches the 'modal_axiom' kind
  - family_modal_necessity: 4 tiers (T/K/4/5) re-derive via the oracle
  - thought_gate citation passes
  - glob auto-register
"""
import os, sys

_EMP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _EMP_ROOT)
sys.path.insert(0, os.path.join(_EMP_ROOT, "scripts"))

import pytest

from english_topics.family_modal_necessity import family_modal_necessity
from logic_oracle import MODAL_AXIOMS, check_record, modal_axiom_valid
from src.verification.thought_gate import verify_thought


# ---- MODAL_AXIOMS table coverage ----


def test_K_axiom_holds_in_all_normal_systems():
    """K is the defining axiom of normal modal logics — holds in every
    normal system (K, T, S4, S5)."""
    for system in ("K", "T", "S4", "S5"):
        assert modal_axiom_valid("K", system) is True, f"K should hold in {system}"


def test_T_axiom_holds_in_T_S4_S5_but_not_K():
    """T (□P → P) requires reflexivity — not in K, but in T and up."""
    assert modal_axiom_valid("T", "K") is False
    assert modal_axiom_valid("T", "T") is True
    assert modal_axiom_valid("T", "S4") is True
    assert modal_axiom_valid("T", "S5") is True


def test_4_axiom_holds_only_in_S4_S5():
    """4 (□P → □□P) requires transitivity — in S4 and S5, not weaker."""
    assert modal_axiom_valid("4", "K") is False
    assert modal_axiom_valid("4", "T") is False
    assert modal_axiom_valid("4", "S4") is True
    assert modal_axiom_valid("4", "S5") is True


def test_5_axiom_holds_only_in_S5():
    """5 (◇P → □◇P, Euclidean) only in S5."""
    assert modal_axiom_valid("5", "K") is False
    assert modal_axiom_valid("5", "T") is False
    assert modal_axiom_valid("5", "S4") is False
    assert modal_axiom_valid("5", "S5") is True


def test_B_axiom_holds_in_S5():
    """B (P → □◇P, symmetry) — encoded in MODAL_AXIOMS for S5."""
    assert modal_axiom_valid("B", "S5") is True
    assert modal_axiom_valid("B", "K") is False


def test_D_axiom_holds_in_T_S4_S5():
    """D (□P → ◇P, seriality) — holds in T (reflexive ⇒ serial) and up."""
    assert modal_axiom_valid("D", "K") is False
    assert modal_axiom_valid("D", "T") is True
    assert modal_axiom_valid("D", "S4") is True
    assert modal_axiom_valid("D", "S5") is True


@pytest.mark.parametrize(
    ("axiom", "system"),
    (
        ("Q", "S5"),
        ("T", "S99"),
        ("", ""),
        (None, "S5"),
        (False, "T"),
        ("K", 5),
    ),
)
def test_unknown_or_nonstring_axiom_and_system_raise(axiom, system):
    """Invented labels are malformed, not verified negative examples."""
    with pytest.raises(ValueError, match="modal (axiom|system)"):
        modal_axiom_valid(axiom, system)


def test_check_record_cannot_admit_unknown_modal_label_with_false_claim():
    with pytest.raises(ValueError, match="modal axiom"):
        check_record({
            "kind": "modal_axiom",
            "axiom": "invented",
            "system": "S5",
            "claim": False,
        })


# ---- check_record dispatch ----


def test_check_record_dispatches_modal_axiom_true():
    assert check_record({
        "kind": "modal_axiom", "axiom": "T", "system": "S4", "claim": True,
    }) is True


def test_check_record_dispatches_modal_axiom_false_claim():
    """Claim False, actual False → check passes."""
    assert check_record({
        "kind": "modal_axiom", "axiom": "4", "system": "T", "claim": False,
    }) is True


def test_check_record_rejects_mismatched_claim():
    """Claim True but actual False → check rejects."""
    assert check_record({
        "kind": "modal_axiom", "axiom": "5", "system": "S4", "claim": True,
    }) is False


# ---- family_modal_necessity ----


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_shape(complexity):
    sample = family_modal_necessity(idx=0, complexity=complexity)
    assert set(sample.keys()) >= {"instruction", "thought", "response", "topic", "_check"}
    assert sample["topic"] == (
        "Modal & Epistemic Logic: Normal Modal Axiom Recognition"
    )
    assert sample["_check"]["kind"] == "modal_axiom"


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_check_re_derives(complexity):
    sample = family_modal_necessity(idx=0, complexity=complexity)
    assert check_record(sample["_check"]), (
        f"complexity={complexity}: check failed: {sample['_check']}"
    )


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_thought_passes_citation_gate(complexity):
    sample = family_modal_necessity(idx=0, complexity=complexity)
    result = verify_thought(sample["thought"], require_citation=True)
    assert result["passed"], result.get("errors", [])


def test_family_covers_T_K_4_5_axioms():
    """4 tiers cover the 4 canonical modal axioms."""
    axiom_per_tier = {
        family_modal_necessity(idx=0, complexity=c)["_check"]["axiom"]
        for c in range(4)
    }
    assert axiom_per_tier == {"T", "K", "4", "5"}


def test_T_axiom_does_not_misname_necessity_as_necessitation():
    thought = family_modal_necessity(idx=0, complexity=0)["thought"]
    assert "necessity entails actuality" in thought
    assert "necessitation entails actuality" not in thought


def test_family_auto_registers_via_glob():
    from english_families import ENGLISH_FAMILIES
    names = {f.__name__ for f in ENGLISH_FAMILIES}
    assert "family_modal_necessity" in names
