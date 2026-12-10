"""Tests for axis F additive families: proof_by_contradiction + contested_premise.

Both families use the existing entailment _check shape — no logic_oracle
extension required. These tests pin:
  - the family triplet shape (instruction/thought/response/topic/_check)
  - the _check record is logic-oracle-VERIFIABLE (entailment claim re-derives)
  - the thought passes the deterministic verify_thought citation gate
  - all 4 complexity tiers per family produce structurally-distinct outputs
"""
import os
import sys

# english_topics package + logic_oracle live under english_meaning_pipeline/scripts/;
# add that to sys.path. The src.verification.thought_gate import resolves via the
# english_meaning_pipeline root (existing tests use the same convention).
_EMP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _EMP_ROOT)
sys.path.insert(0, os.path.join(_EMP_ROOT, "scripts"))

import pytest

from english_topics.family_proof_by_contradiction import family_proof_by_contradiction
from english_topics.family_contested_premise import family_contested_premise
from logic_oracle import check_record
from src.verification.thought_gate import verify_thought


@pytest.mark.parametrize("family", [family_proof_by_contradiction, family_contested_premise])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_shape(family, complexity):
    """Triplet has required keys + the topic matches the corpus convention."""
    sample = family(idx=0, complexity=complexity)
    assert set(sample.keys()) >= {"instruction", "thought", "response", "topic", "_check"}
    assert sample["topic"] == "Formal Logic: Propositional Logic in Natural Language"
    assert isinstance(sample["instruction"], str)
    assert isinstance(sample["thought"], str)
    assert isinstance(sample["response"], str)


@pytest.mark.parametrize("family", [family_proof_by_contradiction, family_contested_premise])
@pytest.mark.parametrize("idx", [0, 1, 7, 42])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_check_re_derives_via_logic_oracle(family, idx, complexity):
    """Sp's binding line for axis F: the _check record must re-derive via the
    deterministic logic_oracle so the conclusion is a PROVABLE TRUTH, not
    judged. This is the same gate every existing english family passes."""
    sample = family(idx=idx, complexity=complexity)
    check = sample["_check"]
    assert check_record(check), (
        f"family {family.__name__} idx={idx} complexity={complexity}: "
        f"_check failed re-derivation via logic_oracle: {check}"
    )


@pytest.mark.parametrize("family", [family_proof_by_contradiction, family_contested_premise])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_thought_passes_citation_gate(family, complexity):
    """The thought field must cite formal-logic vocabulary so the deterministic
    verify_thought gate accepts it (existing families all pass this gate)."""
    sample = family(idx=0, complexity=complexity)
    result = verify_thought(sample["thought"], require_citation=True)
    assert result["passed"], (
        f"family {family.__name__} complexity={complexity}: "
        f"thought failed citation gate: {result.get('errors', [])}"
    )


@pytest.mark.parametrize("family", [family_proof_by_contradiction, family_contested_premise])
def test_family_complexity_tiers_distinct(family):
    """Each complexity tier should produce structurally distinct content (the
    instruction differs, capturing the tier-specific framing)."""
    instructions = {family(idx=0, complexity=c)["instruction"] for c in range(4)}
    assert len(instructions) == 4, (
        f"family {family.__name__}: complexity tiers collapsed — got "
        f"{len(instructions)} distinct instructions across 4 tiers"
    )


def test_proof_by_contradiction_level0_concludes_not_P():
    """Level 0 reductio: conclusion is ¬P from a contradictory premise."""
    sample = family_proof_by_contradiction(idx=0, complexity=0)
    assert sample["_check"]["conclusion"] == "not P"
    assert sample["_check"]["claim"] is True
    assert "ex falso" not in sample["thought"].lower()


def test_contested_premise_level0_inference_is_modus_ponens():
    """Level 0 contested-premise: the underlying inference is valid modus ponens
    (P, P→Q ⊢ Q); the contestedness lives only in the natural-language framing,
    NOT in the _check (which always re-derives a valid inference)."""
    sample = family_contested_premise(idx=0, complexity=0)
    assert sample["_check"]["conclusion"] == "Q"
    assert sample["_check"]["claim"] is True
    # Contestedness markers in natural language:
    assert "contested" in sample["instruction"].lower() or \
           "doubt" in sample["instruction"].lower()
    # Thought distinguishes validity from soundness:
    assert "valid" in sample["thought"].lower()
    assert "sound" in sample["thought"].lower()


def test_contested_premise_does_not_equate_silence_with_truth():
    """Soundness needs true premises; lack of dispute is not truth evidence."""
    for complexity in range(4):
        sample = family_contested_premise(idx=17, complexity=complexity)
        semantic_text = " ".join(
            sample[field] for field in ("instruction", "thought", "response")
        ).lower()
        assert "stipulated true" in semantic_text
        assert "uncontested" not in semantic_text


def test_axis_f_families_auto_register_via_glob():
    """The english_families glob loader discovers any family_*.py under
    english_topics/ — these new files should land in ENGLISH_FAMILIES with
    no central registry edit."""
    from english_families import ENGLISH_FAMILIES
    names = {f.__name__ for f in ENGLISH_FAMILIES}
    assert "family_proof_by_contradiction" in names, (
        "family_proof_by_contradiction not picked up by english_families glob — "
        "check the file location + name pattern"
    )
    assert "family_contested_premise" in names, (
        "family_contested_premise not picked up by english_families glob"
    )
