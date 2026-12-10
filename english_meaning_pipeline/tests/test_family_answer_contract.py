import copy
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


ENGLISH_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = ENGLISH_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import english_families  # noqa: E402
import family_contract  # noqa: E402


def _load_family_verifier():
    path = SCRIPTS_ROOT / "verify_english_family.py"
    spec = importlib.util.spec_from_file_location(
        "_cmodels_test_verify_english_family", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render(family, index=0, complexity=0):
    raw = family(index, complexity)
    rendered = family_contract.render_oracle_family_triplet(
        raw,
        family_name=family.__name__,
        global_index=index,
        complexity=complexity,
    )
    return raw, {**raw, **rendered}


def test_every_oracle_family_uses_the_sealed_canonical_answer_line():
    for family in english_families.ENGLISH_FAMILIES:
        raw = family(0, 0)
        if "_check" not in raw:
            continue
        _raw, rendered = _render(family)
        assert family_contract.response_has_canonical_answer(
            rendered["response"], rendered["_check"]
        ), family.__name__


def test_canonical_answer_lines_are_compact_and_exact():
    by_name = {
        family.__name__: family for family in english_families.ENGLISH_FAMILIES
    }
    true_check = by_name["family_modus_ponens"](0, 0)["_check"]
    false_check = by_name["family_truth_table"](0, 0)["_check"]
    rational_check = by_name["family_exact_probability"](0, 0)["_check"]
    rejected_rational_check = by_name["family_exact_probability"](4, 0)[
        "_check"
    ]

    assert family_contract.canonical_answer_line(true_check) == "Oracle v1: true"
    assert family_contract.canonical_answer_line(false_check) == "Oracle v1: false"
    assert family_contract.canonical_answer_line(rational_check) == "Oracle v1: 1/4"
    assert rejected_rational_check["claim"] is False
    assert (
        family_contract.canonical_answer_line(rejected_rational_check)
        == "Oracle v1: false"
    )


def test_rejected_probability_never_renders_the_wrong_proposal_as_answer():
    verifier = _load_family_verifier()
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_exact_probability"
    )
    raw, rendered = _render(family, index=4, complexity=0)
    proposed = raw["_check"]["result"]
    proposed_line = (
        f"Oracle v1: {proposed['numerator']}/{proposed['denominator']}"
    )

    assert raw["_check"]["claim"] is False
    assert rendered["response"] == "Oracle v1: false"
    assert rendered["response"] != proposed_line
    assert verifier._check_one(rendered) == []


def test_rejected_probability_still_requires_a_valid_rational_payload():
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_exact_probability"
    )
    malformed = copy.deepcopy(family(4, 0)["_check"])
    malformed["result"] = {"numerator": "wrong", "denominator": 1}

    with pytest.raises(ValueError, match="integer numerator"):
        family_contract.canonical_answer_line(malformed)


def test_family_verifier_structure_key_ignores_surface_reskins():
    verifier = _load_family_verifier()
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_modus_ponens"
    )
    _raw, rendered = _render(family)
    reskinned = copy.deepcopy(rendered)
    reskinned["instruction"] = "Unrelated lexical frame and entity names."
    reskinned["thought"] = "Different surface reasoning words."
    reskinned["response"] = "Different surface answer words."

    assert verifier._structural_key(
        rendered, family_name=family.__name__, complexity=0
    ) == verifier._structural_key(
        reskinned, family_name=family.__name__, complexity=0
    )


def test_family_verifier_reports_default_multi_index_collision_counts():
    verifier_path = SCRIPTS_ROOT / "verify_english_family.py"
    proc = subprocess.run(
        [sys.executable, str(verifier_path), "family_contrapositive"],
        cwd=ENGLISH_ROOT.parent,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "requested_indices=5" in proc.stdout
    assert "requested_rows=20" in proc.stdout
    assert "classified_rows=20" in proc.stdout
    assert "row_distinct_structures=1" in proc.stdout
    assert "row_distinct_contents=3" in proc.stdout
    assert "distinct_tier_content_vectors=3" in proc.stdout
    assert "tier_content_vector_collisions=1" in proc.stdout


def test_family_verifier_compares_actual_multi_index_tier_vectors():
    verifier = _load_family_verifier()
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_contrapositive"
    )
    indices = [0, 1, 2, 7, 777]
    vectors = []
    for complexity in range(4):
        vector = []
        for index in indices:
            _raw, rendered = _render(
                family, index=index, complexity=complexity
            )
            vector.append(verifier._tier_content_key(
                rendered,
                family_name=family.__name__,
                complexity=complexity,
            ))
        vectors.append(tuple(vector))

    assert vectors[1] == vectors[2]
    assert vectors[0] != vectors[1]
    assert vectors[3] != vectors[1]
    assert len(set(vectors)) == 3


def test_family_verifier_rejects_flipped_boolean_answer_line():
    verifier = _load_family_verifier()
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_modus_ponens"
    )
    raw, rendered = _render(family)
    wrong = copy.deepcopy(raw["_check"])
    wrong["claim"] = not wrong["claim"]
    rendered["response"] = family_contract.canonical_answer_line(wrong)

    errors = verifier._check_one(rendered)

    assert any("canonical machine-derived answer" in error for error in errors)


def test_family_verifier_rejects_contradictory_suffix_after_valid_answer():
    verifier = _load_family_verifier()
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_modus_ponens"
    )
    _raw, rendered = _render(family)
    rendered["response"] += (
        "\nINVALID -- the valid entailment does not support its conclusion."
    )

    assert not family_contract.response_has_canonical_answer(
        rendered["response"], rendered["_check"]
    )
    errors = verifier._check_one(rendered)
    assert any("canonical machine-derived answer" in error for error in errors)


def test_family_verifier_rejects_wrong_exact_probability_value():
    verifier = _load_family_verifier()
    family = next(
        value for value in english_families.ENGLISH_FAMILIES
        if value.__name__ == "family_exact_probability"
    )
    raw, rendered = _render(family)
    wrong = copy.deepcopy(raw["_check"])
    wrong["result"]["numerator"] += 1
    rendered["response"] = family_contract.canonical_answer_line(wrong)

    errors = verifier._check_one(rendered)

    assert any("canonical machine-derived answer" in error for error in errors)
