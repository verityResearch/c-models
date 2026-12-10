"""Check the proposed curriculum and trusted development fixtures, not live judges."""
import json
from pathlib import Path

import pytest

REFERENCE = Path(__file__).resolve().parents[2] / "docs" / "reference"
SPEC = json.loads((REFERENCE / "judge_corpus_curriculum.v1.json").read_text())
CASES = json.loads((REFERENCE / "judge_corpus_acceptance.v1.json").read_text())["cases"]


def test_proposed_coverage_and_boundaries():
    assert SPEC["schema_version"] == 1
    assert SPEC["status"] == "proposed_not_generated"
    assert SPEC["validator_free"] is True
    assert SPEC["training_authorized"] is SPEC["live_corpus_mutation_allowed"] is False
    assert len({f["id"] for f in SPEC["families"]}) == 10
    for split, total in SPEC["planned_totals"].items():
        counts = [v for f in SPEC["families"] for v in f["planned_rows"][split].values()]
        assert all(type(v) is int and v >= 0 for v in counts)
        assert sum(counts) == total
    for family in SPEC["families"]:
        assert family["train_structure"] != family["evaluation_structure"]


@pytest.mark.parametrize("case", CASES, ids=lambda row: row["id"])
def test_fixture_labels_have_bounded_independent_derivations(case):
    ref = case["reference"]
    if ref["kind"] == "integer_sum":
        expected = "supported" if ref["a"] + ref["b"] == ref["candidate"] else "contradicted"
        assert case["candidate"] == str(ref["candidate"])
        assert str(ref["a"] + ref["b"]) in case["explanation"]
    elif ref["kind"] == "shared_book_entailment":
        sets = [set(values) for values in ref["reading_sets"]]
        assert sets and all(sets)
        assert not set.intersection(*sets)  # Countermodel to necessary sharing.
        expected = "contradicted" if ref["candidate_shared_required"] else "supported"
        assert case["candidate"] == ("Yes." if ref["candidate_shared_required"] else "No.")
    elif ref["kind"] == "missing_fidelity_sources":
        assert ref["sources"] == []
        assert ref["candidate_claim"] == "second_more_faithful"
        expected = "uncertain"
    elif ref["kind"] == "bounded_binary_c":
        # Only these literal trusted fixtures are interpreted; no C is executed.
        op = ref["operator"]
        assert op in {"+", "-"}
        assert case["candidate"] == "int add(int a,int b){return a" + op + "b;}"
        low, high = ref["lower"], ref["upper"]
        assert 0 <= low <= high <= 100
        assert 2 * high <= ref["portable_int_max_minimum"] == 32767
        actual = (lambda a, b: a + b) if op == "+" else (lambda a, b: a - b)
        sound = all(actual(a, b) == a + b for a in range(low, high + 1)
                    for b in range(low, high + 1))
        expected = "supported" if sound else "contradicted"
        if not sound:
            a, b = ref["witness"]["a"], ref["witness"]["b"]
            assert low <= a <= high and low <= b <= high
            assert actual(a, b) != a + b
    else:
        pytest.fail("Unreviewed reference kind")
    assert case["decision"] == expected
    assert case["admitted"] is case["admission_authority"] is False
    assert case["partition"] == "development_acceptance_only"
    assert case["explanation"] and case["provenance"]


def test_contrast_twins_stay_in_one_development_partition():
    assert len({case["id"] for case in CASES}) == len(CASES)
    groups = {}
    for case in CASES:
        groups.setdefault(case["group"], []).append(case)
    for cases in groups.values():
        assert len({case["partition"] for case in cases}) == 1
        assert len({case["task"] for case in cases}) == 1
        if len(cases) > 1:
            assert {case["decision"] for case in cases} == {"supported", "contradicted"}


LANGUAGE = json.loads((REFERENCE / "judge_language_acceptance.v1.json").read_text())["cases"]


@pytest.mark.parametrize("case", LANGUAGE, ids=lambda row: row["id"])
def test_language_reference_labels(case):
    """Check label derivation from reviewed facts, not arbitrary natural language."""
    ref = case["reference"]
    if ref["kind"] == "grammatical_mood":
        expected = ("uncertain" if not ref["target_available"] else
                    "supported" if ref["target_mood"] == ref["candidate_mood"] else "contradicted")
    elif ref["kind"] == "intended_actor":
        expected = ("uncertain" if ref["actual_actor"] is None else
                    "supported" if ref["actual_actor"] == ref["candidate_actor"] else "contradicted")
    elif ref["kind"] == "lamp_equivalence":
        if ref["source"] is None:
            expected = "uncertain"
        else:
            assert ref["source"] == "not_every_on"
            assert ref["candidate"] in {"some_off", "none_on"}
            def candidate(total, on):
                return on < total if ref["candidate"] == "some_off" else on == 0
            equivalent = all((on < total) == candidate(total, on)
                             for total in range(5) for on in range(total + 1))
            expected = "supported" if equivalent else "contradicted"
            if not equivalent:
                witness = ref["countermodel"]
                total, on = witness["total"], witness["on"]
                assert 0 <= on <= total
                assert (on < total) != candidate(total, on)
    else:
        pytest.fail("Unreviewed reference")
    assert case["decision"] == expected
    assert case["partition"] == "development_acceptance_only"
    assert case["admitted"] is case["admission_authority"] is False


def test_language_contrasts_cover_each_label_without_split_leakage():
    groups = {}
    for case in LANGUAGE:
        groups.setdefault(case["contrast_group_id"], []).append(case)
    assert len(groups) == 4
    assert len({case["id"] for case in LANGUAGE}) == 12
    for cases in groups.values():
        assert {case["decision"] for case in cases} == {"supported", "contradicted", "uncertain"}
        assert len({case["structural_signature"] for case in cases}) == 1
        assert {case["partition"] for case in cases} == {"development_acceptance_only"}
