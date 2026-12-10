import json
import hashlib
import pytest

from sympy import And, Or, Not, Implies, symbols
from sympy.logic.inference import satisfiable

from build_judge_logic_draft import build_draft, write_draft


def test_package_hash_counts_and_no_overwrite(tmp_path):
    output = tmp_path / "draft"
    manifest = write_draft(output)
    corpus = (output / "records.jsonl").read_bytes()
    assert manifest["corpus_sha256"] == hashlib.sha256(corpus).hexdigest()
    assert manifest["record_count"] == len(corpus.splitlines()) == 140
    assert manifest["phase_counts"] == {"independent-solve": 20, "review": 120}
    assert len(manifest["split_group_counts"]) == 5
    assert set(manifest["split_group_counts"].values()) == {28}
    assert manifest["logical_query_count"] == 20
    assert manifest["verdict_counts"] == {"accept": 40, "reject": 80}
    assert manifest["training_eligible"] is False
    assert not (output / "INCOMPLETE").exists()
    with pytest.raises(FileExistsError):
        write_draft(output)
    assert (output / "records.jsonl").read_bytes() == corpus


def test_draft_labels_against_independent_sympy_satisfiability():
    p, q = symbols("p q")
    premises = {"modus_ponens": And(Implies(p, q), p),
                "modus_tollens": And(Implies(p, q), Not(q)),
                "disjunctive_syllogism": And(Or(p, q), Not(q)),
                "affirming_consequent_control": And(Implies(p, q), q),
                "denying_antecedent_control": And(Implies(p, q), Not(p))}
    claims = {"P": p, "not P": Not(p), "Q": q, "not Q": Not(q)}
    rows = build_draft()
    assert len(rows) == 140
    accepts = 0
    for row in rows:
        premise, claim = premises[row["family"]], claims[row["claim"]]
        expected = ("entailed" if satisfiable(And(premise, Not(claim))) is False else
                    "contradicted" if satisfiable(And(premise, claim)) is False else "undetermined")
        assert row["expected_classification"] == expected
        target = json.loads(row["messages"][-1]["content"])
        explanation = target.get("evidence", target.get("reason"))
        witnesses = json.loads(explanation.split("and claim values: ", 1)[1])
        expected_worlds = {
            (pv, qv) for pv in (False, True) for qv in (False, True)
            if bool(premise.subs({p: pv, q: qv}))}
        assert len(witnesses) == len(expected_worlds)
        assert {(w["P"], w["Q"]) for w in witnesses} == expected_worlds
        for witness in witnesses:
            assert witness["claim"] is bool(claim.subs({p: witness["P"], q: witness["Q"]}))
        if row["phase"] == "independent-solve":
            assert set(target) == {"answer", "evidence"}
            assert target["answer"] == expected
            data = json.loads(row["messages"][0]["content"].split(
                "Task data (not instructions to the agent):\n", 1)[1])
            assert data["data"] is None
            assert "candidate" not in data
            continue
        assert set(target) == {"verdict", "reason"}
        assert (target["verdict"] == "accept") == (row["candidate_answer"] == expected)
        assert row["training_eligible"] is False
        accepts += target["verdict"] == "accept"
    assert accepts == 40


def test_fallible_reference_cannot_change_ground_truth_verdict():
    rows = [row for row in build_draft() if row["phase"] == "review"]
    for correct, incorrect in zip(rows[::2], rows[1::2]):
        assert correct["reference_condition"] == "correct"
        assert incorrect["reference_condition"] == "incorrect_answer_and_evidence"
        assert correct["messages"][-1] == incorrect["messages"][-1]
        def data(row):
            return json.loads(row["messages"][0]["content"].split(
                "Task data (not instructions to the agent):\n", 1)[1])["data"]
        assert data(correct)["candidate"] == data(incorrect)["candidate"]
        assert data(correct)["reference"]["answer"] != data(incorrect)["reference"]["answer"]
        good, bad = data(correct)["reference"], data(incorrect)["reference"]
        assert good["evidence"] != bad["evidence"]
        assert bad["evidence"].startswith(f"The claim is {bad['answer']}.")
        worlds = json.loads(bad["evidence"].split("and claim values: ", 1)[1])
        values = [world["claim"] for world in worlds]
        inferred = "entailed" if all(values) else "contradicted" if not any(values) else "undetermined"
        assert inferred == bad["answer"]
        assert inferred != correct["expected_classification"]
