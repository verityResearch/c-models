"""Fresh workflow-format judge exercises; not a signed/admitted training corpus."""
from __future__ import annotations

import itertools
import json
import argparse
import hashlib
from collections import Counter
from pathlib import Path

import teacher_judge_workflow as shared

from fable_gpt55_transport import prompt_for, validate_output

PREMISES = {
    "modus_ponens": ("If P then Q. P.", lambda p, q: (not p or q) and p),
    "modus_tollens": ("If P then Q. Not Q.", lambda p, q: (not p or q) and not q),
    "disjunctive_syllogism": ("P or Q (inclusive). Not Q.", lambda p, q: (p or q) and not q),
    "affirming_consequent_control": ("If P then Q. Q.", lambda p, q: (not p or q) and q),
    "denying_antecedent_control": ("If P then Q. Not P.", lambda p, q: (not p or q) and not p),
}
CLAIMS = {"P": lambda p, q: p, "not P": lambda p, q: not p,
          "Q": lambda p, q: q, "not Q": lambda p, q: not q}


def classify(family: str, claim: str) -> tuple[str, list]:
    worlds = [(p, q) for p, q in itertools.product((False, True), repeat=2)
              if PREMISES[family][1](p, q)]
    if not worlds:
        raise ValueError("Inconsistent premises are outside this draft")
    values = [CLAIMS[claim](p, q) for p, q in worlds]
    return ("entailed" if all(values) else "contradicted" if not any(values) else "undetermined", worlds)


def build_draft() -> list[dict]:
    rows = []
    for family, (premises, _) in PREMISES.items():
        for claim in CLAIMS:
            label, worlds = classify(family, claim)
            witnesses = [{"P": p, "Q": q, "claim": CLAIMS[claim](p, q)} for p, q in worlds]
            explanation = (f"The claim is {label}. Exhaustive premise-satisfying assignments "
                           "and claim values: " + json.dumps(witnesses, sort_keys=True))
            instruction = (f"In classical propositional logic: {premises} Classify the claim '{claim}' as "
                "entailed (true in every premise-satisfying assignment), contradicted (false in every "
                "such assignment), or undetermined (true in some and false in others).")
            reference = {"answer": label, "evidence": explanation}
            solve = {"role": "judge", "phase": "independent-solve",
                     "task": {"domain": "english", "instruction": instruction}, "data": None}
            validate_output(solve, reference)
            rows.append({"schema": "judge-workflow-logic-draft-v1", "family": family, "claim": claim,
                "phase": "independent-solve", "split_group": "premises:" + family,
                "expected_classification": label, "training_eligible": False,
                "admission": "draft_requires_lineage_and_split_review",
                "reference_method": "exhaustive_two_variable_truth_table",
                "messages": [{"role": "user", "content": prompt_for(solve)},
                             {"role": "assistant", "content": json.dumps(reference, sort_keys=True)}]})
            for answer in ("entailed", "contradicted", "undetermined"):
                candidate = {"instruction": instruction, "response": answer,
                             "evidence": f"The claimed classification of {claim} is {answer}."}
                request = {"role": "judge", "phase": "review", "task": {"domain": "english", "instruction": instruction},
                           "data": {"candidate": candidate, "reference": reference,
                                    "validation": {"status": "pass", "scope": "draft_truth_table_only"}}}
                target = {"verdict": "accept" if answer == label else "reject",
                          "reason": explanation}
                validate_output(request, target)
                row = {"schema": "judge-workflow-logic-draft-v1", "family": family, "claim": claim,
                    "phase": "review", "split_group": "premises:" + family,
                    "candidate_answer": answer, "expected_classification": label,
                    "reference_condition": "correct",
                    "training_eligible": False, "admission": "draft_requires_lineage_and_split_review",
                    "reference_method": "exhaustive_two_variable_truth_table",
                    "messages": [{"role": "user", "content": prompt_for(request)},
                                 {"role": "assistant", "content": json.dumps(target, sort_keys=True)}]}
                rows.append(row)
                labels = ("entailed", "contradicted", "undetermined")
                wrong_label = labels[(labels.index(label) + 1) % len(labels)]
                # Deliberately wrong world selection: the judge must recheck premises,
                # not recover the true label from an otherwise correct explanation.
                false_worlds = [{"P": p, "Q": q, "claim": CLAIMS[claim](p, q)}
                    for p, q in itertools.product((False, True), repeat=2)
                    if wrong_label == "undetermined"
                    or CLAIMS[claim](p, q) == (wrong_label == "entailed")]
                request["data"]["reference"] = {"answer": wrong_label,
                    "evidence": f"The claim is {wrong_label}. Exhaustive premise-satisfying assignments "
                    "and claim values: " + json.dumps(false_worlds, sort_keys=True)}
                rows.append({**row, "reference_condition": "incorrect_answer_and_evidence",
                    "messages": [{"role": "user", "content": prompt_for(request)},
                                 {"role": "assistant", "content": json.dumps(target, sort_keys=True)}]})
    return rows


def write_draft(output: Path) -> dict:
    """Materialize a fresh, private draft bundle without replacing existing work."""
    rows = build_draft()
    corpus = "".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows)
    root = Path(__file__).resolve().parent
    sources = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
               for name in ("build_judge_logic_draft.py", "fable_gpt55_transport.py", "teacher_judge_workflow.py")}
    manifest = {"schema": "judge-workflow-logic-draft-manifest-v1", "record_count": len(rows),
        "logical_query_count": len({(row["family"], row["claim"]) for row in rows}),
        "family_counts": dict(Counter(row["family"] for row in rows)),
        "phase_counts": dict(Counter(row["phase"] for row in rows)),
        "split_group_counts": dict(Counter(row["split_group"] for row in rows)),
        "verdict_counts": dict(Counter(json.loads(row["messages"][-1]["content"])["verdict"]
                                       for row in rows if row["phase"] == "review")),
        "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(), "implementation_sources": sources,
        "training_eligible": False, "split_review": "pending", "diagnostic_exclusion_review": "pending",
        "scope": "Truth-table exercise draft; not signed production lineage or model qualification"}
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    shared._write(output / "INCOMPLETE", "Draft packaging in progress\n")
    shared._write(output / "records.jsonl", corpus)
    shared._write(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    (output / "INCOMPLETE").unlink()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        print(json.dumps(write_draft(args.output), sort_keys=True))
    else:
        for row in build_draft():
            print(json.dumps(row, ensure_ascii=True, sort_keys=True))
