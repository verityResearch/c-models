import json
import sqlite3

from dedupe_case_study import classify
from dedupe_identity import candidate_exact_key
from dedupe_case_study import _near_duplicate_pairs


def test_case_study_separates_exact_and_structural_duplicates(tmp_path):
    source = tmp_path / "candidates.sqlite3"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE candidates(id TEXT PRIMARY KEY, domain TEXT, candidate TEXT)")
        rows = [
            ("a", "strict_c", {"instruction": "x", "code": "int f(void){return 1;}",
                   "testbench": "int main(void){return 0;}"}),
            ("b", "strict_c", {"instruction": "X", "code": "int f(void) { return 1; }",
                   "testbench": "int main(void) { return 0; }"}),
            ("c", "strict_c", {"instruction": "x", "code": "int f(void){return 2;}",
                   "testbench": "int main(void){return 0;}"}),
            ("d", "english", {"instruction": "Is P true?", "response": "Yes.", "thought": "P follows."}),
            ("e", "english", {"instruction": "Is P true?", "response": "Yes.", "thought": "P follows."}),
            ("f", "strict_c", {"instruction": "Is P true?", "response": "Yes.", "thought": "P follows."}),
            ("g", "english", {"instruction": "Is P true in this case?", "response": "Yes.", "thought": "P follows."}),
        ]
        db.executemany("INSERT INTO candidates VALUES (?,?,?)",
                       ((i, d, json.dumps(c)) for i, d, c in rows))
    result = classify(source)
    assert result["rows"] == 7
    assert result["exact_aliases"] == 1
    assert result["structural_aliases"] == 2
    assert result["structural_unique"] == 5
    assert result["representative_ids"] == ["a", "c", "d", "f", "g"]
    assert result["rows_by_domain"] == {"english": 3, "strict_c": 4}
    assert result["aliases_by_domain"] == {"english": 1, "strict_c": 0}
    assert len(result["alias_examples"]) == 3
    # This short pair stays below the conservative five-shingle threshold;
    # near-duplicate evidence is diagnostic rather than an admission gate.
    assert result["english_near_duplicate_pairs"] == []
    assert result["near_duplicate_shingle_width"] == 5
    assert result["near_duplicate_threshold"] == 0.8


def test_near_duplicate_blocking_finds_shared_shingle():
    rows = [
        ("left", {(str(i),) for i in range(4)}),
        ("right", {(str(i),) for i in range(5)}),
    ]
    assert _near_duplicate_pairs(rows) == [{"left": "left", "right": "right", "jaccard": 0.8}]


def test_legacy_schema_requires_explicit_domain(tmp_path):
    source = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE candidates(id TEXT PRIMARY KEY, candidate TEXT)")
        db.execute("INSERT INTO candidates VALUES (?, ?)", ("x", "{}"))
    import pytest
    with pytest.raises(ValueError, match="domain column"):
        classify(source)
    assert classify(source, default_domain="strict_c")["rows"] == 1


def test_candidate_exact_key_is_domain_scoped_and_strict():
    candidate = {"code": "int f(void){return 1;}"}
    assert candidate_exact_key("strict_c", candidate) != candidate_exact_key("english", candidate)
