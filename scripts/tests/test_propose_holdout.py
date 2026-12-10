import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import propose_holdout as P


def row(i, cat, text):
    return {"id": f"{cat}/{i}", "category": cat, "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "x"}], "target_turn_indices": [1]}


def test_proposal_skips_covered_and_tiny_and_never_mutates():
    rows = [row(i, "big", f"q{i}") for i in range(100)] + [row(i, "tiny", f"t{i}") for i in range(3)] + [row(i, "cov", f"c{i}") for i in range(50)]
    snap = [dict(r) for r in rows]
    m = P.propose(rows, {"cov"})
    assert rows == snap
    assert set(m["plan"]) == {"big"} and "tiny" in m["categories_skipped_too_small"]
    assert m["plan"]["big"]["hold_out"] == 3 and len(m["plan"]["big"]["ids"]) == 3
    assert m == P.propose(rows, {"cov"})


def test_duplicate_prompts_are_dropped_from_train_together():
    rows = [row(i, "dup", "same prompt") for i in range(10)] + [row(i, "dup", f"u{i}") for i in range(30)]
    m = P.propose(rows, set(), frac=0.1, min_k=1, max_k=2)
    held = m["plan"]["dup"]["ids"]
    assert len(held) == len(set(held))
    if any(i.startswith("dup/") and int(i.split("/")[1]) < 10 for i in held):
        assert m["drop_from_train_rows"] >= 10


def test_require_gold_skips_categories_without_extractable_gold():
    def r(i, cat, tail):
        d = row(i, cat, f"q{cat}{i}")
        d["messages"][1]["content"] = f"<think>\nwork\n</think>\n{tail}"
        return d
    rows = [r(i, "has", "Answer: yes") for i in range(40)] + [r(i, "none", "so the closing sentence is long and free text") for i in range(40)]
    m = P.propose(rows, set(), require_gold=True)
    assert set(m["plan"]) == {"has"} and "none" in m["categories_skipped_too_small"]
    assert P.propose(rows, set(), require_gold=False)["plan"].keys() == {"has", "none"}
