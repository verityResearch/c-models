import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import split_tools as S

ROWS = [{"id": f"{c}{g}{i}", "cat": c, "grp": f"{c}{g}"} for c in "abcd" for g in range(6) for i in range(2)]


def test_holdout_disjoint_by_group_and_keeps_all_train_categories():
    tr, va = S.holdout_split(ROWS, lambda r: r["grp"], lambda r: r["cat"], 0.2, 7)
    assert va and tr and len(tr) + len(va) == len(ROWS)
    assert not ({r["grp"] for r in tr} & {r["grp"] for r in va})
    assert {r["cat"] for r in tr} == set("abcd")
    assert len({r["cat"] for r in va}) == 4          # round-robin spreads val across categories


def test_split_is_deterministic_and_seed_sensitive():
    a = S.holdout_split(ROWS, lambda r: r["grp"], lambda r: r["cat"], 0.2, 7)[1]
    assert a == S.holdout_split(ROWS, lambda r: r["grp"], lambda r: r["cat"], 0.2, 7)[1]
    assert a != S.holdout_split(ROWS, lambda r: r["grp"], lambda r: r["cat"], 0.2, 8)[1]


def test_single_group_category_never_held_out():
    rows = [{"cat": "x", "grp": "x0"}] * 3 + [{"cat": "y", "grp": f"y{i}"} for i in range(5)]
    tr, va = S.holdout_split(rows, lambda r: r["grp"], lambda r: r["cat"], 0.5, 1)
    assert "x" in {r["cat"] for r in tr} and "x" not in {r["cat"] for r in va}


def test_interleave_limit_is_stratified_and_one_per_category():
    out = S.interleave_by_category(ROWS, lambda r: r["cat"], 3)
    assert len({r["cat"] for r in out[:4]}) == 4 and len(out) == len(ROWS)
    wide = S.one_per_category(ROWS, lambda r: r["cat"], 3)
    assert sorted(r["cat"] for r in wide) == list("abcd")
