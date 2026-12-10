import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import think_subset as S


def rows():
    return [{"id": f"english/{c}/{i:03d}", "category": c} for c, n in (("big", 100), ("mid", 30), ("tiny", 3)) for i in range(n)]


def test_per_category_cap_keeps_small_categories_whole_and_is_a_strict_subset():
    out = S.subset(rows(), 20)
    cnt = {c: sum(1 for r in out if r["category"] == c) for c in ("big", "mid", "tiny")}
    assert cnt == {"big": 20, "mid": 20, "tiny": 3}
    assert {r["id"] for r in out} <= {r["id"] for r in rows()}


def test_deterministic_seed_sensitive_and_category_filter():
    a = [r["id"] for r in S.subset(rows(), 20, seed=1)]
    assert a == [r["id"] for r in S.subset(rows(), 20, seed=1)] and a != [r["id"] for r in S.subset(rows(), 20, seed=2)]
    assert {r["category"] for r in S.subset(rows(), 20, {"mid"})} == {"mid"}
