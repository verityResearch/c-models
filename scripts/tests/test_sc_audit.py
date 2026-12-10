"""Tests for scripts/generators/sc_audit.py (skip cleanly if sc-oracle assets are absent)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "verifiers"))
sys.path.insert(0, str(HERE / "generators"))
pytest.importorskip("eth", reason="py-evm not importable (use sc-oracle evm-venv)")
import evm_oracle as eo  # noqa: E402
import sc_audit as sa  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (eo.SOLC_DIR / "SHA256SUMS").is_file() or not (eo.SOLC_DIR / "solc-0.8.24").is_file(),
    reason="sc-oracle solc assets missing")

N_TRAIN, N_EVAL, SEED = 18, 9, 7


@pytest.fixture(scope="module")
def gen():
    out = {}
    for fam in sa.FAMILIES:
        out[fam] = sa.generate_family(fam, SEED, N_TRAIN, N_EVAL, {})
    return out


def test_counts_and_labels(gen):
    for fam, rows in gen.items():
        assert len(rows["train"]) == N_TRAIN and len(rows["eval"]) == N_EVAL
    labs = {r["label"] for r in gen["defect-id"]["train"]}
    assert "none" in labs and set(sa.CLASSES) <= labs
    for r in gen["defect-id"]["train"] + gen["defect-id"]["eval"]:
        assert r["answer"] == (r["defect_class"] if r["shown_variant"] == "vulnerable" else "none")
        assert r["target"].endswith("Answer: " + r["answer"]) and "<think>" in r["target"]


def test_determinism():
    a = sa.generate_family("defect-id", SEED, 6, 3, {})
    b = sa.generate_family("defect-id", SEED, 6, 3, {})
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = sa.generate_family("defect-id", SEED + 1, 6, 3, {})
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)


def test_every_row_rerun_through_oracle(gen):
    for fam, rows in gen.items():
        for r in rows["train"] + rows["eval"]:
            assert sa.recheck_row(r) == [], (fam, r["id"])
            pair = r["oracle"]["pair"]
            assert pair["vulnerable"]["defect"] and pair["vulnerable"]["functional"]
            assert not pair["fixed"]["defect"] and pair["fixed"]["functional"]


def test_disjoint_and_unique(gen):
    for fam, rows in gen.items():
        tr, ev = rows["train"], rows["eval"]
        for k in ("contract_id", "canonical_sha256", "id"):
            assert not ({r[k] for r in tr} & {r[k] for r in ev}), (fam, k)
            assert len({r[k] for r in tr + ev}) == len(tr + ev), (fam, k)


def test_budget_and_scope(gen):
    for rows in gen.values():
        for r in rows["train"] + rows["eval"]:
            assert r["chars"]["total"] <= sa.BUDGET
            assert r["domain"] == r["trainer_domain"] == "smart_contract"
            src = r["oracle"]["pair"]["vulnerable"]["source"]
            assert "http" not in src and "0x" not in src.replace("0x0", "")  # toy contracts, no chain addresses


def test_repair_answer_applies_and_wrong_answer_fails(gen):
    r = gen["repair"]["train"][0]
    vs = r["oracle"]["pair"]["vulnerable"]["source"]
    assert sa.apply_answer(vs, r["answer"]) == r["oracle"]["pair"]["fixed"]["source"]
    # an unchanged (vulnerable) source keeps the defect, so a no-op repair would be rejected by the gate
    assert sa.RUNNERS[r["defect_class"]](r["solc_version"], vs, r["oracle"]["params"])["defect"]
    assert sa.apply_answer(vs, "function nosuch() public {}") is None


def test_canonical_abstracts_identifiers_and_literals():
    a = "pragma solidity 0.7.6;\ncontract A { uint256 public x; function f(uint256 v) public { x = v + 5; } }"
    b = "pragma solidity 0.7.6;\ncontract Z { uint256 public yy; function g(uint256 q) public { yy = q + 9; } }"
    c = "pragma solidity 0.7.6;\ncontract A { uint256 public x; function f(uint256 v) public { x = v - 5; } }"
    assert sa.canonical_sha(a, "0.7.6") == sa.canonical_sha(b, "0.7.6")
    assert sa.canonical_sha(a, "0.7.6") != sa.canonical_sha(c, "0.7.6")
    assert sa.canonical_sha(a, "0.7.6") != sa.canonical_sha(a, "0.8.24")


@pytest.mark.parametrize("cls", sa.CLASSES)
def test_each_class_vulnerable_vs_fixed(cls):
    import random
    rng = random.Random(3)
    ver = "0.7.6" if cls == "integer-wrap" else "0.8.24"
    case = sa.BUILDERS[cls](rng, ver)
    for fx in case["fixes"]:
        row, why = sa.build_row("repair", "train", case, "repair", fx)
        assert row is not None, why
