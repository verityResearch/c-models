"""Determinism and disjointness for scripts/generators/sc_semantics.py (needs the sc-oracle assets; skips without them)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generators"))
pytest.importorskip("eth")
try:
    import sc_semantics as g
    g.eo.solc_sha("0.8.24")
except Exception as exc:  # missing solc assets
    pytest.skip(f"sc-oracle assets unavailable: {exc}", allow_module_level=True)


@pytest.mark.parametrize("family", g.FAMILIES)
def test_deterministic_and_disjoint(family):
    a, _ = g.generate_family(family, 7, 6, 3)
    b, _ = g.generate_family(family, 7, 6, 3)
    assert a == b
    tr, ev = a["train"], a["eval"]
    assert len(tr) == 6 and len(ev) == 3
    for k in ("contract_id", "canonical_sha256"):
        assert not ({r[k] for r in tr} & {r[k] for r in ev})
    for r in tr + ev:
        assert r["target"].startswith("<think>\n") and "\n</think>\nAnswer: " in r["target"] and r["think"].strip()
