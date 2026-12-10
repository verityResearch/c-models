import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import think_select as S


def row(i, cat, prompt, think="t" * 50):
    return {"sample_id": f"english/{cat}/{i:04d}", "domain": "english", "trainer_domain": "english", "category": cat, "format": "generic",
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "x"}], "target_turn_indices": [1], "think": think, "answer": "a"}


def test_form_key_alpha_renames_predicates_and_variables():
    assert S.form_key("XTV34(x) → XTP24(x)") == S.form_key("XAB01(x) → XCD02(x)") != S.form_key("XTV34(x) → XTV34(x)")
    assert S.form_key("XTV34(x) → XTP24(x)") == S.form_key("XAB01(z) → XCD02(z)")          # variable letters do not make a new form
    assert S.form_key("XTV34(a, b)") != S.form_key("XTV34(a, a)")                         # but their pattern does


def test_caps_dedupe_min_think_and_counts_identity():
    rows = [row(i, "big", f"p{i}", think=f"t{i}" * 20) for i in range(30)]                                   # cap 10 -> 20 over cap
    rows += [row(100 + i, "absorption", f"Premises XAB0{i}(x) → XCD0{i}(x)", think=f"u{i}" * 20) for i in range(5)]   # one form -> cap 2
    rows += [row(200, "dupe", "same"), row(201, "dupe", "same")]                                              # dup prompt
    rows += [row(300, "thin", "pt", think="short")]
    pol = dict(S.POLICY, cap_per_category=10, form_cap=2, min_think_chars={"thin": 40})
    kept, c = S.select(rows, pol)
    assert sum(1 for r in kept if r["category"] == "big") == 10 and c["over_cap"] == 20
    assert sum(1 for r in kept if r["category"] == "absorption") == 2 and c["over_form_cap"] == 3
    assert c["dup_prompt"] == 1 and c["thin_think_dropped"] == 1
    assert c["in"] - c["out"] == c["over_cap"] + c["over_form_cap"] + c["dup_prompt"] + c["thin_think_dropped"]
    assert {r["sample_id"] for r in kept} <= {r["sample_id"] for r in rows}


def test_selection_is_deterministic_and_seed_sensitive():
    rows = [row(i, "big", f"p{i}", think=f"t{i}" * 20) for i in range(40)]
    pol = dict(S.POLICY, cap_per_category=10)
    a = [r["sample_id"] for r in S.select(rows, pol, 1)[0]]
    assert a == [r["sample_id"] for r in S.select(rows, pol, 1)[0]] and a != [r["sample_id"] for r in S.select(rows, pol, 2)[0]]
