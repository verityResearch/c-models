#!/usr/bin/env python3
"""Per-family diversity report for sc_behaviour rounds (contracts, canonical forms, rows/form, entropy, reason spread, outcome/ask mix, gate flags)."""
import collections, glob, json, math, sys
root = sys.argv[1]
rows = [json.loads(l) for f in sorted(glob.glob(f"{root}/*/train.jsonl") + glob.glob(f"{root}/*/eval.jsonl")) for l in open(f)]
fam = collections.defaultdict(list)
for r in rows: fam[r["family"]].append(r)
out = {}
for k, v in sorted(fam.items()):
    n = len(v); ans = collections.Counter(r["answer"] for r in v)
    H = -sum(c / n * math.log2(c / n) for c in ans.values())
    forms = collections.Counter(r["canonical_form"] for r in v)
    rev = [r for r in v if r["outcome"] == "reverts"]
    rs = collections.Counter(r["reason"] for r in rev)
    o = {"rows": n, "contracts": len({r["contract_id"] for r in v}), "forms": len(forms), "max_rows_per_form": max(forms.values()),
         "answer_entropy_bits": round(H, 2), "top_answer_share": round(ans.most_common(1)[0][1] / n, 3),
         "revert_share": round(len(rev) / n, 3), "distinct_reasons": len(rs),
         "top_reason_share_of_reverts": round(rs.most_common(1)[0][1] / max(1, len(rev)), 3) if rev else 0,
         "asks": dict(collections.Counter(r["receipt"]["ask"] for r in v))}
    o["below_gate"] = bool(o["contracts"] < 40 or o["forms"] < 30 or o["max_rows_per_form"] > 6 or o["top_reason_share_of_reverts"] > 0.10 or H < 3)
    out[k] = o
json.dump(out, open(f"{root}/diversity.json", "w"), indent=1, sort_keys=True)
for k, o in out.items(): print(k, o["rows"], "c", o["contracts"], "f", o["forms"], "maxf", o["max_rows_per_form"], "H", o["answer_entropy_bits"], "topR", o["top_reason_share_of_reverts"], "rev", o["revert_share"], "BELOW" if o["below_gate"] else "ok")
