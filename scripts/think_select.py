#!/usr/bin/env python3
"""Select/cut step between think_transform and training (schema think-select/1; re-implemented 2026-10-15 from the recipe recorded in
think-v13-english/manifest.json after the original script was lost; D-20261002-146).

    python3 scripts/think_select.py --rows DIR/rows.jsonl --out DATASET_DIR [--cap 2000] [--form-cap 8] [--seed 1]

Input: think_transform rows (sample_id, trainer_domain, category, messages, target_turn_indices, think, answer, format).
Policy (defaults = the v13 recipe): process rows in "adapter hash order" (sha256(seed|sample_id)); drop rows below the per-category
min_think_chars; exact-dedupe on final_user_prompt and on think_text (first in hash order wins); form cap: at most `form_cap` rows per
prompt FORM in the logic categories (form = the final user prompt with predicate names X??## and single-letter argument variables
alpha-renamed in order of first appearance, so prompts that differ only in those names are one form); cap_per_category rows per category.
Output: DATASET_DIR/<domain>/train.jsonl (dataset-row layout: catalog_domain, category, domain, format, id, messages, partition,
target_turn_indices, training_eligible) and DATASET_DIR/manifest.json.
Runtime invariants (the script aborts instead of writing if any fails): every category <= cap; every form-capped category <= form_cap per
form; zero duplicate final_user_prompt; zero duplicate think_text; min_think_chars respected; output is a strict subset of the input
(by sample_id, nothing invented); dropped counts sum to exactly in - out.
NOT bit-reproducing v13: v13's input came from catalogue state 303d0a6d9e and its exact form definition is unrecorded; this is the
same policy, not the same bytes."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

POLICY = {
    "cap_per_category": 2000, "drop_formats": [], "exact_dedupe": ["final_user_prompt", "think_text"], "form_cap": 8,
    "form_cap_categories": ["absorption", "de-morgan-nested", "derivation-existential", "derivation-hypothetical", "derivation-prop-chain",
                            "derivation-universal", "disjunctive-syllogism", "exportation", "proof-by-cases"],
    "min_think_chars": {"arithmetic-constraints": 300, "critical-path": 300, "inclusion-exclusion": 300, "kinship-in-laws": 300,
                        "knights-knaves": 400, "logic-grid": 400},
    "order": "adapter hash order",
}
_PRED = re.compile(r"\bX[A-Z]{2,3}\d{2}\b")
_VAR = re.compile(r"(?<=\()([a-z])(?=\))|(?<=, )([a-z])(?=\))|(?<=\()([a-z])(?=,)")


def final_user_prompt(r) -> str:
    i = r["target_turn_indices"][-1]
    return next((m["content"] for m in reversed(r["messages"][:i]) if m["role"] == "user"), "")


def form_key(prompt: str) -> str:
    """Prompt with predicate names (X??##) and single-letter argument variables/constants alpha-renamed in order of first appearance.
    The fit against the v13 manifest's per-category form_cap_dropped (predicate-only renaming drops 390 rows, predicate+variable renaming
    1,080 vs v13's 1,158, absorption and de-morgan-nested 192/192) is CONSISTENT WITH v13 but NOT CORROBORATING: the two runs had different
    inputs (the 370-id held-out exclusion alone removes 54 rows from these nine categories, the same order as the 78-row gap), and v13's
    form definition and input catalogue (303d0a6d9e) are not recoverable. form_cap is a diversity guard: this relation enforces <= form_cap
    rows per form for a well-defined equivalence relation, so the corpus is valid either way; a different relation changes which rows
    survive, not whether it is sound. Do not cite 192/192 as proof the definition is v13's."""
    names, vs = {}, {}
    p = _PRED.sub(lambda m: names.setdefault(m.group(0), f"P{len(names)}"), prompt)
    return _VAR.sub(lambda m: vs.setdefault(m.group(0), f"v{len(vs)}"), p)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def select(rows, policy=POLICY, seed=1):
    """-> (kept rows, counts). Raises AssertionError if an invariant fails."""
    order = sorted(rows, key=lambda r: sha(f"{seed}|{r['sample_id']}"))
    c = collections.Counter(); kept = []
    seen_prompt, seen_think, per_form, per_cat = set(), set(), collections.Counter(), collections.Counter()
    fc = set(policy["form_cap_categories"])
    for r in order:
        cat = r["category"]
        if r.get("format") in policy["drop_formats"]:
            c["dropped_format"] += 1; continue
        need = policy["min_think_chars"].get(cat)
        if need and len(r["think"]) < need:
            c["thin_think_dropped"] += 1; continue
        p, t = final_user_prompt(r), r["think"]
        if p in seen_prompt:
            c["dup_prompt"] += 1; continue
        if t in seen_think:
            c["dup_think"] += 1; continue
        fk = None
        if cat in fc:
            fk = (cat, sha(form_key(p)))
            if per_form[fk] >= policy["form_cap"]:
                c["over_form_cap"] += 1; continue
        if per_cat[cat] >= policy["cap_per_category"]:
            c["over_cap"] += 1; continue
        seen_prompt.add(p); seen_think.add(t); per_cat[cat] += 1
        if fk is not None: per_form[fk] += 1
        kept.append(r)
    c["in"], c["out"] = len(rows), len(kept)
    dropped = sum(v for k, v in c.items() if k not in ("in", "out"))
    assert dropped == c["in"] - c["out"], "dropped counts do not sum to in - out"
    assert len({r["sample_id"] for r in kept}) == len(kept) and {r["sample_id"] for r in kept} <= {r["sample_id"] for r in rows}, "output is not a strict subset of the input"
    assert all(v <= policy["cap_per_category"] for v in per_cat.values()), "category over cap"
    assert all(v <= policy["form_cap"] for v in per_form.values()), "form over cap"
    assert len({final_user_prompt(r) for r in kept}) == len(kept), "duplicate final_user_prompt"
    assert len({r["think"] for r in kept}) == len(kept), "duplicate think_text"
    assert all(len(r["think"]) >= policy["min_think_chars"].get(r["category"], 0) for r in kept), "min_think_chars violated"
    return kept, dict(c)


def to_dataset_row(r):
    return {"catalog_domain": r["domain"], "category": r["category"], "domain": r["trainer_domain"], "format": r["format"], "id": r["sample_id"],
            "messages": r["messages"], "partition": "train", "target_turn_indices": r["target_turn_indices"], "training_eligible": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=POLICY["cap_per_category"]); ap.add_argument("--form-cap", type=int, default=POLICY["form_cap"])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    body = a.rows.read_bytes()
    rows = [json.loads(l) for l in body.decode().splitlines() if l.strip()]
    policy = dict(POLICY, cap_per_category=a.cap, form_cap=a.form_cap)
    kept, counts = select(rows, policy, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    domains, cats = {}, collections.Counter()
    for dom in sorted({r["trainer_domain"] for r in kept}):
        sub = [to_dataset_row(r) for r in kept if r["trainer_domain"] == dom]
        sub.sort(key=lambda d: d["id"])
        text = "".join(json.dumps(d, sort_keys=True, ensure_ascii=False) + "\n" for d in sub)
        (a.out / dom).mkdir(exist_ok=True); (a.out / dom / "train.jsonl").write_text(text)
        domains[dom] = {"rows": len(sub), "train_sha256": hashlib.sha256(text.encode()).hexdigest()}
    for r in kept: cats[r["category"]] += 1
    man = {"schema": "think-select/1", "counts": counts, "domains": domains, "categories": dict(sorted(cats.items())),
           "policy": dict(policy, note="think-select re-implementation (D-20261002-146); same policy as think-v13-english, not bit-reproducing"),
           "seed": a.seed, "think_rows_rows_sha256": hashlib.sha256(body).hexdigest(), "input_file": str(a.rows)}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"counts": counts, "domains": domains}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
