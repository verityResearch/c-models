#!/usr/bin/env python3
"""Independent checker for the kinship-in-laws regold family (no LLM): re-solve each puzzle from the PROMPT by a separate
enumeration over every admissible parent assignment and confirm the filed label.

Every person in generations 2..G has exactly one parent in the generation directly above; marriages are given and a married
couple may never share an ancestor (blood relatives). Enumerate every parent assignment consistent with that rule and the
numbered Facts, evaluate the question relation over survivors, derive must_be_true / must_be_false / cannot_tell.
Mismatch => fail.

    python3 scripts/verifiers/regold_kin_check.py <dir>   exit 1 on any mismatch/parse failure."""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path


def anc_incl(par, p):
    """Set of p and all ancestors of p."""
    out = {p}
    cur = par.get(p)
    while cur is not None:
        out.add(cur)
        cur = par.get(cur)
    return out


def sibling(par, a, b):
    return a != b and par.get(a) is not None and par.get(a) == par.get(b)


def rel(claim: str, par, couples):
    """Evaluate a kinship/in-law relation claim against the model (parent dict, list of frozenset couples)."""
    c = claim.strip().rstrip(".")
    spouse = {}
    for cp in couples:
        a, b = tuple(cp)
        spouse.setdefault(a, []).append(b)
        spouse.setdefault(b, []).append(a)

    def gp(x):  # grandparent
        return par.get(par.get(x))

    m = re.fullmatch(r"(\w+) is the parent of (\w+)", c)
    if m:
        a, b = m.groups(); return par.get(b) == a
    m = re.fullmatch(r"(\w+) is not the parent of (\w+)", c)
    if m:
        a, b = m.groups(); return par.get(b) != a
    m = re.fullmatch(r"(\w+) is a grandparent of (\w+)", c)
    if m:
        a, b = m.groups(); return gp(b) == a
    m = re.fullmatch(r"(\w+) is a great-grandparent of (\w+)", c)
    if m:
        a, b = m.groups(); return par.get(gp(b)) == a
    m = re.fullmatch(r"(\w+) is an ancestor of (\w+)", c)
    if m:
        a, b = m.groups(); return a != b and a in anc_incl(par, b)
    m = re.fullmatch(r"(\w+) and (\w+) have the same parent", c)
    if m:
        a, b = m.groups(); return par.get(a) is not None and par.get(a) == par.get(b)
    m = re.fullmatch(r"(\w+) and (\w+) have different parents", c)
    if m:
        a, b = m.groups(); return par.get(a) != par.get(b)
    m = re.fullmatch(r"(\w+) and (\w+) are blood relatives", c)
    if m:
        a, b = m.groups(); return a != b and bool(anc_incl(par, a) & anc_incl(par, b))
    m = re.fullmatch(r"(\w+) is a sibling of (\w+)'s parent", c)
    if m:
        a, b = m.groups(); return sibling(par, a, par.get(b))
    m = re.fullmatch(r"(\w+) and (\w+) are siblings", c)
    if m:
        a, b = m.groups(); return sibling(par, a, b)
    m = re.fullmatch(r"(\w+) and (\w+) are first cousins", c)
    if m:
        a, b = m.groups(); return sibling(par, par.get(a), par.get(b))
    m = re.fullmatch(r"(\w+) and (\w+) are second cousins", c)
    if m:
        a, b = m.groups()
        ga, gb = gp(a), gp(b)
        return ga is not None and gb is not None and sibling(par, ga, gb) \
            and not sibling(par, par.get(a), par.get(b)) and par.get(a) != par.get(b)
    m = re.fullmatch(r"(\w+) is a parent-in-law of (\w+)", c)
    if m:
        a, b = m.groups(); return any(par.get(s) == a for s in spouse.get(b, []))
    m = re.fullmatch(r"(\w+) and (\w+) are siblings-in-law", c)
    if m:
        a, b = m.groups()
        return any(sibling(par, a, s) for s in spouse.get(b, [])) \
            or any(sibling(par, s, b) for s in spouse.get(a, []))
    m = re.fullmatch(r"(\w+) and (\w+) are co-parents-in-law", c)
    if m:
        a, b = m.groups()
        return any((par.get(x) == a and par.get(y) == b) or (par.get(x) == b and par.get(y) == a)
                   for cp in couples for x, y in [tuple(cp)])
    raise ValueError(f"unparsable claim: {c!r}")


def parse(prompt: str):
    gens = [[x.strip() for x in re.split(r",| and ", g) if x.strip()]
            for g in re.findall(r"Generation \d+: (.+?)\.", prompt)]
    mline = re.search(r"Marriages: (.+)", prompt).group(1).strip()
    couples = []
    if mline.lower() != "none":
        for seg in mline.split(";"):
            nm = re.findall(r"[A-Z][a-z]+", seg)
            if len(nm) == 2:
                couples.append(frozenset(nm))
    facts = re.findall(r"^\d+\.\s*(.+)$", prompt, re.M)
    q = re.search(r"certain that (.+?), certain that this is not so", prompt).group(1)
    return gens, couples, facts, q


def label(prompt: str) -> str:
    gens, couples, facts, q = parse(prompt)
    # each person in gens[i] (i>=1) chooses a parent in gens[i-1]
    kids, choicelists = [], []
    for i in range(1, len(gens)):
        for person in gens[i]:
            kids.append(person)
            choicelists.append(gens[i - 1])
    holds = []
    for combo in itertools.product(*choicelists):
        par = dict(zip(kids, combo))
        # structural rule: married couples share no ancestor
        if any(anc_incl(par, a) & anc_incl(par, b) for cp in couples for a, b in [tuple(cp)]):
            continue
        if not all(rel(f, par, couples) for f in facts):
            continue
        holds.append(rel(q, par, couples))
    if not holds:
        return "INCONSISTENT"
    if all(holds):
        return "must_be_true"
    if not any(holds):
        return "must_be_false"
    return "cannot_tell"


def main(argv=None) -> int:
    d = Path((argv or sys.argv[1:])[0])
    bad = n = 0
    for sp in ("train", "eval"):
        f = d / f"{sp}.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            try:
                got = label(r["prompt"])
            except Exception as e:
                got = f"EXC {e}"
            if got != r["answer"]:
                bad += 1
                if bad <= 8:
                    print(f"MISMATCH {sp} {r['id'][:24]} answer={r['answer']} checker={got}")
    print(f"regold kinship-in-laws independent check: {n - bad}/{n} agree, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
