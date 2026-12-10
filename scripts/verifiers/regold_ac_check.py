#!/usr/bin/env python3
"""Independent checker for the arithmetic-constraints regold family (no LLM): re-solve each puzzle from the PROMPT by a separate
bounded enumeration (per-variable domain from the unary statements, backtracking over the rest) and confirm the filed label.

Every quantity is a whole number in 0..K. Parse the statements into predicates, enumerate the feasible assignments, evaluate the
question, derive must_be_true / must_be_false / cannot_tell. Mismatch => fail.

    python3 scripts/verifiers/regold_ac_check.py <dir>   exit 1 on any mismatch/parse failure."""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

NOUN = r"[a-z]+"


def parse_constraint(s: str):
    """Return (vars_tuple, predicate(asn)->bool) for a statement/question claim, or raise on an unknown form."""
    s = s.strip().rstrip(".")
    s = re.sub(r"^Together,\s*", "", s)
    def m(pat):
        return re.fullmatch(pat, s)
    g = m(rf"(\w+) has (\d+) more {NOUN} than (\w+)")
    if g:
        a, n, b = g.group(1), int(g.group(2)), g.group(3); return (a, b), lambda d: d[a] == d[b] + n
    g = m(rf"(\w+) has (\d+) fewer {NOUN} than (\w+)")
    if g:
        a, n, b = g.group(1), int(g.group(2)), g.group(3); return (a, b), lambda d: d[a] == d[b] - n
    g = m(rf"(\w+) has twice as many {NOUN} as (\w+)")
    if g:
        a, b = g.group(1), g.group(2); return (a, b), lambda d: d[a] == 2 * d[b]
    g = m(rf"(\w+) has three times as many {NOUN} as (\w+)")
    if g:
        a, b = g.group(1), g.group(2); return (a, b), lambda d: d[a] == 3 * d[b]
    g = m(rf"(\w+) has more {NOUN} than (\w+)")
    if g:
        a, b = g.group(1), g.group(2); return (a, b), lambda d: d[a] > d[b]
    g = m(rf"(\w+) and (\w+) have the same number of {NOUN}")
    if g:
        a, b = g.group(1), g.group(2); return (a, b), lambda d: d[a] == d[b]
    g = m(rf"(\w+) and (\w+) have (\d+) {NOUN} in total")
    if g:
        a, b, n = g.group(1), g.group(2), int(g.group(3)); return (a, b), lambda d: d[a] + d[b] == n
    g = m(rf"([\w, ]+?) and (\w+) have (\d+) {NOUN}")
    if g:
        grp = [x.strip() for x in re.split(r",\s*", g.group(1))] + [g.group(2)]
        n = int(g.group(3)); return tuple(grp), lambda d, grp=grp, n=n: sum(d[x] for x in grp) == n
    g = m(rf"(\w+) has at least (\d+) {NOUN}")
    if g:
        a, n = g.group(1), int(g.group(2)); return (a,), lambda d: d[a] >= n
    g = m(rf"(\w+) has at most (\d+) {NOUN}")
    if g:
        a, n = g.group(1), int(g.group(2)); return (a,), lambda d: d[a] <= n
    g = m(rf"(\w+) has exactly (\d+) {NOUN}")
    if g:
        a, n = g.group(1), int(g.group(2)); return (a,), lambda d: d[a] == n
    g = m(rf"(\w+) has an even number of {NOUN}")
    if g:
        a = g.group(1); return (a,), lambda d: d[a] % 2 == 0
    g = m(rf"(\w+) has an odd number of {NOUN}")
    if g:
        a = g.group(1); return (a,), lambda d: d[a] % 2 == 1
    raise ValueError(f"unparsable constraint: {s!r}")


def label(prompt: str) -> str:
    names = [x.strip() for x in re.split(r",| and ", re.search(r"Quantities: (.+?)\.", prompt).group(1)) if x.strip()]
    K = int(re.search(r"whole number from \d+ to (\d+)", prompt).group(1))
    cons = [parse_constraint(c) for c in re.findall(r"^\d+\.\s*(.+)$", prompt, re.M)]
    qvars, qpred = parse_constraint(re.search(r"certain that (.+?), certain that this is not so", prompt).group(1))
    # per-variable domain from the unary (single-var) constraints; others pruned during backtracking
    dom = {v: [x for x in range(K + 1)] for v in names}
    unary = [(vs, p) for vs, p in cons if len(vs) == 1]
    for (v,), p in unary:
        dom[v] = [x for x in dom[v] if p({v: x})]
    multi = [(vs, p) for vs, p in cons if len(vs) > 1]
    survivors = []

    order = sorted(names, key=lambda v: len(dom[v]))

    def bt(i, asn):
        if i == len(order):
            survivors.append(dict(asn)); return
        v = order[i]
        for x in dom[v]:
            asn[v] = x
            ok = all(p(asn) for vs, p in multi if all(u in asn for u in vs))
            if ok:
                bt(i + 1, asn)
        del asn[v]

    bt(0, {})
    if not survivors:
        return "INCONSISTENT"
    holds = [qpred(a) for a in survivors]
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
                if bad <= 5:
                    print(f"MISMATCH {sp} {r['id'][:24]} answer={r['answer']} checker={got}")
    print(f"regold arithmetic-constraints independent check: {n - bad}/{n} agree, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
