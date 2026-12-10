#!/usr/bin/env python3
"""Independent checker for the logic-grid regold family (no LLM): re-solve each puzzle from the PROMPT by a separate
pet-permutation x drink-permutation enumeration and confirm the filed label.

Each person keeps one pet and drinks one drink, all distinct. Enumerate every (pet assignment, drink assignment), keep those
satisfying every clue, evaluate the question over survivors, derive must_be_true / must_be_false / cannot_tell. Mismatch => fail.

    python3 scripts/verifiers/regold_lg_check.py <dir>   exit 1 on any mismatch/parse failure."""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path


def _clue_fn(c: str):
    c = c.strip().rstrip(".")
    m = re.fullmatch(r"The person who keeps the (\w+) does not drink (\w+)", c)
    if m:
        g, d = m.groups(); return lambda pet, dr: all(not (pet[p] == g and dr[p] == d) for p in pet)
    m = re.fullmatch(r"The person who keeps the (\w+) drinks (\w+)", c)
    if m:
        g, d = m.groups(); return lambda pet, dr: all((dr[p] == d) for p in pet if pet[p] == g)
    m = re.fullmatch(r"(\w+) does not keep the (\w+)", c)
    if m:
        p, g = m.groups(); return lambda pet, dr: pet[p] != g
    m = re.fullmatch(r"(\w+) does not drink (\w+)", c)
    if m:
        p, d = m.groups(); return lambda pet, dr: dr[p] != d
    m = re.fullmatch(r"Either (\w+) or (\w+) keeps the (\w+)", c)
    if m:
        a, b, g = m.groups(); return lambda pet, dr: pet[a] == g or pet[b] == g
    m = re.fullmatch(r"Either (\w+) or (\w+) drinks (\w+)", c)
    if m:
        a, b, d = m.groups(); return lambda pet, dr: dr[a] == d or dr[b] == d
    m = re.fullmatch(r"(\w+) keeps either the (\w+) or the (\w+)", c)
    if m:
        p, g1, g2 = m.groups(); return lambda pet, dr: pet[p] in (g1, g2)
    m = re.fullmatch(r"(\w+) drinks either (\w+) or (\w+)", c)
    if m:
        p, d1, d2 = m.groups(); return lambda pet, dr: dr[p] in (d1, d2)
    m = re.fullmatch(r"(\w+) keeps the (\w+)", c)
    if m:
        p, g = m.groups(); return lambda pet, dr: pet[p] == g
    m = re.fullmatch(r"(\w+) drinks (\w+)", c)
    if m:
        p, d = m.groups(); return lambda pet, dr: dr[p] == d
    raise ValueError(f"unparsable clue: {c!r}")


def _query_fn(q: str):
    q = q.strip()
    m = re.fullmatch(r"the person who keeps the (\w+) drinks (\w+)", q)
    if m:
        g, d = m.groups(); return lambda pet, dr: all(dr[p] == d for p in pet if pet[p] == g)
    m = re.fullmatch(r"the person who drinks (\w+) keeps the (\w+)", q)
    if m:
        d, g = m.groups(); return lambda pet, dr: all(pet[p] == g for p in dr if dr[p] == d)
    m = re.fullmatch(r"(\w+) keeps the (\w+)", q)
    if m:
        p, g = m.groups(); return lambda pet, dr: pet[p] == g
    m = re.fullmatch(r"(\w+) drinks (\w+)", q)
    if m:
        p, d = m.groups(); return lambda pet, dr: dr[p] == d
    raise ValueError(f"unparsable question: {q!r}")


def label(prompt: str) -> str:
    people = [x.strip() for x in re.split(r",| and ", re.search(r"People: (.+?)\.", prompt).group(1)) if x.strip()]
    pets = [x.strip() for x in re.split(r",| and ", re.search(r"Pets: (.+?)\.", prompt).group(1)) if x.strip()]
    drinks = [x.strip() for x in re.split(r",| and ", re.search(r"Drinks: (.+?)\.", prompt).group(1)) if x.strip()]
    clues = [_clue_fn(c) for c in re.findall(r"^\d+\.\s*(.+)$", prompt, re.M)]
    qfn = _query_fn(re.search(r"certain that (.+?), certain that this is not so", prompt).group(1))
    survivors = []
    for pp in itertools.permutations(pets):
        petasn = dict(zip(people, pp))
        for dp in itertools.permutations(drinks):
            drasn = dict(zip(people, dp))
            if all(cl(petasn, drasn) for cl in clues):
                survivors.append((petasn, drasn))
    if not survivors:
        return "INCONSISTENT"
    holds = [qfn(pa, da) for pa, da in survivors]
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
    print(f"regold logic-grid independent check: {n - bad}/{n} agree, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
