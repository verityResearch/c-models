#!/usr/bin/env python3
"""Independent checker for the inclusion-exclusion regold family (no LLM): re-solve each puzzle from the PROMPT by a separate
enumeration over Venn-region population vectors and confirm the filed label.

People are interchangeable, so a world is a count for each of the 2^A activity-subsets ("regions") summing to the group size.
Enumerate every such vector satisfying the Facts, evaluate the question predicate, derive must_be_true / must_be_false /
cannot_tell. Mismatch => fail.

    python3 scripts/verifiers/regold_ie_check.py <dir>   exit 1 on any mismatch/parse failure."""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path


def _selector(phrase: str, acts):
    """Return a function region(frozenset)->bool selecting the regions a 'take part in ...' phrase counts."""
    p = phrase.strip()
    if p == "none of the activities":
        return lambda r: len(r) == 0
    m = re.fullmatch(r"all (?:two|three) activities", p)
    if m:
        return lambda r: r == frozenset(acts)
    m = re.fullmatch(r"exactly two activities", p)
    if m:
        return lambda r: len(r) == 2
    m = re.fullmatch(r"both (\w+) and (\w+)", p)
    if m:
        a, b = m.group(1), m.group(2); return lambda r: a in r and b in r
    m = re.fullmatch(r"(\w+) or (\w+) \(or both\)", p)
    if m:
        a, b = m.group(1), m.group(2); return lambda r: a in r or b in r
    m = re.fullmatch(r"(\w+)", p)
    if m and m.group(1) in acts:
        a = m.group(1); return lambda r: a in r
    raise ValueError(f"unparsable selector: {phrase!r}")


def _predicate(claim: str, acts, regions):
    """Return pred(counts)->bool for a '<cmp> N people take part in <phrase>' claim."""
    m = re.fullmatch(r"(exactly|at least|at most) (\d+) people take part in (.+)", claim.strip().rstrip("."))
    if not m:
        raise ValueError(f"unparsable claim: {claim!r}")
    cmp_, n, phrase = m.group(1), int(m.group(2)), m.group(3)
    sel = _selector(phrase, acts)
    idx = [i for i, r in enumerate(regions) if sel(r)]

    def total(counts):
        return sum(counts[i] for i in idx)

    if cmp_ == "exactly":
        return lambda c: total(c) == n
    if cmp_ == "at least":
        return lambda c: total(c) >= n
    return lambda c: total(c) <= n


def _vectors(n, k):
    """All nonneg integer vectors of length k summing to n (weak compositions)."""
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _vectors(n - first, k - 1):
            yield (first,) + rest


def label(prompt: str) -> str:
    N = int(re.search(r"group of (\d+) people", prompt).group(1))
    acts = [x.strip() for x in re.split(r",| and ", re.search(r"Activities: (.+?)\.", prompt).group(1)) if x.strip()]
    regions = [frozenset(c) for i in range(len(acts) + 1) for c in itertools.combinations(acts, i)]
    facts = [_predicate(c, acts, regions) for c in re.findall(r"^\d+\.\s*(.+)$", prompt, re.M)]
    q = _predicate(re.search(r"certain that (.+?), certain that this is not so", prompt).group(1), acts, regions)
    holds = []
    for v in _vectors(N, len(regions)):
        if all(f(v) for f in facts):
            holds.append(q(v))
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
                if bad <= 5:
                    print(f"MISMATCH {sp} {r['id'][:24]} answer={r['answer']} checker={got}")
    print(f"regold inclusion-exclusion independent check: {n - bad}/{n} agree, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
