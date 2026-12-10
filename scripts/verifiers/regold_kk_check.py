#!/usr/bin/env python3
"""Independent checker for the knights-knaves regold family (no LLM): re-solve each puzzle from the PROMPT by a separate 2^n
enumeration and confirm the filed label, so a regenerated gold trace can only be filed if its answer is provably right.

For each row: parse the inhabitants and the numbered statements, enumerate every knight/knave assignment, keep the assignments
under which every statement is consistent (speaker is a knight iff its claim is true), evaluate the question's claim over the
survivors, and derive must_be_true / must_be_false / cannot_tell by counting. Mismatch with the row's `answer` => fail.

    python3 scripts/verifiers/regold_kk_check.py <dir>   (dir has train.jsonl, eval.jsonl)  exit 1 on any mismatch/parse failure."""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path


def eval_claim(claim: str, asn: dict) -> bool:
    c = claim.strip().rstrip(".").strip()
    m = re.fullmatch(r"(\w+) would say that (.+)", c)
    if m:
        return (asn[m.group(1)]) == eval_claim(m.group(2), asn)   # knight says P truthfully; knave would say P iff not P
    m = re.fullmatch(r"[Ee]ither (\w+) or (\w+) is a knight", c)
    if m:
        return asn[m.group(1)] or asn[m.group(2)]
    m = re.fullmatch(r"At least one of (\w+) and (\w+) is a knight", c)
    if m:
        return asn[m.group(1)] or asn[m.group(2)]
    m = re.fullmatch(r"At least one of (\w+) and (\w+) is a knave", c)
    if m:
        return (not asn[m.group(1)]) or (not asn[m.group(2)])
    m = re.fullmatch(r"(?:Both )?(\w+) and (\w+) are knights", c)
    if m:
        return asn[m.group(1)] and asn[m.group(2)]
    m = re.fullmatch(r"(?:Both )?(\w+) and (\w+) are knaves", c)
    if m:
        return (not asn[m.group(1)]) and (not asn[m.group(2)])
    m = re.fullmatch(r"(\w+) and (\w+) are the same kind", c)
    if m:
        return asn[m.group(1)] == asn[m.group(2)]
    m = re.fullmatch(r"(\w+) and (\w+) are different kinds", c)
    if m:
        return asn[m.group(1)] != asn[m.group(2)]
    m = re.fullmatch(r"If (\w+) is a knight then (\w+) is a knight", c)
    if m:
        return (not asn[m.group(1)]) or asn[m.group(2)]
    m = re.fullmatch(r"Exactly one of (\w+) and (\w+) is a knight", c)
    if m:
        return asn[m.group(1)] != asn[m.group(2)]
    m = re.fullmatch(r"Exactly one of (\w+) and (\w+) is a knave", c)
    if m:
        return asn[m.group(1)] != asn[m.group(2)]
    m = re.fullmatch(r"(\w+) is a knight", c)
    if m:
        return asn[m.group(1)]
    m = re.fullmatch(r"(\w+) is a knave", c)
    if m:
        return not asn[m.group(1)]
    raise ValueError(f"unparsable claim: {c!r}")


def label(prompt: str) -> str:
    names = re.search(r"Inhabitants?: (.+?)\.", prompt).group(1)
    names = [n.strip() for n in re.split(r",| and ", names) if n.strip()]
    stmts = re.findall(r"^\d+\.\s*(\w+) says: (.+)$", prompt, re.M)
    qm = re.search(r"certain that (.+?), certain that this is not so", prompt)
    qclaim = qm.group(1)
    survivors = []
    for bits in itertools.product([True, False], repeat=len(names)):
        asn = dict(zip(names, bits))
        if all(asn[s] == eval_claim(claim, asn) for s, claim in stmts):
            survivors.append(asn)
    if not survivors:
        return "INCONSISTENT"
    holds = [eval_claim(qclaim, a) for a in survivors]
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
    print(f"regold knights-knaves independent check: {n - bad}/{n} agree, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
