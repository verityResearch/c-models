#!/usr/bin/env python3
"""Independent answer check of mwQwen's English forms and mutants (D-20261002-109): every answer is recomputed from the
PROMPT TEXT alone with a parser written here (not mwQwen's generator or evaluator).

    python3 scripts/verify_english_forms.py forms.jsonl [mutants.jsonl]

Types: truth_table (validity), biconditional_chain (value under a stated full assignment), nested_negation (double-negation
simplification), bayes_2_tests (exact posterior, 4 decimals), ev_die (only the `no reroll` policy: the reroll policies are not
defined precisely enough in the prompt to recompute). repair and clarification have no computable answer (judge-only).
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

TOK = re.compile(r"\s*(<->|->|~|\^|v|\(|\)|[A-Z])")


def tokens(text):
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = TOK.match(text, pos)
        if not m:
            raise ValueError(f"bad token at {text[pos:pos + 8]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


def parse(toks):
    """~ binds tightest, then ^, then v, then ->, then <-> (<-> and -> associate to the right? no: <-> left, -> right)."""
    pos = [0]
    peek = lambda: toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def bicond():
        node = imp()
        while peek() == "<->":
            take()
            node = ("<->", node, imp())
        return node

    def imp():
        node = disj()
        if peek() == "->":
            take()
            return ("->", node, imp())
        return node

    def disj():
        node = conj()
        while peek() == "v":
            take()
            node = ("v", node, conj())
        return node

    def conj():
        node = neg()
        while peek() == "^":
            take()
            node = ("^", node, neg())
        return node

    def neg():
        t = take()
        if t == "~":
            return ("~", neg())
        if t == "(":
            node = bicond()
            if take() != ")":
                raise ValueError("unbalanced")
            return node
        if re.fullmatch(r"[A-Z]", t):
            return ("atom", t)
        raise ValueError("unexpected " + t)

    node = bicond()
    if pos[0] != len(toks):
        raise ValueError("trailing tokens")
    return node


def ev(node, env):
    k = node[0]
    if k == "atom":
        return env[node[1]]
    if k == "~":
        return not ev(node[1], env)
    a, b = ev(node[1], env), ev(node[2], env)
    return {"^": a and b, "v": a or b, "->": (not a) or b, "<->": a == b}[k]


def atoms(node):
    return {node[1]} if node[0] == "atom" else set().union(*(atoms(c) for c in node[1:]))


def final_of(prompt: str, family: str):
    if family == "truth_table":
        f = re.search(r"Is the formula (.+?) valid", prompt).group(1)
        n = parse(tokens(f)); names = sorted(atoms(n))
        return "true" if all(ev(n, dict(zip(names, vals))) for vals in itertools.product([True, False], repeat=len(names))) else "false"
    if family == "biconditional_chain":
        m = re.search(r"assignment ((?:[A-Z]=(?:T|F|true|false)(?:, )?)+), is the formula (.+?) true or false", prompt)
        env = {k: v in ("T", "true") for k, v in (x.split("=") for x in m.group(1).split(", "))}
        return "true" if ev(parse(tokens(m.group(2))), env) else "false"
    if family == "nested_negation":
        f = re.search(r"conjunction: (.+?)\.\s*\n", prompt + "\n").group(1)
        parts = []
        for conj in f.split(" ^ "):
            n = parse(tokens(conj)); neg = 0
            while n[0] == "~":
                neg += 1; n = n[1]
            if n[0] != "atom":
                raise ValueError("not a negated atom")
            parts.append(("~" if neg % 2 else "") + n[1])
        return " ^ ".join(parts)
    if family == "bayes_2_tests":
        prev = Fraction(re.search(r"affects ([\d.]+)%", prompt).group(1)) / 100
        (sa, pa), (sb, pb) = [(Fraction(a) / 100, Fraction(b) / 100) for a, b in re.findall(r"sensitivity ([\d.]+)% and specificity ([\d.]+)%", prompt)]
        if any(not 0 <= q <= 1 for q in (prev, sa, pa, sb, pb)):
            raise ValueError("probability outside 0..100 percent")
        num = prev * sa * sb
        p = num / (num + (1 - prev) * (1 - pa) * (1 - pb))
        return str(Decimal(p.numerator) / Decimal(p.denominator)).__class__ and str((Decimal(p.numerator) / Decimal(p.denominator)).quantize(Decimal("0.0001"), ROUND_HALF_UP))
    if family == "ev_die":
        n = int(re.search(r"(\d+)-sided", prompt).group(1))
        if re.search(r"re-?roll", prompt) and "no reroll" not in prompt:
            return None
        s = sum((k if k % 2 == 0 else -k) for k in range(1, n + 1))
        return str((Decimal(s) / Decimal(n)).quantize(Decimal("0.0001"), ROUND_HALF_UP))
    return None


def main(argv):
    forms = [json.loads(l) for l in open(argv[0])]
    out, bad = Counter(), []
    answers = {}
    for r in forms:
        fam = r["sub_type"]
        try:
            got = final_of(r["prompt"], fam)
        except Exception as e:
            out[(fam, "parse-error")] += 1; bad.append((r["id"], fam, str(e)[:60])); continue
        stored = r.get("answer") if "answer" in r else r.get("simplified")
        if fam in ("repair", "clarification") or got is None:
            out[(fam, "not computable")] += 1; continue
        answers[r["id"]] = got
        ok = str(got) == str(stored) if stored is not None else True
        out[(fam, "ok" if ok else "MISMATCH")] += 1
        if not ok:
            bad.append((r["id"], fam, f"stored {stored} vs computed {got}"))
    print("forms:", json.dumps({f"{a}/{b}": n for (a, b), n in sorted(out.items())}, indent=1))
    for b in bad[:12]:
        print("  ", b)
    if len(argv) > 1:
        m = Counter()
        for x in map(json.loads, open(argv[1])):
            fam = x["sub_type"]
            if fam in ("repair", "clarification"):
                m[(fam, "judge-only")] += 1; continue
            try:
                got = final_of(x["prompt"], fam)
            except Exception:
                m[(fam, "UNPARSEABLE")] += 1; continue
            if got is None or x["form_id"] not in answers if "form_id" in x else True:
                m[(fam, "not computable")] += 1; continue
            m[(fam, "answer changed" if got != answers[x["form_id"]] else "same answer")] += 1
        print("mutants:", json.dumps({f"{a}/{b}": n for (a, b), n in sorted(m.items())}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
