"""Independent text-only verifier for propositional teacher rows (direct, clarification and repair shapes).

Self-contained: its own tokenizer, Pratt parser and truth-table evaluation; it imports nothing from any generator.
Reads only the prompt and target turns and recomputes every truth value it relies on.

  verify_text(user)          -> expected Final word for an entailment / equivalence / satisfiable prompt, or None
  verify_repair(messages)    -> True iff draft Final wrong, feedback's assignment evidence (incl. stated truth values) true,
                                corrected Final right, and the 5-turn repair shape holds
"""
from __future__ import annotations

import itertools
import re

FLIP = {"VALID": "INVALID", "INVALID": "VALID", "EQUIVALENT": "NOT EQUIVALENT", "NOT EQUIVALENT": "EQUIVALENT",
        "SATISFIABLE": "UNSATISFIABLE", "UNSATISFIABLE": "SATISFIABLE"}


BIN = {"↔": (1, lambda a, b: a == b), "→": (2, lambda a, b: (not a) or b),
       "∨": (3, lambda a, b: a or b), "∧": (4, lambda a, b: a and b)}


def tokens(s):
    out = []
    for ch in s:
        if ch.isspace():
            continue
        if ch in "()¬" or ch in BIN or ch.isalpha():
            out.append(ch)
        else:
            raise ValueError(f"bad char {ch!r}")
    return out


def parse(s):
    toks, pos = tokens(s), [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def unary():
        t = peek(); pos[0] += 1
        if t == "¬":
            f = unary(); return lambda env: not f(env)
        if t == "(":
            f = expr(0)
            if peek() != ")":
                raise ValueError("missing )")
            pos[0] += 1; return f
        if t and t.isalpha():
            return lambda env, t=t: env[t]
        raise ValueError(f"unexpected {t}")

    def expr(minp):
        lhs = unary()
        while peek() in BIN and BIN[peek()][0] > minp:
            op = peek(); pos[0] += 1
            p, fn = BIN[op]
            rhs = expr(p - 1 if op == "→" else p)  # → right-assoc
            lhs = (lambda l, r, fn: lambda env: fn(l(env), r(env)))(lhs, rhs, fn)
        return lhs
    f = expr(0)
    if pos[0] != len(toks):
        raise ValueError("trailing tokens")
    return f, sorted({c for c in toks if c.isalpha()})


def verify_text(user):
    """Return the expected Final word from the prompt text alone, or None."""
    lines = user.split("\n")
    if lines[0].startswith("Premises:"):
        prem = [parse(l[2:].strip()) for l in lines[1:] if l.startswith("- ")]
        concl = next(l for l in lines if l.startswith("Conclusion:")).split(":", 1)[1]
        c = parse(concl.strip())
        at = sorted({a for _, s in prem + [c] for a in s})
        ok = True
        for bits in itertools.product([False, True], repeat=len(at)):
            e = dict(zip(at, bits))
            if all(f(e) for f, _ in prem) and not c[0](e):
                ok = False
        return "VALID" if ok else "INVALID"
    if lines[0].startswith("Formula A:"):
        a = parse(lines[0].split(":", 1)[1].strip()); b = parse(lines[1].split(":", 1)[1].strip())
        at = sorted(set(a[1]) | set(b[1]))
        same = all(a[0](dict(zip(at, bits))) == b[0](dict(zip(at, bits)))
                   for bits in itertools.product([False, True], repeat=len(at)))
        return "EQUIVALENT" if same else "NOT EQUIVALENT"
    if lines[0].startswith("Formula set:"):
        fs = [parse(l[2:].strip()) for l in lines[1:] if l.startswith("- ")]
        at = sorted({a for _, s in fs for a in s})
        sat = any(all(f(dict(zip(at, bits))) for f, _ in fs)
                  for bits in itertools.product([False, True], repeat=len(at)))
        return "SATISFIABLE" if sat else "UNSATISFIABLE"
    return None


def fmt(env):
    return ", ".join(f"{k}={'T' if v else 'F'}" for k, v in env.items())


def parse_env(s):
    return {k: v == "T" for k, v in (x.split("=") for x in s.split(", "))}


def problem(user):
    """(kind, formulas, atoms) parsed from the prompt text with the independent parser."""
    lines = user.split("\n")
    if lines[0].startswith("Premises:"):
        prem = [parse(l[2:]) for l in lines if l.startswith("- ")]
        c = parse(next(l for l in lines if l.startswith("Conclusion:")).split(":", 1)[1])
        return "entailment", prem + [c]
    if lines[0].startswith("Formula A:"):
        return "equivalence", [parse(l.split(":", 1)[1]) for l in lines[:2]]
    return "satisfiable", [parse(l[2:]) for l in lines if l.startswith("- ")]


def atoms(fs):
    return sorted({a for _, s in fs for a in s})


def assigns(fs):
    at = atoms(fs)
    return [dict(zip(at, b)) for b in itertools.product([False, True], repeat=len(at))]


def verify_repair(msgs):
    """Independent check from text: draft wrong, feedback evidence true, corrected Final right."""
    if [m["role"] for m in msgs] != ["system", "user", "assistant", "user", "assistant"]:
        return False
    user, draft, fb, fixed = (msgs[i]["content"] for i in (1, 2, 3, 4))
    truth = verify_text(user)
    d_final, f_final = draft.rsplit("Final: ", 1)[-1].strip(), fixed.rsplit("Final: ", 1)[-1].strip()
    if d_final == truth or f_final != truth or d_final != FLIP.get(truth):
        return False
    kind, fs = problem(user)
    m = re.search(r"(?:assignment|At) ([A-Z]=[TF](?:, [A-Z]=[TF])*)", fb)
    if not m:
        return False
    e = parse_env(m.group(1))
    if set(e) != set(atoms(fs)):
        return False
    if kind == "entailment":
        *prem, c = fs
        k = re.search(r"premise (\d+) false", fb)
        if k:  # bogus counterexample: premise k really false there
            return not prem[int(k.group(1)) - 1][0](e) and truth == "VALID"
        return all(p[0](e) for p in prem) and not c[0](e) and truth == "INVALID"
    if kind == "equivalence":
        a, b = fs
        tv = lambda x: "T" if x else "F"
        if "do not differ" in fb:
            both = re.search(r"both formulas are ([TF])", fb)
            return bool(both) and a[0](e) == b[0](e) and both.group(1) == tv(a[0](e)) and truth == "EQUIVALENT"
        ab = re.search(r"A is ([TF]) and B is ([TF])", fb)
        return bool(ab) and ab.groups() == (tv(a[0](e)), tv(b[0](e))) and a[0](e) != b[0](e) and truth == "NOT EQUIVALENT"
    k = re.search(r"formula (\d+) false", fb)
    if k:
        return not fs[int(k.group(1)) - 1][0](e) and truth == "UNSATISFIABLE"
    return all(f[0](e) for f in fs) and truth == "SATISFIABLE"
