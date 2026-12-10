"""Independent text-only verifier for exact-probability teacher rows (urn with/without replacement, two-dice sum,
conditional two-dice). Imports nothing from any generator: it extracts the quantities from the prompt wording and
BRUTE-FORCES the outcome space (ordered draws / all 36 dice outcomes); no combinatorial formula is used.

  verify_text(prompt) -> Fraction or None (None = unparseable, which the caller must treat as a reject)
  fmt(Fraction)       -> the row's Final format ("0", "1", "a/b")
"""
from __future__ import annotations

import itertools
import re
from fractions import Fraction


def verify_text(q):
    """Brute-force probability of the prompt, or None when the wording is not understood (the caller must reject).

    Any wording this parser does not recognise returns None; in particular a prompt that conditions on something it
    has no rule for never falls back to an unconditional probability (D-20261002-75)."""
    try:
        return _verify_text(q)
    except (AttributeError, ValueError, KeyError, TypeError, StopIteration):
        return None


def _verify_text(q):
    low = q.lower()
    m = re.search(r"(\d+) (\w+) and (\d+) (\w+) (?:balls|marbles|tokens|chips|beads|tiles)", low) or \
        re.search(r"(\d+) (\w+) (?:balls|marbles|tokens|chips|beads|tiles) (?:and|together with) (\d+) (\w+) (?:balls|marbles|tokens|chips|beads|tiles)", low)
    if m and "dice" not in low and "cube" not in low:
        c1, n1, c2, n2 = m.group(2), int(m.group(1)), m.group(4), int(m.group(3))
        n = int(re.search(r"(?:takes|pulling|remove) (\d+)", low).group(1))
        k, col = re.search(r"(?:exactly|precisely) (\d+)(?: of the \w+ taken are| come out) (\w+)", low).groups() if \
            re.search(r"(?:exactly|precisely) (\d+)(?: of the \w+ taken are| come out) (\w+)", low) else \
            reversed(re.search(r"count of (\w+) \w+ you removed is exactly (\d+)", low).groups())
        k = int(k)
        cnt = {c1: n1, c2: n2}
        balls = [1] * cnt[col] + [0] * (n1 + n2 - cnt[col])
        repl = any(x in low for x in ("returning each", "replacing each"))
        outs = list(itertools.product(range(len(balls)), repeat=n)) if repl else list(itertools.permutations(range(len(balls)), n))
        return Fraction(sum(1 for o in outs if sum(balls[i] for i in o) == k), len(outs))
    if "dice" in low or "cube" in low:
        conds = {"the first die shows an even number": lambda a, b: a % 2 == 0,
                 "at least one die shows a 6": lambda a, b: 6 in (a, b),
                 "the two dice show different numbers": lambda a, b: a != b}
        cond = next((f for c, f in conds.items() if c in low), None)
        if cond is None:
            # a plain dice prompt asks only about the score; ANY other conditioning cue is unknown wording: never answer
            # unconditionally for it. Strip the question about the score, and what remains must hold no event language.
            rest = re.sub(r"(total|score|sum)[^.?]*", " ", low)
            if re.search(r"\b(condition\w*|given|knowing|told|reports?|shows?|shown|known|only if|provided|suppose|assum\w*|fact that|at least one|different|same|equal|even|odd|prime|first die|second die|either)\b", rest):
                return None
        if cond:
            t = int(re.search(r"(?:total is|score of|sum equals) (\d+)", low).group(1))
            sp = [(a, b) for a in range(1, 7) for b in range(1, 7) if cond(a, b)]
            return Fraction(sum(a + b == t for a, b in sp), len(sp))
        op, t = re.search(r"(equals|at least|at most) (\d+)", low).groups()
        t = int(t)
        f = {"equals": lambda s: s == t, "at least": lambda s: s >= t, "at most": lambda s: s <= t}[op]
        return Fraction(sum(f(a + b) for a in range(1, 7) for b in range(1, 7)), 36)
    return None


def fmt(p):
    return str(p.numerator) if p.denominator == 1 else f"{p.numerator}/{p.denominator}"


def verify_row(row):
    msgs = row["messages"]
    want = verify_text(msgs[1]["content"])
    got = msgs[-1]["content"].rsplit("Final:", 1)
    return want is not None and len(got) == 2 and got[1].strip() == fmt(want)
