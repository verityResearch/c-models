"""Structural audit for masked-composition (C) samples (spec §9.3; codex MED 4 / HIGH 1).

`trap_attempts == K` is NOT proof of the masked shape: `_trap_targets`' regex counts the testbench's function
PROTOTYPES as "calls", so a sample could prototype f1..fK, assert only fK, and still report K targets. This
audit PROVES the contract by parsing the actual assert expressions + code bodies. Shares the engine's
`CALLED_FN_RE` + `strip_comments_and_strings` (exposed @1d0fa85) so "called" means the same thing here and in
the gate. Pure parsing — no GCC.

Contract enforced (a sample is masked-composition iff ALL hold):
  1. code defines K >= 2 externally-visible `int f<...>(...)` functions.
  2. every assert's outermost LHS call is the SAME single function = the final wrapper fK.
  3. every OTHER defined function is CALLED (nested) in the testbench (so the trap can wrap a real cross-TU call).
  4. NO inter-function calls inside code bodies — the composition lives in the TESTBENCH, not a code-level chain
     (a code chain would make --wrap miss the intra-object call; codex HIGH 1).
  5. seed-bypass: every stage i>=2 takes 2 params (seed, prev), so trapping an inner stage leaves a seed path.
"""
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "strict_c_pipeline")))
from src.verification.engine import CALLED_FN_RE, strip_comments_and_strings  # noqa: E402

# Match any int-returning function definition, NOT just `f<...>` (sp MED-1: the audit must enforce the §9.3
# CONTRACT, not the current generator's naming convention -- a renamed stage must not silently escape the audit).
_FUNC_DEF_RE = re.compile(r"\bint\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{")


def _defined_funcs(code):
    """{name: param_count} for `int f<...>(...) {` definitions in code."""
    out = {}
    for m in _FUNC_DEF_RE.finditer(strip_comments_and_strings(code)):
        params = m.group(2).strip()
        nargs = 0 if params in ("", "void") else len([p for p in params.split(",") if p.strip()])
        out[m.group(1)] = nargs
    return out


def _func_bodies(code):
    """{name: body} with brace-matched bodies (excludes the def signature)."""
    stripped = strip_comments_and_strings(code)
    out = {}
    for m in _FUNC_DEF_RE.finditer(stripped):
        i = m.end() - 1                                  # at the opening '{'
        depth, start = 0, i
        while i < len(stripped):
            if stripped[i] == "{":
                depth += 1
            elif stripped[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out[m.group(1)] = stripped[start + 1:i]
    return out


def _assert_inner_exprs(testbench):
    """The inner expression of each `assert(...)` (balance-matched). Comments/strings stripped. These are the
    only places a real runtime CALL happens -- prototypes (`int f1(int);`) live OUTSIDE any assert, so deriving
    call evidence from these (not the whole testbench) excludes prototype-as-call inflation (codex HIGH 1)."""
    tb = strip_comments_and_strings(testbench)
    exprs = []
    for m in re.finditer(r"\bassert\s*\(", tb):
        i = m.end() - 1
        depth, start = 0, i
        while i < len(tb):                               # balance-match the assert parens
            if tb[i] == "(":
                depth += 1
            elif tb[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        exprs.append(tb[start + 1:i])
    return exprs


def _outermost_lhs_call(expr):
    """The OUTERMOST call name on the LHS of `==` in an assert inner expression (depth-0 leftmost call)."""
    d, eq = 0, -1
    for j in range(len(expr) - 1):
        if expr[j] == "(":
            d += 1
        elif expr[j] == ")":
            d -= 1
        elif d == 0 and expr[j:j + 2] == "==":
            eq = j
            break
    lhs = expr[:eq] if eq >= 0 else expr
    m = re.search(r"\b([A-Za-z_]\w*)\s*\(", lhs)
    return m.group(1) if m else None


def _calls_with_args(expr):
    """[(name, args_str)] for each `name(...)` call in expr, with the balance-matched argument string."""
    out = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", expr):
        i, depth, start = m.end() - 1, 0, m.end() - 1
        while i < len(expr):
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append((m.group(1), expr[start + 1:i]))
    return out


def _split_top_args(args_str):
    """Split a comma-separated argument list at top-level (paren-depth 0)."""
    parts, depth, cur = [], 0, []
    for ch in args_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur or parts:
        parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


_HAS_CALL_RE = re.compile(r"[A-Za-z_]\w*\s*\(")


def validate_masked_composition_sample(quad):
    """Return (ok: bool, reason: str). Enforces the §9.3 masked-intermediate structural contract."""
    code = quad.get("code", "") or ""
    testbench = quad.get("testbench", "") or ""
    defined = _defined_funcs(code)
    if len(defined) < 2:
        return False, "need K>=2 defined functions, got %d" % len(defined)

    exprs = _assert_inner_exprs(testbench)
    if not exprs:
        return False, "no assert(...) found in testbench"
    outer_set, assert_calls = set(), set()
    for e in exprs:
        o = _outermost_lhs_call(e)
        if o:
            outer_set.add(o)
        assert_calls |= set(CALLED_FN_RE.findall(e))      # calls WITHIN asserts only (NOT prototypes)
    if len(outer_set) != 1:
        return False, "outermost-asserted set must be exactly {fK}, got %s" % sorted(outer_set)
    final = next(iter(outer_set))
    if final not in defined:
        return False, "outermost-asserted %s is not defined in code" % final

    # intermediate-call evidence comes ONLY from inside asserts -> a prototype-only intermediate (declared but
    # never nested in a real assert call) is REJECTED (codex HIGH 1 -- the bug my first cut had).
    for name in defined:
        if name != final and name not in assert_calls:
            return False, "intermediate %s never called in an assert (prototype-only / masked shape broken)" % name

    for fname, body in _func_bodies(code).items():
        body_calls = set(CALLED_FN_RE.findall(body))
        inter = (body_calls & set(defined)) - {fname}
        if inter:
            return False, "%s calls %s in its body -> code-level chain, not testbench-composed" % (
                fname, sorted(inter))

    # seed-bypass arity (sp MED-1: identify the innermost by ARITY, not the name "f1"): exactly one stage takes
    # 1 param (the innermost, seed-only); every other stage takes 2 (seed + prev) so trapping it leaves a seed
    # path. (The innermost has no `prev`, so it can't be a trap-survivor anyway -- it's the seed source.)
    one_param = [n for n, a in defined.items() if a == 1]
    two_param = [n for n, a in defined.items() if a == 2]
    if len(one_param) != 1 or len(two_param) != len(defined) - 1:
        return False, ("expected exactly one 1-param innermost + all other stages 2-param (seed-bypass); "
                       "arities=%s" % dict(sorted(defined.items())))

    # direct-seed-path (codex HIGH 1): arity alone is not enough -- each multi-arg stage CALL must receive at
    # least one DIRECT (non-call) argument = the seed bypass. A call whose args ALL transit through a nested
    # call (e.g. f2(f1(x), f1(x))) is a pseudo-bypass: trapping the inner replaces EVERY input -> the final goes
    # constant -> saturates, with no seed path surviving.
    for e in exprs:
        for name, args_str in _calls_with_args(e):
            if name not in defined:
                continue
            args = _split_top_args(args_str)
            if len(args) >= 2 and all(_HAS_CALL_RE.search(a) for a in args):
                return False, ("%s call has no direct (non-call) argument -> pseudo-bypass, no surviving seed "
                               "path (every arg transits a nested call)" % name)

    return True, "ok: K=%d, outer=%s, masked + seed-bypass + independent" % (len(defined), final)
