"""Composable primitives for the high-diversity strict-C generator.

A Primitive is a small transform with a C emitter and an EXACTLY-mirroring Python
oracle. The inter-primitive wire is always a scalar ``int`` carry; richer structure
lives inside a primitive. The composition engine chains K primitives (depth = the
unbounded complexity knob) and composes their oracles to compute the expected output
by construction.

Safety contract (every primitive MUST obey):
  * reduce the incoming carry into a small range FIRST (``((v % MOD) + MOD) % MOD``,
    MOD < ~1000) before any arithmetic -- this also fixes C-truncation vs Python-floor
    ``%`` parity;
  * never multiply two unbounded values; keep products small (small*small);
  * output is in [0, out_bound] with out_bound a small compile-time constant.

``kind``: "capped" (a fixed transform) or "unbounded" (loops/recursion -- depth via
nesting/iteration, the real diversity engine).
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

ENTRY_BOUND = 100000  # the entry carry is reduced into [0, ENTRY_BOUND)


@dataclass(frozen=True)
class Primitive:
    name: str
    kind: str                                   # "capped" | "unbounded"
    max_complexity: int                         # the primitive's OWN natural cap
    emit_c: Callable[[int, str, str, Dict], Tuple[str, str]]  # (stage,in,out,params)->(helpers,body)
    oracle: Callable[[int, Dict], int]          # (value, params) -> int, mirrors emit_c
    out_bound: Callable[[int, Dict], int]       # (in_bound, params) -> int, provable
    params_for: Callable[[int, int], Dict]      # (idx, stage) -> params
    cites: Tuple[str, ...] = ()


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given."""
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# Capped scalar transforms                                                     #
# --------------------------------------------------------------------------- #
def _affine_emit(st, iv, ov, p):
    b = (f"    {{ int t_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      {ov} = (t_{st} * {p['mul']} + {p['add']}) %% {p['mod']}; }}\n") % ()
    return ("", b)


def _affine_oracle(v, p):
    t = ((v % p['mod']) + p['mod']) % p['mod']
    return (t * p['mul'] + p['add']) % p['mod']


affine = Primitive(
    name="affine", kind="capped", max_complexity=1,
    emit_c=_affine_emit, oracle=_affine_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda mul, add, m: {"mul": mul, "add": add, "mod": 41 + m})(
        *_ent(idx, st, 7, 11, 30)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


def _clamp_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      if (v_{st} < {p['lo']}) v_{st} = {p['lo']};\n"
         f"      if (v_{st} > {p['hi']}) v_{st} = {p['hi']};\n"
         f"      {ov} = v_{st}; }}\n") % ()
    return ("", b)


def _clamp_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    return min(max(x, p['lo']), p['hi'])


clamp = Primitive(
    name="clamp", kind="capped", max_complexity=1,
    emit_c=_clamp_emit, oracle=_clamp_oracle,
    out_bound=lambda b, p: p['hi'],
    params_for=lambda idx, st: (lambda lo, span, m: {"lo": lo, "hi": lo + span, "mod": 50 + m})(
        *_ent(idx, st, 20, 30, 50)),
    cites=("SEI CERT INT30-C",))


def _digit_fold_emit(st, iv, ov, p):
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      while (x_{st} > 0) {{ acc_{st} += x_{st} %% 10; x_{st} /= 10; }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _digit_fold_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    while x > 0:
        acc += x % 10
        x //= 10
    return acc


digit_fold = Primitive(
    name="digit_fold", kind="capped", max_complexity=1,
    emit_c=_digit_fold_emit, oracle=_digit_fold_oracle,
    out_bound=lambda b, p: 9 * len(str(p['mod'])),
    params_for=lambda idx, st: {"mod": 100 + _ent(idx, st, 900)[0]},
    cites=("ISO C11 6.5.5",))


# --------------------------------------------------------------------------- #
# Unbounded control-flow primitives (the diversity engine)                    #
# --------------------------------------------------------------------------- #
def _count_loop_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int v_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (v_{st} %% {p['k']} == 0) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _count_loop_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    return sum(1 for i in range(p['n'])
               if ((base + i * p['mul']) % p['mod']) % p['k'] == 0)


count_loop = Primitive(
    name="count_loop", kind="unbounded", max_complexity=9,
    emit_c=_count_loop_emit, oracle=_count_loop_oracle,
    out_bound=lambda b, p: p['n'],
    params_for=lambda idx, st: (lambda n, mul, k, m: {"n": 5 + n, "mul": mul, "k": 2 + k, "mod": 31 + m})(
        *_ent(idx, st, 10, 7, 3, 30)),
    cites=("ISO C11 6.8.5",))


def _accum_loop_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          acc_{st} = (acc_{st} + (base_{st} + i_{st}) %% {p['mod']}) %% {p['mod']};\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _accum_loop_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for i in range(p['n']):
        acc = (acc + (base + i) % p['mod']) % p['mod']
    return acc


accum_loop = Primitive(
    name="accum_loop", kind="unbounded", max_complexity=9,
    emit_c=_accum_loop_emit, oracle=_accum_loop_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, m: {"n": 4 + n, "mod": 37 + m})(*_ent(idx, st, 12, 40)),
    cites=("ISO C11 6.8.5",))


def _while_reduce_emit(st, iv, ov, p):
    # Strictly-decreasing reduction -> guaranteed termination, no overflow.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      if (x_{st} < 1) x_{st} = 1;\n"
         f"      int steps_{st} = 0;\n"
         f"      while (x_{st} > 1) {{\n"
         f"          if (x_{st} %% 2 == 0) x_{st} /= 2; else x_{st} -= 1;\n"
         f"          ++steps_{st};\n"
         f"      }}\n"
         f"      {ov} = steps_{st}; }}\n") % ()
    return ("", b)


def _while_reduce_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    if x < 1:
        x = 1
    steps = 0
    while x > 1:
        x = x // 2 if x % 2 == 0 else x - 1
        steps += 1
    return steps


while_reduce = Primitive(
    name="while_reduce", kind="unbounded", max_complexity=9,
    emit_c=_while_reduce_emit, oracle=_while_reduce_oracle,
    out_bound=lambda b, p: 2 * p['mod'],  # steps <= ~2*log2 but bound generously
    params_for=lambda idx, st: {"mod": 64 + _ent(idx, st, 400)[0]},
    cites=("ISO C11 6.8.5",))


DEFAULT_POOL = (affine, clamp, digit_fold, count_loop, accum_loop, while_reduce)


def load_full_pool():
    """Base primitives + every parity-verified primitive contributed under pool/*.py.

    Each pool module defines ``PRIMS = [Primitive(...), ...]``. A broken module is skipped
    (warned), never fatal -- the pool keeps growing as new domains are added.

    Per sp T02:09Z 12th 10-pass LOW-MED finding: enforces unique primitive names across
    the assembled pool. Duplicate names (same-name different-semantics) create audit-trail
    confusion + skew the `random.choice(list(pool))` selection probability (duplicates get
    2x weight) + are a code-clarity smell. FAIL-LOUD on duplicate-name so future additions
    can't reintroduce the class silently."""
    import glob as _g
    import importlib as _il
    import os as _o
    import sys as _s
    prims = list(DEFAULT_POOL)
    pdir = _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "pool")
    for p in sorted(_g.glob(_o.path.join(pdir, "*.py"))):
        name = _o.path.basename(p)[:-3]
        if name == "__init__":
            continue
        try:
            mod = _il.import_module("composition.pool." + name)
            prims.extend(getattr(mod, "PRIMS", []))
        except Exception as exc:  # noqa: BLE001 -- pool must survive a bad module
            print("WARNING: pool module %r skipped: %s" % (name, exc), file=_s.stderr)
    # Dedup guard (sp T02:09Z): same-name primitives shadow each other in audit logs +
    # skew random.choice weight + widen determinism-fragility surface. Fail-loud.
    _seen_names = set()
    for _p in prims:
        if _p.name in _seen_names:
            raise ValueError(
                f"composition pool: duplicate primitive name {_p.name!r} — rename one "
                f"of the pool/*.py definitions to disambiguate (audit-trail clarity + "
                f"random.choice weight + determinism-fragility surface)."
            )
        _seen_names.add(_p.name)
    return tuple(prims)
