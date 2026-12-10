"""Prefix-scan primitives for the high-diversity strict-C generator.

Each primitive deterministically builds a small int array from the (reduced)
incoming carry, runs a left-to-right scan over it, and returns the scan's final
accumulator as the scalar wire-out. The arrays are tiny (n < ~32) and every
element is reduced into a small range first, so no product/sum can overflow and
the whole input domain is exhaustively parity-checkable.

Safety contract (mirrors composition/primitives.py):
  * reduce the incoming carry FIRST: ``v = ((v % MOD) + MOD) % MOD`` with MOD < ~1000;
  * each built element is itself ``% ELT`` with ELT small, so every accumulate is
    small*small / small+small -- never two unbounded values multiplied;
  * output is in [0, out_bound] with out_bound a small compile-time constant.

Every local/helper name is suffixed with ``stage`` so two composed instances of
the same primitive never collide. Literal C ``%`` is written ``%%`` to survive the
single %-format pass the engine/harness applies.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Replicated from composition.primitives so this module is self-contained."""
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# prefix-max final: max over a built array                                     #
# --------------------------------------------------------------------------- #
def _prefix_max_emit(st, iv, ov, p):
    # Build elt_j = (base + j*mul) % elt; running max; return final (== overall max).
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int best_{st} = 0;\n"
         f"      for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"          int e_{st} = (base_{st} + j_{st} * {p['mul']}) %% {p['elt']};\n"
         f"          if (j_{st} == 0 || e_{st} > best_{st}) best_{st} = e_{st};\n"
         f"      }}\n"
         f"      {ov} = best_{st}; }}\n") % ()
    return ("", b)


def _prefix_max_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    best = 0
    for j in range(p['n']):
        e = (base + j * p['mul']) % p['elt']
        if j == 0 or e > best:
            best = e
    return best


prefix_max = Primitive(
    name="prefix_max", kind="unbounded", max_complexity=9,
    emit_c=_prefix_max_emit, oracle=_prefix_max_oracle,
    out_bound=lambda b, p: p['elt'] - 1,
    params_for=lambda idx, st: (lambda n, mul, elt, m: {"n": 4 + n, "mul": mul, "elt": 7 + elt, "mod": 31 + m})(
        *_ent(idx, st, 12, 9, 40, 30)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# prefix-gcd final: gcd over a built array (== gcd of all elements)            #
# --------------------------------------------------------------------------- #
def _prefix_gcd_emit(st, iv, ov, p):
    # Running gcd via Euclid; seed +1 so the first element is >=1 (gcd well-defined).
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int g_{st} = 0;\n"
         f"      for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"          int e_{st} = 1 + (base_{st} + j_{st} * {p['mul']}) %% {p['elt']};\n"
         f"          int a_{st} = g_{st}, b_{st} = e_{st};\n"
         f"          while (b_{st} != 0) {{ int r_{st} = a_{st} %% b_{st}; a_{st} = b_{st}; b_{st} = r_{st}; }}\n"
         f"          g_{st} = a_{st};\n"
         f"      }}\n"
         f"      {ov} = g_{st}; }}\n") % ()
    return ("", b)


def _prefix_gcd_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    g = 0
    for j in range(p['n']):
        e = 1 + (base + j * p['mul']) % p['elt']
        a, b = g, e
        while b != 0:
            a, b = b, a % b
        g = a
    return g


prefix_gcd = Primitive(
    name="prefix_gcd", kind="unbounded", max_complexity=9,
    emit_c=_prefix_gcd_emit, oracle=_prefix_gcd_oracle,
    out_bound=lambda b, p: p['elt'],  # gcd <= max element value (1 + elt-1)
    params_for=lambda idx, st: (lambda n, mul, elt, m: {"n": 3 + n, "mul": mul, "elt": 6 + elt, "mod": 41 + m})(
        *_ent(idx, st, 10, 9, 50, 40)),
    cites=("ISO C11 6.8.5", "ISO C11 6.5.5"))


# --------------------------------------------------------------------------- #
# running-min final: min over a built array (== overall min)                   #
# --------------------------------------------------------------------------- #
def _running_min_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int lo_{st} = 0;\n"
         f"      for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"          int e_{st} = (base_{st} + j_{st} * {p['mul']}) %% {p['elt']};\n"
         f"          if (j_{st} == 0 || e_{st} < lo_{st}) lo_{st} = e_{st};\n"
         f"      }}\n"
         f"      {ov} = lo_{st}; }}\n") % ()
    return ("", b)


def _running_min_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    lo = 0
    for j in range(p['n']):
        e = (base + j * p['mul']) % p['elt']
        if j == 0 or e < lo:
            lo = e
    return lo


running_min = Primitive(
    name="running_min", kind="unbounded", max_complexity=9,
    emit_c=_running_min_emit, oracle=_running_min_oracle,
    out_bound=lambda b, p: p['elt'] - 1,
    params_for=lambda idx, st: (lambda n, mul, elt, m: {"n": 4 + n, "mul": mul, "elt": 9 + elt, "mod": 37 + m})(
        *_ent(idx, st, 12, 11, 40, 30)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# prefix-sum-mod final: running sum under a modulus (== total sum mod K)        #
# --------------------------------------------------------------------------- #
def _prefix_summod_emit(st, iv, ov, p):
    # acc stays in [0, k) every step -> no growth, no overflow.
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"          int e_{st} = (base_{st} + j_{st} * {p['mul']}) %% {p['elt']};\n"
         f"          acc_{st} = (acc_{st} + e_{st}) %% {p['k']};\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _prefix_summod_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for j in range(p['n']):
        e = (base + j * p['mul']) % p['elt']
        acc = (acc + e) % p['k']
    return acc


prefix_summod = Primitive(
    name="prefix_summod", kind="unbounded", max_complexity=9,
    emit_c=_prefix_summod_emit, oracle=_prefix_summod_oracle,
    out_bound=lambda b, p: p['k'] - 1,
    params_for=lambda idx, st: (lambda n, mul, elt, k, m: {"n": 5 + n, "mul": mul, "elt": 8 + elt, "k": 13 + k, "mod": 41 + m})(
        *_ent(idx, st, 12, 9, 40, 50, 40)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


PRIMS = [prefix_max, prefix_gcd, running_min, prefix_summod]
