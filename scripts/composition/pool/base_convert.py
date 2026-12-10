"""base_convert primitives: the reduced carry viewed in an arbitrary base b.

Every primitive reduces the incoming carry into a small range FIRST
(``v = ((v % MOD) + MOD) % MOD`` with MOD < ~1000) and then inspects the base-b
digits of that reduced value: their sum, their count, the maximum/minimum digit,
or an alternating sum. The base b is itself a small compile-time constant in
[2, ~16], so every loop strictly decreases x via ``x /= b`` and terminates; no
two unbounded values are ever multiplied. Outputs are tightly bounded compile-time
constants (a digit count <= number of base-b digits of MOD-1; a digit sum <=
(b-1)*that count; a single digit <= b-1).

Mirrors ``composition.primitives`` emit_c/oracle style exactly.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Replicated from composition.primitives so the pool module is self-contained.
    """
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


def _digits_count(mod, base):
    """Number of base-`base` digits of the largest reducible value (mod-1).

    For x in [0, mod-1] the digit-extracting loop ``while (x > 0) x /= base``
    runs at most this many times (0 contributes zero digits -> bounded by this).
    """
    x = mod - 1
    n = 0
    while x > 0:
        n += 1
        x //= base
    return max(n, 1)


# --------------------------------------------------------------------------- #
# Sum of base-b digits (the "reduced digit carry" in base b)                   #
# --------------------------------------------------------------------------- #
def _base_digit_sum_emit(st, iv, ov, p):
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      while (x_{st} > 0) {{ acc_{st} += x_{st} %% {p['base']}; x_{st} /= {p['base']}; }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _base_digit_sum_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    while x > 0:
        acc += x % p['base']
        x //= p['base']
    return acc


base_digit_sum = Primitive(
    name="base_digit_sum", kind="capped", max_complexity=1,
    emit_c=_base_digit_sum_emit, oracle=_base_digit_sum_oracle,
    out_bound=lambda b, p: (p['base'] - 1) * _digits_count(p['mod'], p['base']),
    params_for=lambda idx, st: (lambda m, bs: {"mod": 100 + m, "base": 2 + bs})(
        *_ent(idx, st, 800, 14)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Count of base-b digits                                                       #
# --------------------------------------------------------------------------- #
def _base_digit_count_emit(st, iv, ov, p):
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      if (x_{st} == 0) cnt_{st} = 1;\n"
         f"      while (x_{st} > 0) {{ ++cnt_{st}; x_{st} /= {p['base']}; }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _base_digit_count_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 0
    if x == 0:
        cnt = 1
    while x > 0:
        cnt += 1
        x //= p['base']
    return cnt


base_digit_count = Primitive(
    name="base_digit_count", kind="capped", max_complexity=1,
    emit_c=_base_digit_count_emit, oracle=_base_digit_count_oracle,
    out_bound=lambda b, p: _digits_count(p['mod'], p['base']),
    params_for=lambda idx, st: (lambda m, bs: {"mod": 100 + m, "base": 2 + bs})(
        *_ent(idx, st, 800, 14)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Max base-b digit                                                             #
# --------------------------------------------------------------------------- #
def _base_max_digit_emit(st, iv, ov, p):
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int mx_{st} = 0;\n"
         f"      while (x_{st} > 0) {{\n"
         f"          int d_{st} = x_{st} %% {p['base']};\n"
         f"          if (d_{st} > mx_{st}) mx_{st} = d_{st};\n"
         f"          x_{st} /= {p['base']};\n"
         f"      }}\n"
         f"      {ov} = mx_{st}; }}\n") % ()
    return ("", b)


def _base_max_digit_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    mx = 0
    while x > 0:
        d = x % p['base']
        if d > mx:
            mx = d
        x //= p['base']
    return mx


base_max_digit = Primitive(
    name="base_max_digit", kind="capped", max_complexity=1,
    emit_c=_base_max_digit_emit, oracle=_base_max_digit_oracle,
    out_bound=lambda b, p: p['base'] - 1,
    params_for=lambda idx, st: (lambda m, bs: {"mod": 100 + m, "base": 2 + bs})(
        *_ent(idx, st, 800, 14)),
    cites=("ISO C11 6.5.5", "ISO C11 6.8.5"))


# --------------------------------------------------------------------------- #
# Min base-b digit (over the digits actually present; 0 for value 0)           #
# --------------------------------------------------------------------------- #
def _base_min_digit_emit(st, iv, ov, p):
    # base-1 is an impossible digit (digits are in [0, base-1]) so it is a safe
    # "no digit seen yet" sentinel; if x==0 no digit is seen and result stays 0.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int mn_{st} = {p['base']};\n"
         f"      while (x_{st} > 0) {{\n"
         f"          int d_{st} = x_{st} %% {p['base']};\n"
         f"          if (d_{st} < mn_{st}) mn_{st} = d_{st};\n"
         f"          x_{st} /= {p['base']};\n"
         f"      }}\n"
         f"      if (mn_{st} == {p['base']}) mn_{st} = 0;\n"
         f"      {ov} = mn_{st}; }}\n") % ()
    return ("", b)


def _base_min_digit_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    mn = p['base']
    while x > 0:
        d = x % p['base']
        if d < mn:
            mn = d
        x //= p['base']
    if mn == p['base']:
        mn = 0
    return mn


base_min_digit = Primitive(
    name="base_min_digit", kind="capped", max_complexity=1,
    emit_c=_base_min_digit_emit, oracle=_base_min_digit_oracle,
    out_bound=lambda b, p: p['base'] - 1,
    params_for=lambda idx, st: (lambda m, bs: {"mod": 100 + m, "base": 2 + bs})(
        *_ent(idx, st, 800, 14)),
    cites=("ISO C11 6.5.5", "ISO C11 6.8.5"))


# --------------------------------------------------------------------------- #
# Alternating base-b digit sum, reduced into [0, base-1]                       #
# --------------------------------------------------------------------------- #
def _base_alt_digit_sum_emit(st, iv, ov, p):
    # Alternating sum from the least-significant digit: d0 - d1 + d2 - ...
    # Reduce into [0, base-1] (the base-b "casting out" residue) so the output
    # is a small compile-time-bounded constant and signed-% parity is fixed.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      int sign_{st} = 1;\n"
         f"      while (x_{st} > 0) {{\n"
         f"          acc_{st} += sign_{st} * (x_{st} %% {p['base']});\n"
         f"          sign_{st} = -sign_{st};\n"
         f"          x_{st} /= {p['base']};\n"
         f"      }}\n"
         f"      {ov} = ((acc_{st} %% {p['base']}) + {p['base']}) %% {p['base']}; }}\n") % ()
    return ("", b)


def _base_alt_digit_sum_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    sign = 1
    while x > 0:
        acc += sign * (x % p['base'])
        sign = -sign
        x //= p['base']
    return ((acc % p['base']) + p['base']) % p['base']


base_alt_digit_sum = Primitive(
    name="base_alt_digit_sum", kind="capped", max_complexity=1,
    emit_c=_base_alt_digit_sum_emit, oracle=_base_alt_digit_sum_oracle,
    out_bound=lambda b, p: p['base'] - 1,
    params_for=lambda idx, st: (lambda m, bs: {"mod": 100 + m, "base": 2 + bs})(
        *_ent(idx, st, 800, 14)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


PRIMS = [
    base_digit_sum,
    base_digit_count,
    base_max_digit,
    base_min_digit,
    base_alt_digit_sum,
]
