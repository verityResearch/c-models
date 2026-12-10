"""Extra arithmetic primitives for the high-diversity strict-C generator.

Each primitive obeys the SAFETY CONTRACT from ``composition.primitives``:
  * the incoming carry is reduced into a small range FIRST
    (``((v %% MOD) + MOD) %% MOD``, MOD < ~1000) before any arithmetic;
  * never multiply two unbounded values -- products stay small*small;
  * output is in ``[0, out_bound]`` with ``out_bound`` a small compile-time
    constant.

Every local/helper C name is suffixed with ``stage`` so two composed instances
never collide. The literal C ``%`` is written ``%%`` because emitters build
their bodies with %-formatting.

Domain: arith_extra -- modular exponentiation, bounded gcd, abs/sign-classify,
min-of-built-array, max-of-built-array.
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# Modular exponentiation: (base ^ exp) mod m, all reduced into small ranges.   #
# --------------------------------------------------------------------------- #
def _mod_pow_emit(st, iv, ov, p):
    # base reduced into [0, mod); exp is a small fixed count; result reduced each
    # step so every product is small*small (< mod*mod < ~1e6, well within int).
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int res_{st} = 1 %% {p['mod']};\n"
         f"      for (int i_{st} = 0; i_{st} < {p['exp']}; ++i_{st}) {{\n"
         f"          res_{st} = (res_{st} * base_{st}) %% {p['mod']};\n"
         f"      }}\n"
         f"      {ov} = res_{st}; }}\n") % ()
    return ("", b)


def _mod_pow_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    res = 1 % p['mod']
    for _ in range(p['exp']):
        res = (res * base) % p['mod']
    return res


mod_pow = Primitive(
    name="mod_pow", kind="unbounded", max_complexity=7,
    emit_c=_mod_pow_emit, oracle=_mod_pow_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda exp, m: {"exp": 2 + exp, "mod": 17 + m})(
        *_ent(idx, st, 9, 60)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Bounded gcd via Euclid -- strictly-decreasing remainder => termination.      #
# --------------------------------------------------------------------------- #
def _gcd_emit(st, iv, ov, p):
    # a reduced into [0, mod); b a fixed small positive constant. Euclid on
    # non-negative operands only (so C trunc-% == Python floor-%).
    b = (f"    {{ int a_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int b_{st} = {p['b']};\n"
         f"      while (b_{st} != 0) {{\n"
         f"          int r_{st} = a_{st} %% b_{st};\n"
         f"          a_{st} = b_{st};\n"
         f"          b_{st} = r_{st};\n"
         f"      }}\n"
         f"      {ov} = a_{st}; }}\n") % ()
    return ("", b)


def _gcd_oracle(v, p):
    a = ((v % p['mod']) + p['mod']) % p['mod']
    b = p['b']
    while b != 0:
        r = a % b
        a = b
        b = r
    return a


bounded_gcd = Primitive(
    name="bounded_gcd", kind="unbounded", max_complexity=6,
    emit_c=_gcd_emit, oracle=_gcd_oracle,
    # gcd(a, b) <= b for b > 0; when a == 0 result is b. So result <= b == out_bound.
    out_bound=lambda b, p: p['b'],
    params_for=lambda idx, st: (lambda bb, m: {"b": 2 + bb, "mod": 50 + m})(
        *_ent(idx, st, 200, 700)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# abs / sign classify: map a centered value to {0,1,2} by sign of (v - pivot). #
# --------------------------------------------------------------------------- #
def _sign_classify_emit(st, iv, ov, p):
    # Center the reduced value around a pivot, then emit 0 (neg), 1 (zero),
    # 2 (pos). d_st stays small (in (-mod, mod)) so its abs never overflows.
    b = (f"    {{ int r_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int d_{st} = r_{st} - {p['pivot']};\n"
         f"      int a_{st} = d_{st} < 0 ? -d_{st} : d_{st};\n"
         f"      int cls_{st};\n"
         f"      if (a_{st} == 0) cls_{st} = 1;\n"
         f"      else if (d_{st} < 0) cls_{st} = 0;\n"
         f"      else cls_{st} = 2;\n"
         f"      {ov} = cls_{st}; }}\n") % ()
    return ("", b)


def _sign_classify_oracle(v, p):
    r = ((v % p['mod']) + p['mod']) % p['mod']
    d = r - p['pivot']
    a = -d if d < 0 else d
    if a == 0:
        cls = 1
    elif d < 0:
        cls = 0
    else:
        cls = 2
    return cls


# Per sp T02:09Z 12th-pass dedup: this sign_classify uses a `pivot` parameter; the
# compare_logic.py sibling uses `mid`. Different parameter contracts; renamed both
# to disambiguate audit-trail + random.choice weight + downstream chain analysis.
sign_classify_pivot = Primitive(
    name="sign_classify_pivot", kind="capped", max_complexity=1,
    emit_c=_sign_classify_emit, oracle=_sign_classify_oracle,
    out_bound=lambda b, p: 2,
    params_for=lambda idx, st: (lambda piv, m: {"pivot": piv, "mod": 40 + m})(
        *_ent(idx, st, 80, 120)),
    cites=("ISO C11 6.5.3.3", "SEI CERT INT32-C"))


# --------------------------------------------------------------------------- #
# min-of-built-array: build n small values from the carry, return their min.   #
# --------------------------------------------------------------------------- #
def _min_array_emit(st, iv, ov, p):
    # Build n entries each in [0, mod) deterministically from base, take the min.
    # Seeded so all entries are < mod => result in [0, mod).
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int best_{st} = {p['mod']};\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int e_{st} = (base_{st} + i_{st} * {p['mul']} + {p['add']}) %% {p['mod']};\n"
         f"          if (e_{st} < best_{st}) best_{st} = e_{st};\n"
         f"      }}\n"
         f"      {ov} = best_{st}; }}\n") % ()
    return ("", b)


def _min_array_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    best = p['mod']
    for i in range(p['n']):
        e = (base + i * p['mul'] + p['add']) % p['mod']
        if e < best:
            best = e
    return best


min_array = Primitive(
    name="min_array", kind="unbounded", max_complexity=8,
    emit_c=_min_array_emit, oracle=_min_array_oracle,
    # n >= 1 so at least one entry (< mod) replaces the sentinel => result < mod.
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, mul, add, m: {"n": 3 + n, "mul": mul, "add": add, "mod": 37 + m})(
        *_ent(idx, st, 10, 13, 17, 60)),
    cites=("ISO C11 6.8.5",))


# --------------------------------------------------------------------------- #
# max-of-built-array: build n small values from the carry, return their max.   #
# --------------------------------------------------------------------------- #
def _max_array_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int best_{st} = -1;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int e_{st} = (base_{st} + i_{st} * {p['mul']} + {p['add']}) %% {p['mod']};\n"
         f"          if (e_{st} > best_{st}) best_{st} = e_{st};\n"
         f"      }}\n"
         f"      {ov} = best_{st}; }}\n") % ()
    return ("", b)


def _max_array_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    best = -1
    for i in range(p['n']):
        e = (base + i * p['mul'] + p['add']) % p['mod']
        if e > best:
            best = e
    return best


max_array = Primitive(
    name="max_array", kind="unbounded", max_complexity=8,
    emit_c=_max_array_emit, oracle=_max_array_oracle,
    # entries are in [0, mod) so the max is <= mod-1.
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, mul, add, m: {"n": 3 + n, "mul": mul, "add": add, "mod": 37 + m})(
        *_ent(idx, st, 10, 13, 17, 60)),
    cites=("ISO C11 6.8.5",))


PRIMS = [mod_pow, bounded_gcd, sign_classify_pivot, min_array, max_array]
