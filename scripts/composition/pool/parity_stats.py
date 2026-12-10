"""parity_stats pool: parity statistics over a built scalar-seeded array.

Each primitive synthesizes a small bounded array ``a[i] = (base + i*mul) %% mod``
purely from the incoming scalar carry (no real allocation needed -- the array is a
loop), then reduces it to a parity statistic. Every value is reduced into a small
range BEFORE arithmetic so C-truncation vs Python-floor ``%%`` parity holds and no
product of two unbounded values can overflow (base < mod, i < n, mul small).

Wire type is scalar int (the composition carry); the array structure lives inside
each primitive. All locals/helpers are ``stage``-suffixed so two instances of the
same primitive composed back-to-back never collide.

Statistics provided:
  * even_count       -- how many array elements are even           (out <= n)
  * odd_count        -- how many array elements are odd            (out <= n)
  * alt_sum_mod      -- alternating sum +a0-a1+a2... reduced mod M  (out <= M-1)
  * parity_fold_xor  -- XOR of every element's parity (LSB)         (out in {0,1})
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# even_count: count even elements of a[i] = (base + i*mul) %% mod             #
# --------------------------------------------------------------------------- #
def _even_count_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (a_{st} %% 2 == 0) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _even_count_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 0
    for i in range(p['n']):
        a = (base + i * p['mul']) % p['mod']
        if a % 2 == 0:
            cnt += 1
    return cnt


even_count = Primitive(
    name="even_count", kind="unbounded", max_complexity=9,
    emit_c=_even_count_emit, oracle=_even_count_oracle,
    out_bound=lambda b, p: p['n'],
    params_for=lambda idx, st: (lambda n, mul, m: {"n": 6 + n, "mul": mul, "mod": 33 + m})(
        *_ent(idx, st, 12, 7, 30)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# odd_count: count odd elements of a[i] = (base + i*mul) %% mod               #
# --------------------------------------------------------------------------- #
def _odd_count_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (a_{st} %% 2 != 0) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _odd_count_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 0
    for i in range(p['n']):
        a = (base + i * p['mul']) % p['mod']
        if a % 2 != 0:
            cnt += 1
    return cnt


odd_count = Primitive(
    name="odd_count", kind="unbounded", max_complexity=9,
    emit_c=_odd_count_emit, oracle=_odd_count_oracle,
    out_bound=lambda b, p: p['n'],
    params_for=lambda idx, st: (lambda n, mul, m: {"n": 6 + n, "mul": mul, "mod": 33 + m})(
        *_ent(idx, st, 12, 7, 30)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# alt_sum_mod: alternating sum +a0 -a1 +a2 ... of a[i], reduced mod M         #
# --------------------------------------------------------------------------- #
def _alt_sum_mod_emit(st, iv, ov, p):
    # Keep acc in [0, redm) at every step via floored modulo, so a C %% of a
    # possibly-negative running sum still matches Python's floored %%.
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (i_{st} %% 2 == 0) acc_{st} += a_{st}; else acc_{st} -= a_{st};\n"
         f"          acc_{st} = ((acc_{st} %% {p['redm']}) + {p['redm']}) %% {p['redm']};\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _alt_sum_mod_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for i in range(p['n']):
        a = (base + i * p['mul']) % p['mod']
        if i % 2 == 0:
            acc += a
        else:
            acc -= a
        acc = ((acc % p['redm']) + p['redm']) % p['redm']
    return acc


alt_sum_mod = Primitive(
    name="alt_sum_mod", kind="unbounded", max_complexity=9,
    emit_c=_alt_sum_mod_emit, oracle=_alt_sum_mod_oracle,
    out_bound=lambda b, p: p['redm'] - 1,
    params_for=lambda idx, st: (lambda n, mul, m, r: {"n": 5 + n, "mul": mul, "mod": 33 + m,
                                                      "redm": 17 + r})(
        *_ent(idx, st, 12, 7, 30, 40)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# parity_fold_xor: XOR of every element's parity bit (LSB) -> 0 or 1          #
# --------------------------------------------------------------------------- #
def _parity_fold_xor_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          acc_{st} ^= (a_{st} %% 2);\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _parity_fold_xor_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for i in range(p['n']):
        a = (base + i * p['mul']) % p['mod']
        acc ^= (a % 2)
    return acc


parity_fold_xor = Primitive(
    name="parity_fold_xor", kind="unbounded", max_complexity=9,
    emit_c=_parity_fold_xor_emit, oracle=_parity_fold_xor_oracle,
    out_bound=lambda b, p: 1,
    params_for=lambda idx, st: (lambda n, mul, m: {"n": 6 + n, "mul": mul, "mod": 33 + m})(
        *_ent(idx, st, 12, 7, 30)),
    cites=("ISO C11 6.5.10", "SEI CERT INT30-C"))


PRIMS = [even_count, odd_count, alt_sum_mod, parity_fold_xor]
