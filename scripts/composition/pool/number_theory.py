"""Number-theory primitives for the high-diversity strict-C generator.

Each primitive is a scalar int -> int transform whose emitted C and Python oracle
agree BIT-FOR-BIT over the primitive's bounded input domain (proven exhaustively by
``scripts/verify_composition.py``). Every primitive obeys the shared safety contract
from ``composition.primitives``:

  * reduce the incoming carry into a small range FIRST
    (``v = ((v % MOD) + MOD) % MOD``, MOD < ~1000) before any arithmetic -- this also
    fixes C-truncation vs Python-floor ``%`` parity;
  * never multiply two unbounded values; products stay small*small (single digits, or
    a small count against a small loop bound);
  * output is in [0, out_bound] with out_bound a small compile-time constant.

All locals/helpers are suffixed with ``stage`` so chaining two instances never collides.
The literal C ``%`` is written ``%%`` to survive %-formatting (mirrors primitives.py).
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# Capped digit transforms                                                     #
# --------------------------------------------------------------------------- #
def _digit_reverse_emit(st, iv, ov, p):
    # mod is a power of ten so reversing a value < mod yields a value < mod.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int rev_{st} = 0;\n"
         f"      while (x_{st} > 0) {{ rev_{st} = rev_{st} * 10 + x_{st} %% 10; x_{st} /= 10; }}\n"
         f"      {ov} = rev_{st}; }}\n") % ()
    return ("", b)


def _digit_reverse_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    rev = 0
    while x > 0:
        rev = rev * 10 + x % 10
        x //= 10
    return rev


digit_reverse = Primitive(
    name="digit_reverse", kind="capped", max_complexity=1,
    emit_c=_digit_reverse_emit, oracle=_digit_reverse_oracle,
    # value < mod (a power of ten) has d digits; its reverse has <= d digits -> < mod.
    out_bound=lambda b, p: p['mod'] - 1,
    # mod in {100, 1000} -> reverse stays < mod, products are single-digit * 10.
    params_for=lambda idx, st: {"mod": 10 ** (2 + (_ent(idx, st, 2)[0] - 1))},
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


def _digit_product_emit(st, iv, ov, p):
    # Bounded: <= 4 digits, each 0..9 -> product <= 9^4 = 6561, fits int with margin.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int prod_{st} = 1;\n"
         f"      if (x_{st} == 0) prod_{st} = 0;\n"
         f"      while (x_{st} > 0) {{ prod_{st} = prod_{st} * (x_{st} %% 10); x_{st} /= 10; }}\n"
         f"      {ov} = prod_{st}; }}\n") % ()
    return ("", b)


def _digit_product_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    prod = 1
    if x == 0:
        prod = 0
    while x > 0:
        prod = prod * (x % 10)
        x //= 10
    return prod


digit_product = Primitive(
    name="digit_product", kind="capped", max_complexity=1,
    emit_c=_digit_product_emit, oracle=_digit_product_oracle,
    # mod has d = len(str(mod-1)) digits; max product is 9**d (well under INT_MAX).
    out_bound=lambda b, p: 9 ** len(str(p['mod'] - 1)),
    # mod kept <= 10000 so at most 4 digits -> product <= 6561.
    params_for=lambda idx, st: {"mod": 1000 + _ent(idx, st, 9000)[0]},
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


def _digit_count_emit(st, iv, ov, p):
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 1;\n"
         f"      while (x_{st} >= 10) {{ ++cnt_{st}; x_{st} /= 10; }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _digit_count_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 1
    while x >= 10:
        cnt += 1
        x //= 10
    return cnt


digit_count = Primitive(
    name="digit_count", kind="capped", max_complexity=1,
    emit_c=_digit_count_emit, oracle=_digit_count_oracle,
    # value < mod has at most len(str(mod-1)) digits (and at least 1 for value 0).
    out_bound=lambda b, p: len(str(p['mod'] - 1)),
    params_for=lambda idx, st: {"mod": 100 + _ent(idx, st, 9900)[0]},
    cites=("ISO C11 6.5.5",))


# --------------------------------------------------------------------------- #
# Unbounded loop primitives (the diversity engine)                            #
# --------------------------------------------------------------------------- #
def _divisor_count_emit(st, iv, ov, p):
    # Trial division up to n: each candidate divisor d divides the reduced value n?
    # n < mod (small), so n %% d is a small*small-free pure mod -> no overflow.
    b = (f"    {{ int n_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      if (n_{st} < 1) n_{st} = 1;\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int d_{st} = 1; d_{st} <= n_{st}; ++d_{st}) {{\n"
         f"          if (n_{st} %% d_{st} == 0) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _divisor_count_oracle(v, p):
    n = ((v % p['mod']) + p['mod']) % p['mod']
    if n < 1:
        n = 1
    cnt = 0
    for d in range(1, n + 1):
        if n % d == 0:
            cnt += 1
    return cnt


divisor_count = Primitive(
    name="divisor_count", kind="unbounded", max_complexity=9,
    emit_c=_divisor_count_emit, oracle=_divisor_count_oracle,
    # divisor count of any value < mod cannot exceed mod (loose but provable bound).
    out_bound=lambda b, p: p['mod'],
    # mod <= ~520 keeps the worst-case trial-division loop cheap.
    params_for=lambda idx, st: {"mod": 120 + _ent(idx, st, 400)[0]},
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


def _prime_indicator_emit(st, iv, ov, p):
    # 1 if the reduced value is prime, else 0. Trial division to n-1; values are small.
    b = (f"    {{ int n_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int is_{st} = (n_{st} >= 2) ? 1 : 0;\n"
         f"      for (int d_{st} = 2; d_{st} < n_{st}; ++d_{st}) {{\n"
         f"          if (n_{st} %% d_{st} == 0) {{ is_{st} = 0; break; }}\n"
         f"      }}\n"
         f"      {ov} = is_{st}; }}\n") % ()
    return ("", b)


def _prime_indicator_oracle(v, p):
    n = ((v % p['mod']) + p['mod']) % p['mod']
    is_p = 1 if n >= 2 else 0
    d = 2
    while d < n:
        if n % d == 0:
            is_p = 0
            break
        d += 1
    return is_p


prime_indicator = Primitive(
    name="prime_indicator", kind="unbounded", max_complexity=9,
    emit_c=_prime_indicator_emit, oracle=_prime_indicator_oracle,
    out_bound=lambda b, p: 1,
    # mod <= ~620 keeps the worst-case trial loop cheap; output is strictly 0/1.
    params_for=lambda idx, st: {"mod": 220 + _ent(idx, st, 400)[0]},
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


PRIMS = [digit_reverse, digit_product, digit_count, divisor_count, prime_indicator]
