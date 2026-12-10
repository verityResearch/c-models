"""Recursion primitives for the high-diversity strict-C generator (pool/recursion.py).

Every primitive is depth-bounded BY CONSTRUCTION: the incoming carry is first reduced
into a small range (``((v %% MOD) + MOD) %% MOD``, MOD < ~1000), and the recursion's
argument strictly decreases toward a base case, so termination and a small output bound
are both provable at compile time. No two unbounded values are ever multiplied; the only
products are small*small (each operand already < ~1000), so no signed-int overflow is
possible (SEI CERT INT30-C).

Each helper/local is suffixed with ``stage`` (``rsum_%(s)d``, ``t_%(s)d``, ...) so that
composing two instances of the same primitive never collides at file scope.

The oracles mirror the emitted C BIT-FOR-BIT using floored ``%`` and integer ``//``;
because the value is reduced into a non-negative small range first, Python's floored
modulo and C's truncating modulo agree.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Mirrors the helper of the same name in composition/primitives.py so the pool
    module is self-contained even if that private helper is renamed."""
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# Recursive sum 0..n  (triangular number of a bounded n)                       #
# --------------------------------------------------------------------------- #
def _rec_sum_emit(st, iv, ov, p):
    # n is reduced into [0, cap]; rsum(n) = n + rsum(n-1), rsum(0) = 0.
    # All terms <= cap so the running total <= cap*(cap+1)/2 -- a small constant.
    h = (f"static int rsum_{st}(int n_{st}) {{\n"
         f"    if (n_{st} <= 0) return 0;\n"
         f"    return n_{st} + rsum_{st}(n_{st} - 1);\n"
         f"}}\n") % ()
    b = (f"    {{ int t_{st} = (({iv} %% {p['cap'] + 1}) + {p['cap'] + 1}) %% {p['cap'] + 1};\n"
         f"      {ov} = rsum_{st}(t_{st}); }}\n") % ()
    return (h, b)


def _rec_sum_oracle(v, p):
    n = ((v % (p['cap'] + 1)) + (p['cap'] + 1)) % (p['cap'] + 1)
    total = 0
    while n > 0:
        total += n
        n -= 1
    return total


rec_sum = Primitive(
    name="rec_sum", kind="unbounded", max_complexity=9,
    emit_c=_rec_sum_emit, oracle=_rec_sum_oracle,
    out_bound=lambda b, p: p['cap'] * (p['cap'] + 1) // 2,
    params_for=lambda idx, st: {"cap": 10 + _ent(idx, st, 110)[0]},
    cites=("ISO C11 6.5.2.2", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Recursive Euclidean GCD                                                      #
# --------------------------------------------------------------------------- #
def _rec_gcd_emit(st, iv, ov, p):
    # gcd(a, b) by recursion; both operands reduced into [0, mod). Result <= mod-1.
    # a strictly decreases toward 0 via the modulo, so the recursion terminates.
    h = (f"static int rgcd_{st}(int a_{st}, int b_{st}) {{\n"
         f"    if (b_{st} == 0) return a_{st};\n"
         f"    return rgcd_{st}(b_{st}, a_{st} %% b_{st});\n"
         f"}}\n") % ()
    b = (f"    {{ int a_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int b_{st} = {p['k']};\n"
         f"      {ov} = rgcd_{st}(a_{st}, b_{st}); }}\n") % ()
    return (h, b)


def _rec_gcd_oracle(v, p):
    a = ((v % p['mod']) + p['mod']) % p['mod']
    b = p['k']
    while b != 0:
        a, b = b, a % b
    return a


rec_gcd = Primitive(
    name="rec_gcd", kind="unbounded", max_complexity=9,
    emit_c=_rec_gcd_emit, oracle=_rec_gcd_oracle,
    out_bound=lambda b, p: p['mod'] - 1,  # gcd(a, k) <= a <= mod-1
    params_for=lambda idx, st: (lambda m, k: {"mod": 60 + m, "k": 1 + k})(*_ent(idx, st, 200, 60)),
    cites=("ISO C11 6.5.2.2", "ISO C11 6.5.5"))


# --------------------------------------------------------------------------- #
# Fibonacci modulo m  (recursive, n bounded)                                  #
# --------------------------------------------------------------------------- #
def _fib_mod_emit(st, iv, ov, p):
    # n reduced into [0, cap]; classic two-branch recursion, every value kept in
    # [0, mod) by the modulo so no addition can overflow. Result <= mod-1.
    h = (f"static int rfib_{st}(int n_{st}) {{\n"
         f"    if (n_{st} <= 0) return 0;\n"
         f"    if (n_{st} == 1) return 1 %% {p['mod']};\n"
         f"    return (rfib_{st}(n_{st} - 1) + rfib_{st}(n_{st} - 2)) %% {p['mod']};\n"
         f"}}\n") % ()
    b = (f"    {{ int t_{st} = (({iv} %% {p['cap'] + 1}) + {p['cap'] + 1}) %% {p['cap'] + 1};\n"
         f"      {ov} = rfib_{st}(t_{st}); }}\n") % ()
    return (h, b)


def _fib_mod_oracle(v, p):
    n = ((v % (p['cap'] + 1)) + (p['cap'] + 1)) % (p['cap'] + 1)
    if n <= 0:
        return 0
    a, b = 0, 1 % p['mod']
    for _ in range(2, n + 1):
        a, b = b, (a + b) % p['mod']
    return b if n >= 1 else a


# Per sp T02:09Z 12th-pass dedup: recursive implementation (two-branch recursion).
# Sibling fib_mod_iter at mod_sequences.py uses iterative loop with the same I/O
# semantics. Renamed to disambiguate audit-trail + random.choice weight + downstream chain.
fib_mod_recur = Primitive(
    name="fib_mod_recur", kind="unbounded", max_complexity=9,
    emit_c=_fib_mod_emit, oracle=_fib_mod_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    # cap kept small: two-branch recursion is exponential, so cap <= ~24.
    params_for=lambda idx, st: (lambda c, m: {"cap": 8 + c, "mod": 13 + m})(*_ent(idx, st, 16, 90)),
    cites=("ISO C11 6.5.2.2", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Recursive digit sum                                                         #
# --------------------------------------------------------------------------- #
def _rec_digsum_emit(st, iv, ov, p):
    # value reduced into [0, mod); rdigsum(x) = x%%10 + rdigsum(x/10), base x==0 -> 0.
    # x strictly decreases (integer /10) so the recursion terminates; sum <= 9*digits.
    h = (f"static int rdigsum_{st}(int x_{st}) {{\n"
         f"    if (x_{st} <= 0) return 0;\n"
         f"    return (x_{st} %% 10) + rdigsum_{st}(x_{st} / 10);\n"
         f"}}\n") % ()
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      {ov} = rdigsum_{st}(x_{st}); }}\n") % ()
    return (h, b)


def _rec_digsum_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    while x > 0:
        acc += x % 10
        x //= 10
    return acc


rec_digsum = Primitive(
    name="rec_digsum", kind="unbounded", max_complexity=9,
    emit_c=_rec_digsum_emit, oracle=_rec_digsum_oracle,
    out_bound=lambda b, p: 9 * len(str(p['mod'])),
    params_for=lambda idx, st: {"mod": 100 + _ent(idx, st, 900)[0]},
    cites=("ISO C11 6.5.2.2",))


PRIMS = [rec_sum, rec_gcd, fib_mod_recur, rec_digsum]
