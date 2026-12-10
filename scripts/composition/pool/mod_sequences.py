"""Compositional primitives -- domain: mod_sequences.

Bounded integer-sequence transforms over a single scalar ``int`` carry. Every primitive
obeys the safety contract from ``composition.primitives``: the incoming carry is reduced
into a small range (MOD < ~1000) BEFORE any arithmetic (which also fixes C-truncation vs
Python-floor ``%`` parity); only small*small products are ever formed; and the output is
provably in [0, out_bound] for a small compile-time out_bound. The Python oracle mirrors
the emitted C bit-for-bit (floored ``%``, integer ``//``).

Primitives:
  * lcg_cycle_len  -- steps a bounded LCG takes until it revisits a value (capped).
  * collatz_steps  -- collatz (3x+1 / x/2) step count to reach 1, value- and step-capped.
  * fib_mod        -- nth Fibonacci taken modulo a small constant.
  * tribonacci_mod -- nth Tribonacci (3-term recurrence) taken modulo a small constant.
  * lcg_hits       -- count of the first N LCG iterates divisible by k.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Mirrors ``composition.primitives._ent`` (replicated so this module is self-contained)."""
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# lcg_cycle_len: steps a bounded LCG takes until a value repeats (capped)      #
# --------------------------------------------------------------------------- #
def _lcg_cycle_emit(st, iv, ov, p):
    # x starts in [0,mod); a "seen" bitmap of size mod (mod < ~1000) marks visited values.
    # Each step advances the LCG and counts; stop when the next value was already seen or
    # the cap is hit. a*x with a < mod and x < mod stays well under INT_MAX.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int seen_{st}[{p['mod']}] = {{0}};\n"
         f"      int steps_{st} = 0;\n"
         f"      seen_{st}[x_{st}] = 1;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['cap']}; ++i_{st}) {{\n"
         f"          x_{st} = (x_{st} * {p['a']} + {p['c']}) %% {p['mod']};\n"
         f"          ++steps_{st};\n"
         f"          if (seen_{st}[x_{st}]) break;\n"
         f"          seen_{st}[x_{st}] = 1;\n"
         f"      }}\n"
         f"      {ov} = steps_{st}; }}\n") % ()
    return ("", b)


def _lcg_cycle_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    seen = [0] * p['mod']
    steps = 0
    seen[x] = 1
    for _ in range(p['cap']):
        x = (x * p['a'] + p['c']) % p['mod']
        steps += 1
        if seen[x]:
            break
        seen[x] = 1
    return steps


lcg_cycle_len = Primitive(
    name="lcg_cycle_len", kind="unbounded", max_complexity=9,
    emit_c=_lcg_cycle_emit, oracle=_lcg_cycle_oracle,
    out_bound=lambda b, p: p['cap'],
    params_for=lambda idx, st: (lambda a, c, m, cap: {"a": 1 + a, "c": c, "mod": 17 + m, "cap": 8 + cap})(
        *_ent(idx, st, 12, 30, 80, 24)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# collatz_steps: 3x+1 / x/2 step count to reach 1 (value- and step-capped)     #
# --------------------------------------------------------------------------- #
def _collatz_emit(st, iv, ov, p):
    # Reduce into [1,mod). Standard Collatz: even -> /2, odd -> 3x+1. The 3x+1 branch is
    # gated on x <= vmax so 3*x+1 (<= 3*vmax+1) never overflows int; an explicit step cap
    # bounds the loop. Output is the step count, <= cap.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      if (x_{st} < 1) x_{st} = 1;\n"
         f"      int steps_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['cap']}; ++i_{st}) {{\n"
         f"          if (x_{st} == 1) break;\n"
         f"          if (x_{st} %% 2 == 0) {{ x_{st} /= 2; }}\n"
         f"          else if (x_{st} <= {p['vmax']}) {{ x_{st} = 3 * x_{st} + 1; }}\n"
         f"          else {{ break; }}\n"
         f"          ++steps_{st};\n"
         f"      }}\n"
         f"      {ov} = steps_{st}; }}\n") % ()
    return ("", b)


def _collatz_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    if x < 1:
        x = 1
    steps = 0
    for _ in range(p['cap']):
        if x == 1:
            break
        if x % 2 == 0:
            x //= 2
        elif x <= p['vmax']:
            x = 3 * x + 1
        else:
            break
        steps += 1
    return steps


collatz_steps = Primitive(
    name="collatz_steps", kind="unbounded", max_complexity=9,
    emit_c=_collatz_emit, oracle=_collatz_oracle,
    out_bound=lambda b, p: p['cap'],
    params_for=lambda idx, st: (lambda m, cap: {"mod": 64 + m, "vmax": 4000, "cap": 80 + cap})(
        *_ent(idx, st, 400, 120)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# fib_mod: nth Fibonacci modulo a small constant                              #
# --------------------------------------------------------------------------- #
def _fib_mod_emit(st, iv, ov, p):
    # n is reduced into [0,nmax); iterate Fibonacci mod m. a,b stay in [0,m) so a+b < 2m
    # (< ~2000) -- no overflow. Output is fib(n) %% m, in [0, m-1].
    b = (f"    {{ int n_{st} = (({iv} %% {p['nmax']}) + {p['nmax']}) %% {p['nmax']};\n"
         f"      int a_{st} = 0, b_{st} = 1 %% {p['mod']};\n"
         f"      for (int i_{st} = 0; i_{st} < n_{st}; ++i_{st}) {{\n"
         f"          int t_{st} = (a_{st} + b_{st}) %% {p['mod']};\n"
         f"          a_{st} = b_{st};\n"
         f"          b_{st} = t_{st};\n"
         f"      }}\n"
         f"      {ov} = a_{st}; }}\n") % ()
    return ("", b)


def _fib_mod_oracle(v, p):
    n = ((v % p['nmax']) + p['nmax']) % p['nmax']
    a, b = 0, 1 % p['mod']
    for _ in range(n):
        a, b = b, (a + b) % p['mod']
    return a


# Per sp T02:09Z 12th-pass dedup: iterative implementation (loop-based, modular accumulator).
# Sibling fib_mod_recur at recursion.py uses recursive call structure with the same I/O
# semantics. Renamed to disambiguate audit-trail + random.choice weight + downstream chain.
fib_mod_iter = Primitive(
    name="fib_mod_iter", kind="unbounded", max_complexity=9,
    emit_c=_fib_mod_emit, oracle=_fib_mod_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda nm, m: {"nmax": 12 + nm, "mod": 13 + m})(*_ent(idx, st, 40, 90)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# tribonacci_mod: nth Tribonacci (3-term recurrence) modulo a small constant   #
# --------------------------------------------------------------------------- #
def _tribonacci_mod_emit(st, iv, ov, p):
    # n reduced into [0,nmax); iterate a 3-term recurrence mod m. Each term is in [0,m),
    # so a+b+c < 3m (< ~3000) -- no overflow. Output is trib(n) %% m, in [0, m-1].
    b = (f"    {{ int n_{st} = (({iv} %% {p['nmax']}) + {p['nmax']}) %% {p['nmax']};\n"
         f"      int a_{st} = 0, b_{st} = 1 %% {p['mod']}, c_{st} = 1 %% {p['mod']};\n"
         f"      for (int i_{st} = 0; i_{st} < n_{st}; ++i_{st}) {{\n"
         f"          int t_{st} = (a_{st} + b_{st} + c_{st}) %% {p['mod']};\n"
         f"          a_{st} = b_{st};\n"
         f"          b_{st} = c_{st};\n"
         f"          c_{st} = t_{st};\n"
         f"      }}\n"
         f"      {ov} = a_{st}; }}\n") % ()
    return ("", b)


def _tribonacci_mod_oracle(v, p):
    n = ((v % p['nmax']) + p['nmax']) % p['nmax']
    a, b, c = 0, 1 % p['mod'], 1 % p['mod']
    for _ in range(n):
        a, b, c = b, c, (a + b + c) % p['mod']
    return a


tribonacci_mod = Primitive(
    name="tribonacci_mod", kind="unbounded", max_complexity=9,
    emit_c=_tribonacci_mod_emit, oracle=_tribonacci_mod_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda nm, m: {"nmax": 12 + nm, "mod": 13 + m})(*_ent(idx, st, 36, 90)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# lcg_hits: count of the first N LCG iterates divisible by k                   #
# --------------------------------------------------------------------------- #
def _lcg_hits_emit(st, iv, ov, p):
    # x starts in [0,mod); advance the LCG n times, counting iterates with x %% k == 0.
    # a*x with a < mod and x < mod stays well under INT_MAX. Output is the count, <= n.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          x_{st} = (x_{st} * {p['a']} + {p['c']}) %% {p['mod']};\n"
         f"          if (x_{st} %% {p['k']} == 0) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _lcg_hits_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 0
    for _ in range(p['n']):
        x = (x * p['a'] + p['c']) % p['mod']
        if x % p['k'] == 0:
            cnt += 1
    return cnt


lcg_hits = Primitive(
    name="lcg_hits", kind="unbounded", max_complexity=9,
    emit_c=_lcg_hits_emit, oracle=_lcg_hits_oracle,
    out_bound=lambda b, p: p['n'],
    params_for=lambda idx, st: (lambda a, c, m, n, k: {"a": 1 + a, "c": c, "mod": 17 + m,
                                                       "n": 6 + n, "k": 2 + k})(
        *_ent(idx, st, 12, 30, 80, 14, 5)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


PRIMS = [lcg_cycle_len, collatz_steps, fib_mod_iter, tribonacci_mod, lcg_hits]
