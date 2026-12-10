"""Composable strict-C primitives -- domain: array_search.

Each primitive takes the scalar carry, reduces it into a small range, builds a
small bounded array deterministically from it, then runs a classic linear/binary
search query and emits a small bounded scalar (an index or a count). The C emitter
and the Python oracle mirror each other bit-for-bit so the compositional engine can
bake a provable expected value into every testbench.

Safety contract obeyed by all primitives here:
  * the carry is reduced FIRST: ``v = ((v % MOD) + MOD) % MOD`` with MOD < ~1000;
  * array length ``n`` is a small compile-time constant; every element is itself a
    ``% MOD`` value, so all arithmetic is small*small / small+small (no unbounded
    products, no overflow);
  * output lives in [0, out_bound] with out_bound a small compile-time constant
    (an index in [0, n], or a count in [0, n]).

Every local/helper C name is suffixed with the ``stage`` index so two composed
instances never collide.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int per (idx, stage), reduced into each modulus.

    Mirrors ``primitives._ent`` so this module is self-contained.
    """
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# first_index_eq -- linear scan, first index whose element equals the target   #
# --------------------------------------------------------------------------- #
def _first_index_eq_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int tgt_{st} = (v_{st} + {p['toff']}) %% {p['mod']};\n"
         f"      int a_{st}[{p['n']}];\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st})\n"
         f"          a_{st}[i_{st}] = (v_{st} + i_{st} * {p['step']}) %% {p['mod']};\n"
         f"      int res_{st} = {p['n']};\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          if (a_{st}[i_{st}] == tgt_{st}) {{ res_{st} = i_{st}; break; }}\n"
         f"      }}\n"
         f"      {ov} = res_{st}; }}\n") % ()
    return ("", b)


def _first_index_eq_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    tgt = (x + p['toff']) % p['mod']
    a = [(x + i * p['step']) % p['mod'] for i in range(p['n'])]
    res = p['n']
    for i in range(p['n']):
        if a[i] == tgt:
            res = i
            break
    return res


first_index_eq = Primitive(
    name="first_index_eq", kind="unbounded", max_complexity=9,
    emit_c=_first_index_eq_emit, oracle=_first_index_eq_oracle,
    out_bound=lambda b, p: p['n'],  # an index in [0, n-1], or n for "not found"
    params_for=lambda idx, st: (lambda n, step, toff, m: {
        "n": 6 + n, "step": step, "toff": toff, "mod": 37 + m})(
        *_ent(idx, st, 12, 9, 20, 40)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


# --------------------------------------------------------------------------- #
# count_less -- how many elements are strictly less than the target            #
# --------------------------------------------------------------------------- #
def _count_less_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int tgt_{st} = (v_{st} + {p['toff']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int e_{st} = (v_{st} + i_{st} * {p['step']}) %% {p['mod']};\n"
         f"          if (e_{st} < tgt_{st}) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _count_less_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    tgt = (x + p['toff']) % p['mod']
    cnt = 0
    for i in range(p['n']):
        e = (x + i * p['step']) % p['mod']
        if e < tgt:
            cnt += 1
    return cnt


count_less = Primitive(
    name="count_less", kind="unbounded", max_complexity=9,
    emit_c=_count_less_emit, oracle=_count_less_oracle,
    out_bound=lambda b, p: p['n'],  # a count in [0, n]
    params_for=lambda idx, st: (lambda n, step, toff, m: {
        "n": 5 + n, "step": step, "toff": toff, "mod": 41 + m})(
        *_ent(idx, st, 14, 11, 30, 50)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# count_eq -- how many elements equal the target                              #
# --------------------------------------------------------------------------- #
def _count_eq_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int tgt_{st} = (v_{st} + {p['toff']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int e_{st} = (v_{st} + i_{st} * {p['step']}) %% {p['mwrap']};\n"
         f"          if (e_{st} == tgt_{st}) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _count_eq_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    tgt = (x + p['toff']) % p['mod']
    cnt = 0
    for i in range(p['n']):
        e = (x + i * p['step']) % p['mwrap']
        if e == tgt:
            cnt += 1
    return cnt


count_eq = Primitive(
    name="count_eq", kind="unbounded", max_complexity=9,
    emit_c=_count_eq_emit, oracle=_count_eq_oracle,
    out_bound=lambda b, p: p['n'],  # a count in [0, n]
    # mwrap < mod makes collisions (duplicate elements) likely, so counts vary.
    params_for=lambda idx, st: (lambda n, step, toff, m: {
        "n": 8 + n, "step": step, "toff": toff, "mod": 60 + m, "mwrap": 7 + (m % 11)})(
        *_ent(idx, st, 16, 9, 40, 30)),
    cites=("ISO C11 6.8.5",))


# --------------------------------------------------------------------------- #
# binsearch_hit -- insertion-sort then binary-search: index of the hit (or n)  #
# --------------------------------------------------------------------------- #
def _binsearch_hit_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int tgt_{st} = (v_{st} + {p['toff']}) %% {p['mod']};\n"
         f"      int a_{st}[{p['n']}];\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st})\n"
         f"          a_{st}[i_{st}] = (v_{st} + i_{st} * {p['step']}) %% {p['mod']};\n"
         f"      for (int i_{st} = 1; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int key_{st} = a_{st}[i_{st}];\n"
         f"          int j_{st} = i_{st} - 1;\n"
         f"          while (j_{st} >= 0 && a_{st}[j_{st}] > key_{st}) {{\n"
         f"              a_{st}[j_{st} + 1] = a_{st}[j_{st}];\n"
         f"              --j_{st};\n"
         f"          }}\n"
         f"          a_{st}[j_{st} + 1] = key_{st};\n"
         f"      }}\n"
         f"      int lo_{st} = 0, hi_{st} = {p['n']} - 1, res_{st} = {p['n']};\n"
         f"      while (lo_{st} <= hi_{st}) {{\n"
         f"          int mid_{st} = lo_{st} + (hi_{st} - lo_{st}) / 2;\n"
         f"          if (a_{st}[mid_{st}] == tgt_{st}) {{ res_{st} = mid_{st}; break; }}\n"
         f"          else if (a_{st}[mid_{st}] < tgt_{st}) lo_{st} = mid_{st} + 1;\n"
         f"          else hi_{st} = mid_{st} - 1;\n"
         f"      }}\n"
         f"      {ov} = res_{st}; }}\n") % ()
    return ("", b)


def _binsearch_hit_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    tgt = (x + p['toff']) % p['mod']
    a = [(x + i * p['step']) % p['mod'] for i in range(p['n'])]
    # insertion sort, mirroring the C exactly
    for i in range(1, p['n']):
        key = a[i]
        j = i - 1
        while j >= 0 and a[j] > key:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = key
    lo, hi, res = 0, p['n'] - 1, p['n']
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        if a[mid] == tgt:
            res = mid
            break
        elif a[mid] < tgt:
            lo = mid + 1
        else:
            hi = mid - 1
    return res


binsearch_hit = Primitive(
    name="binsearch_hit", kind="unbounded", max_complexity=9,
    emit_c=_binsearch_hit_emit, oracle=_binsearch_hit_oracle,
    out_bound=lambda b, p: p['n'],  # a sorted index in [0, n-1], or n for "miss"
    params_for=lambda idx, st: (lambda n, step, toff, m: {
        "n": 7 + n, "step": step, "toff": toff, "mod": 33 + m})(
        *_ent(idx, st, 12, 9, 18, 40)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


# --------------------------------------------------------------------------- #
# binsearch_probe_len -- (sort then) count binary-search probes to hit-or-miss #
# --------------------------------------------------------------------------- #
def _binsearch_probe_len_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int tgt_{st} = (v_{st} + {p['toff']}) %% {p['mod']};\n"
         f"      int a_{st}[{p['n']}];\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st})\n"
         f"          a_{st}[i_{st}] = (v_{st} + i_{st} * {p['step']}) %% {p['mod']};\n"
         f"      for (int i_{st} = 1; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int key_{st} = a_{st}[i_{st}];\n"
         f"          int j_{st} = i_{st} - 1;\n"
         f"          while (j_{st} >= 0 && a_{st}[j_{st}] > key_{st}) {{\n"
         f"              a_{st}[j_{st} + 1] = a_{st}[j_{st}];\n"
         f"              --j_{st};\n"
         f"          }}\n"
         f"          a_{st}[j_{st} + 1] = key_{st};\n"
         f"      }}\n"
         f"      int lo_{st} = 0, hi_{st} = {p['n']} - 1, probes_{st} = 0;\n"
         f"      while (lo_{st} <= hi_{st}) {{\n"
         f"          int mid_{st} = lo_{st} + (hi_{st} - lo_{st}) / 2;\n"
         f"          ++probes_{st};\n"
         f"          if (a_{st}[mid_{st}] == tgt_{st}) break;\n"
         f"          else if (a_{st}[mid_{st}] < tgt_{st}) lo_{st} = mid_{st} + 1;\n"
         f"          else hi_{st} = mid_{st} - 1;\n"
         f"      }}\n"
         f"      {ov} = probes_{st}; }}\n") % ()
    return ("", b)


def _binsearch_probe_len_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    tgt = (x + p['toff']) % p['mod']
    a = [(x + i * p['step']) % p['mod'] for i in range(p['n'])]
    for i in range(1, p['n']):
        key = a[i]
        j = i - 1
        while j >= 0 and a[j] > key:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = key
    lo, hi, probes = 0, p['n'] - 1, 0
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        probes += 1
        if a[mid] == tgt:
            break
        elif a[mid] < tgt:
            lo = mid + 1
        else:
            hi = mid - 1
    return probes


binsearch_probe_len = Primitive(
    name="binsearch_probe_len", kind="unbounded", max_complexity=9,
    emit_c=_binsearch_probe_len_emit, oracle=_binsearch_probe_len_oracle,
    # probes <= ceil(log2(n+1)) < n+1; bound generously by n (n>=8 here).
    out_bound=lambda b, p: p['n'],
    params_for=lambda idx, st: (lambda n, step, toff, m: {
        "n": 7 + n, "step": step, "toff": toff, "mod": 45 + m})(
        *_ent(idx, st, 13, 9, 22, 40)),
    cites=("ISO C11 6.8.5",))


PRIMS = [first_index_eq, count_less, count_eq, binsearch_hit, binsearch_probe_len]
