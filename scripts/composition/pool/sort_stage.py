"""Sort-stage primitives for the high-diversity strict-C generator.

Each primitive builds a small bounded array deterministically from the reduced
incoming carry, insertion-sorts it in place, then extracts a scalar statistic
(median / kth element / range / count-distinct). Every name is suffixed with the
stage index so two composed instances never collide, and every Python oracle
mirrors the emitted C bit-for-bit.

Safety contract (obeyed by all primitives):
  * the incoming carry is reduced FIRST: ``v = ((v %% MOD) + MOD) %% MOD`` with
    MOD < ~1000, before any array fill -- this also fixes signed-% parity;
  * the array length ``n`` is a small compile-time constant and every element is
    ``(... ) %% MOD`` so it is in ``[0, MOD)``; no product mixes two unbounded
    values (each factor is already < ~1000);
  * the output is in ``[0, out_bound]`` with ``out_bound`` a small compile-time
    constant (an element value <= MOD-1, a range <= MOD-1, or a count <= n).
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# Shared array-build + insertion-sort emitter helpers                          #
# --------------------------------------------------------------------------- #
def _fill_and_sort_c(st, iv, p):
    """Emit C that declares ``arr_{st}[n]``, fills it from ``iv``, and sorts it.

    Fill rule (mirrored by ``_fill_and_sort_py``): element i is
    ``(base + i*mul + (base/(i+1))) %% MOD`` -- a deterministic spread that
    depends on the reduced base so distinct inputs give distinct arrays.
    """
    n, mul, mod = p["n"], p["mul"], p["mod"]
    return (
        f"      int base_{st} = (({iv} %% {mod}) + {mod}) %% {mod};\n"
        f"      int arr_{st}[{n}];\n"
        f"      for (int i_{st} = 0; i_{st} < {n}; ++i_{st}) {{\n"
        f"          arr_{st}[i_{st}] = (base_{st} + i_{st} * {mul}\n"
        f"                              + base_{st} / (i_{st} + 1)) %% {mod};\n"
        f"      }}\n"
        f"      for (int i_{st} = 1; i_{st} < {n}; ++i_{st}) {{\n"
        f"          int key_{st} = arr_{st}[i_{st}];\n"
        f"          int j_{st} = i_{st} - 1;\n"
        f"          while (j_{st} >= 0 && arr_{st}[j_{st}] > key_{st}) {{\n"
        f"              arr_{st}[j_{st} + 1] = arr_{st}[j_{st}];\n"
        f"              --j_{st};\n"
        f"          }}\n"
        f"          arr_{st}[j_{st} + 1] = key_{st};\n"
        f"      }}\n"
    )


def _fill_and_sort_py(v, p):
    """Python mirror of ``_fill_and_sort_c``: return the sorted bounded array."""
    n, mul, mod = p["n"], p["mul"], p["mod"]
    base = ((v % mod) + mod) % mod
    arr = [(base + i * mul + base // (i + 1)) % mod for i in range(n)]
    arr.sort()
    return arr


# --------------------------------------------------------------------------- #
# median -- middle element of the sorted array (odd n => single element)       #
# --------------------------------------------------------------------------- #
def _sort_median_emit(st, iv, ov, p):
    mid = p["n"] // 2  # n is forced odd, so this is the unique middle index
    b = (
        f"    {{\n" + _fill_and_sort_c(st, iv, p) +
        f"      {ov} = arr_{st}[{mid}];\n"
        f"    }}\n"
    ) % ()
    return ("", b)


def _sort_median_oracle(v, p):
    arr = _fill_and_sort_py(v, p)
    return arr[p["n"] // 2]


sort_median = Primitive(
    name="sort_median", kind="unbounded", max_complexity=6,
    emit_c=_sort_median_emit, oracle=_sort_median_oracle,
    out_bound=lambda b, p: p["mod"] - 1,
    params_for=lambda idx, st: (lambda n, mul, m:
        {"n": 5 + 2 * (n % 5), "mul": mul, "mod": 60 + m})(
        *_ent(idx, st, 9, 13, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


# --------------------------------------------------------------------------- #
# kth -- the k-th smallest (0-indexed) element of the sorted array            #
# --------------------------------------------------------------------------- #
def _sort_kth_emit(st, iv, ov, p):
    b = (
        f"    {{\n" + _fill_and_sort_c(st, iv, p) +
        f"      {ov} = arr_{st}[{p['k']}];\n"
        f"    }}\n"
    ) % ()
    return ("", b)


def _sort_kth_oracle(v, p):
    arr = _fill_and_sort_py(v, p)
    return arr[p["k"]]


sort_kth = Primitive(
    name="sort_kth", kind="unbounded", max_complexity=6,
    emit_c=_sort_kth_emit, oracle=_sort_kth_oracle,
    out_bound=lambda b, p: p["mod"] - 1,
    params_for=lambda idx, st: (lambda n, kk, mul, m:
        (lambda nn: {"n": nn, "k": kk % nn, "mul": mul, "mod": 55 + m})(6 + (n % 6)))(
        *_ent(idx, st, 9, 17, 13, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


# --------------------------------------------------------------------------- #
# range -- max minus min of the sorted array (last - first)                   #
# --------------------------------------------------------------------------- #
def _sort_range_emit(st, iv, ov, p):
    last = p["n"] - 1
    b = (
        f"    {{\n" + _fill_and_sort_c(st, iv, p) +
        f"      {ov} = arr_{st}[{last}] - arr_{st}[0];\n"
        f"    }}\n"
    ) % ()
    return ("", b)


def _sort_range_oracle(v, p):
    arr = _fill_and_sort_py(v, p)
    return arr[p["n"] - 1] - arr[0]


sort_range = Primitive(
    name="sort_range", kind="unbounded", max_complexity=6,
    emit_c=_sort_range_emit, oracle=_sort_range_oracle,
    out_bound=lambda b, p: p["mod"] - 1,  # max-min <= (mod-1) - 0
    params_for=lambda idx, st: (lambda n, mul, m:
        {"n": 6 + (n % 7), "mul": mul, "mod": 70 + m})(
        *_ent(idx, st, 9, 13, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


# --------------------------------------------------------------------------- #
# count_distinct -- distinct values, counted in one pass over the sorted array #
# --------------------------------------------------------------------------- #
def _sort_distinct_emit(st, iv, ov, p):
    n = p["n"]
    b = (
        f"    {{\n" + _fill_and_sort_c(st, iv, p) +
        f"      int distinct_{st} = {n} > 0 ? 1 : 0;\n"
        f"      for (int i_{st} = 1; i_{st} < {n}; ++i_{st}) {{\n"
        f"          if (arr_{st}[i_{st}] != arr_{st}[i_{st} - 1]) ++distinct_{st};\n"
        f"      }}\n"
        f"      {ov} = distinct_{st};\n"
        f"    }}\n"
    ) % ()
    return ("", b)


def _sort_distinct_oracle(v, p):
    arr = _fill_and_sort_py(v, p)
    n = p["n"]
    distinct = 1 if n > 0 else 0
    for i in range(1, n):
        if arr[i] != arr[i - 1]:
            distinct += 1
    return distinct


sort_distinct = Primitive(
    name="sort_distinct", kind="unbounded", max_complexity=6,
    emit_c=_sort_distinct_emit, oracle=_sort_distinct_oracle,
    out_bound=lambda b, p: p["n"],  # at most n distinct values
    params_for=lambda idx, st: (lambda n, mul, m:
        {"n": 8 + (n % 9), "mul": mul, "mod": 12 + m})(
        *_ent(idx, st, 9, 13, 18)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


PRIMS = [sort_median, sort_kth, sort_range, sort_distinct]
