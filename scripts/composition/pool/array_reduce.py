"""array_reduce pool: build a bounded int array from the carry, then reduce it.

Each primitive deterministically materializes a small fixed-length array
``a[i] = (base + i*mul) %% mod`` (with ``base`` the carry reduced into ``[0, mod)``)
and folds it to a single scalar: sum / max / min / range / count-distinct. Every
element is already in ``[0, mod)`` with ``mod`` a small compile-time constant, so no
product or sum can overflow and the output bound is a provable compile-time constant.

Safety contract obeyed (see composition/primitives.py):
  * carry is reduced FIRST: ``base = ((v %% mod) + mod) %% mod``;
  * array length ``n`` is a small constant; ``mul`` small; ``mod < ~1000``;
  * every element ``(base + i*mul) %% mod`` is in ``[0, mod)`` -- no unbounded product;
  * the fold output is in ``[0, out_bound]`` with ``out_bound`` a compile-time constant.

All names are suffixed with ``stage`` so two composed instances never collide.
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# Shared element model: a[i] = (base + i*mul) %% mod, with base = reduced carry. #
# Both mul and mod are small constants, so (i*mul) and the running value stay   #
# bounded; the modulo keeps each element in [0, mod).                           #
# --------------------------------------------------------------------------- #
def _elem_oracle(base, i, p):
    """Python mirror of the C element expression (base + i*mul) %% mod, all small."""
    return (base + i * p["mul"]) % p["mod"]


def _params(idx, st):
    """n in [3,12], mul in [1,7], mod in [11,~210] -- all small, all positive."""
    n, mul, m = _ent(idx, st, 10, 7, 200)
    return {"n": 2 + n, "mul": mul, "mod": 11 + m}


# --------------------------------------------------------------------------- #
# 1. arr_sum -- sum of the bounded array.                                      #
# --------------------------------------------------------------------------- #
def _arr_sum_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int sum_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          sum_{st} += a_{st};\n"
         f"      }}\n"
         f"      {ov} = sum_{st}; }}\n") % ()
    return ("", b)


def _arr_sum_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    s = 0
    for i in range(p['n']):
        s += _elem_oracle(base, i, p)
    return s


arr_sum = Primitive(
    name="arr_sum", kind="unbounded", max_complexity=9,
    emit_c=_arr_sum_emit, oracle=_arr_sum_oracle,
    out_bound=lambda b, p: p['n'] * (p['mod'] - 1),  # n elements, each <= mod-1
    params_for=_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# 2. arr_max -- maximum element of the bounded array.                          #
# --------------------------------------------------------------------------- #
def _arr_max_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int mx_{st} = (base_{st} + 0 * {p['mul']}) %% {p['mod']};\n"
         f"      for (int i_{st} = 1; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (a_{st} > mx_{st}) mx_{st} = a_{st};\n"
         f"      }}\n"
         f"      {ov} = mx_{st}; }}\n") % ()
    return ("", b)


def _arr_max_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    mx = _elem_oracle(base, 0, p)
    for i in range(1, p['n']):
        a = _elem_oracle(base, i, p)
        if a > mx:
            mx = a
    return mx


arr_max = Primitive(
    name="arr_max", kind="unbounded", max_complexity=9,
    emit_c=_arr_max_emit, oracle=_arr_max_oracle,
    out_bound=lambda b, p: p['mod'] - 1,  # any element <= mod-1
    params_for=_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# 3. arr_min -- minimum element of the bounded array.                          #
# --------------------------------------------------------------------------- #
def _arr_min_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int mn_{st} = (base_{st} + 0 * {p['mul']}) %% {p['mod']};\n"
         f"      for (int i_{st} = 1; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (a_{st} < mn_{st}) mn_{st} = a_{st};\n"
         f"      }}\n"
         f"      {ov} = mn_{st}; }}\n") % ()
    return ("", b)


def _arr_min_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    mn = _elem_oracle(base, 0, p)
    for i in range(1, p['n']):
        a = _elem_oracle(base, i, p)
        if a < mn:
            mn = a
    return mn


arr_min = Primitive(
    name="arr_min", kind="unbounded", max_complexity=9,
    emit_c=_arr_min_emit, oracle=_arr_min_oracle,
    out_bound=lambda b, p: p['mod'] - 1,  # any element <= mod-1
    params_for=_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# 4. arr_range -- (max - min) of the bounded array. Non-negative by definition. #
# --------------------------------------------------------------------------- #
def _arr_range_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int mx_{st} = (base_{st} + 0 * {p['mul']}) %% {p['mod']};\n"
         f"      int mn_{st} = mx_{st};\n"
         f"      for (int i_{st} = 1; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (a_{st} > mx_{st}) mx_{st} = a_{st};\n"
         f"          if (a_{st} < mn_{st}) mn_{st} = a_{st};\n"
         f"      }}\n"
         f"      {ov} = mx_{st} - mn_{st}; }}\n") % ()
    return ("", b)


def _arr_range_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    mx = _elem_oracle(base, 0, p)
    mn = mx
    for i in range(1, p['n']):
        a = _elem_oracle(base, i, p)
        if a > mx:
            mx = a
        if a < mn:
            mn = a
    return mx - mn


arr_range = Primitive(
    name="arr_range", kind="unbounded", max_complexity=9,
    emit_c=_arr_range_emit, oracle=_arr_range_oracle,
    out_bound=lambda b, p: p['mod'] - 1,  # 0 <= max-min <= mod-1
    params_for=_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# 5. arr_count_distinct -- number of distinct values in the bounded array.     #
# Uses a fixed-size seen[] indexed by value in [0, mod) (no dynamic memory).   #
# --------------------------------------------------------------------------- #
def _arr_count_distinct_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int seen_{st}[{p['mod']}] = {{0}};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st} * {p['mul']}) %% {p['mod']};\n"
         f"          if (seen_{st}[a_{st}] == 0) {{ seen_{st}[a_{st}] = 1; ++cnt_{st}; }}\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _arr_count_distinct_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    seen = [0] * p['mod']
    cnt = 0
    for i in range(p['n']):
        a = _elem_oracle(base, i, p)
        if seen[a] == 0:
            seen[a] = 1
            cnt += 1
    return cnt


arr_count_distinct = Primitive(
    name="arr_count_distinct", kind="unbounded", max_complexity=9,
    emit_c=_arr_count_distinct_emit, oracle=_arr_count_distinct_oracle,
    out_bound=lambda b, p: p['n'],  # at most n distinct values
    params_for=_params,
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


PRIMS = [arr_sum, arr_max, arr_min, arr_range, arr_count_distinct]
