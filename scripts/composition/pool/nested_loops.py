"""Doubly-nested-loop primitives for the high-diversity strict-C generator.

Each primitive runs two nested ``for`` loops over small COMPILE-TIME bounds and folds
the reduced carry through them. Per the safety contract, the incoming carry is reduced
into ``[0, MOD)`` (MOD < ~1000) FIRST, every product is small*small (a reduced value or
a loop index, each < ~1000), and the running accumulator is kept modded so nothing
overflows a 32-bit ``int``. Outputs are provably in ``[0, out_bound]`` with out_bound a
small compile-time constant.

Domain: nested_loops. Wire type is scalar ``int``; every local is ``*_%(stage)d``-suffixed
so two instances of the same primitive never collide when composed.
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# 1. Triangular sum mod: sum over 0 <= i < j < n of (base + i + j), reduced.   #
# --------------------------------------------------------------------------- #
def _tri_sum_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          for (int j_{st} = i_{st} + 1; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"              acc_{st} = (acc_{st} + (base_{st} + i_{st} + j_{st})"
         f" %% {p['mod']}) %% {p['mod']};\n"
         f"          }}\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _tri_sum_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for i in range(p['n']):
        for j in range(i + 1, p['n']):
            acc = (acc + (base + i + j) % p['mod']) % p['mod']
    return acc


tri_sum_mod = Primitive(
    name="tri_sum_mod", kind="unbounded", max_complexity=9,
    emit_c=_tri_sum_emit, oracle=_tri_sum_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, m: {"n": 4 + n, "mod": 37 + m})(*_ent(idx, st, 10, 40)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# 2. Pairwise-product-sum mod: sum over i,j of (base + i)*(base + j), reduced. #
# --------------------------------------------------------------------------- #
def _pair_prod_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          int a_{st} = (base_{st} + i_{st}) %% {p['mod']};\n"
         f"          for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"              int bb_{st} = (base_{st} + j_{st}) %% {p['mod']};\n"
         f"              acc_{st} = (acc_{st} + (a_{st} * bb_{st}) %% {p['mod']})"
         f" %% {p['mod']};\n"
         f"          }}\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _pair_prod_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for i in range(p['n']):
        a = (base + i) % p['mod']
        for j in range(p['n']):
            bb = (base + j) % p['mod']
            acc = (acc + (a * bb) % p['mod']) % p['mod']
    return acc


pair_prod_sum_mod = Primitive(
    name="pair_prod_sum_mod", kind="unbounded", max_complexity=9,
    emit_c=_pair_prod_emit, oracle=_pair_prod_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    # mod kept < ~46 so (mod-1)^2 stays well inside 32-bit int (no overflow in a*bb).
    params_for=lambda idx, st: (lambda n, m: {"n": 4 + n, "mod": 17 + m})(*_ent(idx, st, 8, 28)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# 3. Multiplication-table trace mod: trace of the (i*j) table shifted by base. #
# --------------------------------------------------------------------------- #
def _mult_trace_emit(st, iv, ov, p):
    # Walk the full n x n product table; sum only the main diagonal (i == j),
    # each cell being (base + i*j) reduced. A genuine doubly-nested traversal.
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int tr_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"              if (i_{st} == j_{st}) {{\n"
         f"                  int cell_{st} = (base_{st} + i_{st} * j_{st})"
         f" %% {p['mod']};\n"
         f"                  tr_{st} = (tr_{st} + cell_{st}) %% {p['mod']};\n"
         f"              }}\n"
         f"          }}\n"
         f"      }}\n"
         f"      {ov} = tr_{st}; }}\n") % ()
    return ("", b)


def _mult_trace_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    tr = 0
    for i in range(p['n']):
        for j in range(p['n']):
            if i == j:
                cell = (base + i * j) % p['mod']
                tr = (tr + cell) % p['mod']
    return tr


mult_table_trace_mod = Primitive(
    name="mult_table_trace_mod", kind="unbounded", max_complexity=9,
    emit_c=_mult_trace_emit, oracle=_mult_trace_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    # n kept < ~30 so i*j (each index < n) cannot overflow before the reduction.
    params_for=lambda idx, st: (lambda n, m: {"n": 6 + n, "mod": 41 + m})(*_ent(idx, st, 20, 60)),
    cites=("ISO C11 6.8.5", "SEI CERT INT32-C"))


# --------------------------------------------------------------------------- #
# 4. Nested divisibility count: count pairs (i,j) with (base + i*j) %% k == 0. #
# --------------------------------------------------------------------------- #
def _nested_count_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"              int cell_{st} = (base_{st} + i_{st} * j_{st})"
         f" %% {p['mod']};\n"
         f"              if (cell_{st} %% {p['k']} == 0) ++cnt_{st};\n"
         f"          }}\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _nested_count_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 0
    for i in range(p['n']):
        for j in range(p['n']):
            cell = (base + i * j) % p['mod']
            if cell % p['k'] == 0:
                cnt += 1
    return cnt


nested_count_mod = Primitive(
    name="nested_count_mod", kind="unbounded", max_complexity=9,
    emit_c=_nested_count_emit, oracle=_nested_count_oracle,
    out_bound=lambda b, p: p['n'] * p['n'],
    # n kept < ~30 so i*j cannot overflow; cnt <= n*n is the provable cap.
    params_for=lambda idx, st: (lambda n, k, m: {"n": 5 + n, "k": 2 + k, "mod": 41 + m})(
        *_ent(idx, st, 18, 4, 60)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


PRIMS = [tri_sum_mod, pair_prod_sum_mod, mult_table_trace_mod, nested_count_mod]
