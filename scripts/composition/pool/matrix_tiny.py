"""matrix_tiny pool: tiny NxN integer matrices, built deterministically from the
scalar carry, reduced to a small modular ring entry-by-entry, then folded back to a
single scalar via a structural reduction (trace, anti-diagonal, max row-sum, ...).

Every primitive obeys the composition safety contract:
  * the incoming carry is reduced into a small ring FIRST
    (``v = ((v %% MOD) + MOD) %% MOD`` with MOD < ~1000) before any arithmetic;
  * the matrix is flattened, bounded NxN (N <= 5) and each cell is itself a small
    ring element, so all products are small*small (never unbounded*unbounded);
  * the output is a mod-result / bounded sum in [0, out_bound] where out_bound is a
    small compile-time constant.

The cell-fill rule is shared bit-for-bit between emit_c and the oracle: cell (r,c)
of an NxN matrix is ``cell(r,c) = (base + (r * N + c) * step) %% MOD`` where ``base``
is the reduced carry. Each primitive then reduces the matrix differently.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Mirrors composition.primitives._ent so this module is self-contained.
    """
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# Trace mod: sum of the main-diagonal cells, mod MOD.                          #
# --------------------------------------------------------------------------- #
def _trace_mod_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int r_{st} = 0; r_{st} < {p['n']}; ++r_{st}) {{\n"
         f"          int idx_{st} = r_{st} * {p['n']} + r_{st};\n"
         f"          int cell_{st} = (base_{st} + idx_{st} * {p['step']}) %% {p['mod']};\n"
         f"          acc_{st} = (acc_{st} + cell_{st}) %% {p['mod']};\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _trace_mod_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for r in range(p['n']):
        idx = r * p['n'] + r
        cell = (base + idx * p['step']) % p['mod']
        acc = (acc + cell) % p['mod']
    return acc


trace_mod = Primitive(
    name="matrix_trace_mod", kind="unbounded", max_complexity=5,
    emit_c=_trace_mod_emit, oracle=_trace_mod_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, step, m: {"n": 2 + n, "step": step, "mod": 53 + m})(
        *_ent(idx, st, 4, 7, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Anti-diagonal sum mod: cells (r, N-1-r), mod MOD.                            #
# --------------------------------------------------------------------------- #
def _anti_diag_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int r_{st} = 0; r_{st} < {p['n']}; ++r_{st}) {{\n"
         f"          int c_{st} = {p['n']} - 1 - r_{st};\n"
         f"          int idx_{st} = r_{st} * {p['n']} + c_{st};\n"
         f"          int cell_{st} = (base_{st} + idx_{st} * {p['step']}) %% {p['mod']};\n"
         f"          acc_{st} = (acc_{st} + cell_{st}) %% {p['mod']};\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _anti_diag_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for r in range(p['n']):
        c = p['n'] - 1 - r
        idx = r * p['n'] + c
        cell = (base + idx * p['step']) % p['mod']
        acc = (acc + cell) % p['mod']
    return acc


anti_diag_mod = Primitive(
    name="matrix_anti_diag_mod", kind="unbounded", max_complexity=5,
    emit_c=_anti_diag_emit, oracle=_anti_diag_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, step, m: {"n": 2 + n, "step": step, "mod": 59 + m})(
        *_ent(idx, st, 4, 7, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Max row-sum mod: for each row sum its cells (mod MOD), keep the max.         #
# --------------------------------------------------------------------------- #
def _max_row_sum_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int best_{st} = 0;\n"
         f"      for (int r_{st} = 0; r_{st} < {p['n']}; ++r_{st}) {{\n"
         f"          int rs_{st} = 0;\n"
         f"          for (int c_{st} = 0; c_{st} < {p['n']}; ++c_{st}) {{\n"
         f"              int idx_{st} = r_{st} * {p['n']} + c_{st};\n"
         f"              int cell_{st} = (base_{st} + idx_{st} * {p['step']}) %% {p['mod']};\n"
         f"              rs_{st} = (rs_{st} + cell_{st}) %% {p['mod']};\n"
         f"          }}\n"
         f"          if (rs_{st} > best_{st}) best_{st} = rs_{st};\n"
         f"      }}\n"
         f"      {ov} = best_{st}; }}\n") % ()
    return ("", b)


def _max_row_sum_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    best = 0
    for r in range(p['n']):
        rs = 0
        for c in range(p['n']):
            idx = r * p['n'] + c
            cell = (base + idx * p['step']) % p['mod']
            rs = (rs + cell) % p['mod']
        if rs > best:
            best = rs
    return best


max_row_sum_mod = Primitive(
    name="matrix_max_row_sum_mod", kind="unbounded", max_complexity=7,
    emit_c=_max_row_sum_emit, oracle=_max_row_sum_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, step, m: {"n": 2 + n, "step": step, "mod": 47 + m})(
        *_ent(idx, st, 4, 7, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# Matrix max cell: the single largest reduced cell over the whole flattened    #
# matrix -- a bounded scan, result in [0, MOD-1].                              #
# --------------------------------------------------------------------------- #
def _max_cell_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int best_{st} = 0;\n"
         f"      int total_{st} = {p['n']} * {p['n']};\n"
         f"      for (int k_{st} = 0; k_{st} < total_{st}; ++k_{st}) {{\n"
         f"          int cell_{st} = (base_{st} + k_{st} * {p['step']}) %% {p['mod']};\n"
         f"          if (cell_{st} > best_{st}) best_{st} = cell_{st};\n"
         f"      }}\n"
         f"      {ov} = best_{st}; }}\n") % ()
    return ("", b)


def _max_cell_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    best = 0
    total = p['n'] * p['n']
    for k in range(total):
        cell = (base + k * p['step']) % p['mod']
        if cell > best:
            best = cell
    return best


max_cell_mod = Primitive(
    name="matrix_max_cell_mod", kind="unbounded", max_complexity=5,
    emit_c=_max_cell_emit, oracle=_max_cell_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, step, m: {"n": 2 + n, "step": step, "mod": 61 + m})(
        *_ent(idx, st, 4, 7, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT INT32-C"))


# --------------------------------------------------------------------------- #
# Border sum mod: sum of the outer ring (row 0, row N-1, col 0, col N-1) of    #
# the matrix, mod MOD -- each cell counted once via a boundary test.           #
# --------------------------------------------------------------------------- #
def _border_sum_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int r_{st} = 0; r_{st} < {p['n']}; ++r_{st}) {{\n"
         f"          for (int c_{st} = 0; c_{st} < {p['n']}; ++c_{st}) {{\n"
         f"              if (r_{st} == 0 || r_{st} == {p['n']} - 1 ||\n"
         f"                  c_{st} == 0 || c_{st} == {p['n']} - 1) {{\n"
         f"                  int idx_{st} = r_{st} * {p['n']} + c_{st};\n"
         f"                  int cell_{st} = (base_{st} + idx_{st} * {p['step']}) %% {p['mod']};\n"
         f"                  acc_{st} = (acc_{st} + cell_{st}) %% {p['mod']};\n"
         f"              }}\n"
         f"          }}\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _border_sum_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    n = p['n']
    for r in range(n):
        for c in range(n):
            if r == 0 or r == n - 1 or c == 0 or c == n - 1:
                idx = r * n + c
                cell = (base + idx * p['step']) % p['mod']
                acc = (acc + cell) % p['mod']
    return acc


border_sum_mod = Primitive(
    name="matrix_border_sum_mod", kind="unbounded", max_complexity=7,
    emit_c=_border_sum_emit, oracle=_border_sum_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, step, m: {"n": 2 + n, "step": step, "mod": 43 + m})(
        *_ent(idx, st, 4, 7, 200)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


PRIMS = [trace_mod, anti_diag_mod, max_row_sum_mod, max_cell_mod, border_sum_mod]
