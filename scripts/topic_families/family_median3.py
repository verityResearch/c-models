"""Family family_median3 -- median of three integers via relational comparison.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier keeps the topic's defining operation -- selecting
the MIDDLE of three integers purely by relational comparison (ISO C11 6.5.8) --
as its core primitive, then builds progressively richer structure around it.

  tier 0 -- compact multi-step routine: derive three working values from the
      three arguments via a bounded modular map, store them in a small stack
      buffer, find the median by relational comparison (a pure-comparison helper),
      and return it. Multi-step (map -> buffer -> select), not a single expression.

  tier 1 -- tier 0 + a pre-processing FILTER/transform stage: build a longer
      window of derived values, then a sliding pass takes the median of each
      consecutive triple via the same comparison helper and accumulates them
      modularly; returns that folded median-of-medians. Adds a second helper and
      an extra traversal absent at tier 0.

  tier 2 -- a richer data structure + a second computed quantity folded into the
      result: parse the values into a `struct Cell {int v; int rank;}` array,
      compute each cell's rank by relational comparison against its neighbours,
      take the windowed median, and fold the median together with a second
      quantity (the count of cells whose rank is the middle rank) modularly.

  tier 3 -- a singly-linked-list / second-pass variant (the most elaborate):
      push derived values onto a malloc'd `struct Node` list, traverse to collect
      them into an array, run the windowed median-of-medians over the array, then
      a recursive second pass folds in the median of the list endpoints; every
      node is freed on every path.

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), returns a scalar int from f_{idx}(int a, int b, int c), discriminates
on its inputs (>=4 asserts, >=2 distinct expected values from a Python oracle that
EXACTLY mirrors the C bit-for-bit), and is F6-overflow-safe: each of the three
arguments is first mapped into [0, mod) with mod < 1000 via a FLOORED modulo
((x % mod) + mod) % mod (identical on the Python and C sides for any sign), so all
downstream arithmetic operates on small bounded values and no intermediate can
overflow even when the forced-edge audit drives the arguments to INT_MAX. malloc
(tier 3) is paired with free on every path.
"""

# Floored, non-negative modulo -- identical on the Python and C sides for ANY
# argument sign (C's `%` is truncated, so the doubled form is required for parity
# and SEI CERT INT30-C correctness on negative inputs).
_MOD_C = "(((%s) %% %d) + %d) %% %d"


def _floor_mod(x, m):
    return ((x % m) + m) % m


def family_median3(idx, complexity=0):
    """Return a verified strict-C quadruplet for the median-of-three family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        each candidate body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct,
        progressively more complex code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    # Bounded modular domain (< 1000) + per-idx structural variation.
    mod = 60 + (idx % 40)          # 60..99
    mul = 1 + (idx % 7)            # 1..7
    add = idx % 13                 # 0..12
    triples = [(3, 17, 42), (8, 1, 5), (100, 100, 7), (-5, -60, -40)]

    if complexity == 0:
        return _level0(idx, fn, mod, mul, add, triples)
    if complexity == 1:
        return _level1(idx, fn, mod, mul, add, triples)
    if complexity == 2:
        return _level2(idx, fn, mod, mul, add, triples)
    return _level3(idx, fn, mod, mul, add, triples)


# --- shared oracle building blocks (mirror the C exactly) -------------------

def _median3(a, b, c):
    """Pure-comparison median of three ints (matches every C median3 helper)."""
    if (a >= b and a <= c) or (a <= b and a >= c):
        return a
    if (b >= a and b <= c) or (b <= a and b >= c):
        return b
    return c


def _derive(arg, mod, mul, add, i):
    """Map argument `arg` (any sign) into a bounded working value in [0, mod)."""
    s = _floor_mod(arg, mod)
    return _floor_mod(s + i * mul + add, mod)


# C snippet shared by every tier: the pure-comparison median-of-three helper.
def _c_median_helper(idx):
    return (
        "/* Median (middle value) of three ints, found purely by relational\n"
        " * comparison (ISO C11 6.5.8) -- no arithmetic on the operands. */\n"
        "static int median3_%d(int x, int y, int z) {\n" % idx +
        "    if ((x >= y && x <= z) || (x <= y && x >= z)) return x;\n"
        "    if ((y >= x && y <= z) || (y <= x && y >= z)) return y;\n"
        "    return z;\n"
        "}\n\n"
    )


def _c_floor_mod(expr, mod):
    """C floored-modulo of `expr` into [0, mod) -- matches _floor_mod exactly."""
    return _MOD_C % (expr, mod, mod, mod)


# --------------------------------------------------------------------------- #
# Level 0 -- compact multi-step: map args -> buffer -> comparison median.      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, mod, mul, add, triples):
    def ref(a, b, c):
        buf = [_derive(a, mod, mul, add, 0),
               _derive(b, mod, mul, add, 1),
               _derive(c, mod, mul, add, 2)]
        return _median3(buf[0], buf[1], buf[2])

    exps = [ref(*t) for t in triples]
    code = (
        "#include <stddef.h>\n\n"
        + _c_median_helper(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    /* Map each argument into [0, %d) so every downstream value is\n" % mod +
        "     * bounded regardless of the argument magnitude (F6-safe). */\n"
        "    int buf[3];\n"
        "    int ba = %s;\n" % _c_floor_mod("a", mod) +
        "    int bb = %s;\n" % _c_floor_mod("b", mod) +
        "    int bc = %s;\n" % _c_floor_mod("c", mod) +
        "    buf[0] = %s;\n" % _c_floor_mod("ba + %d" % (0 * mul + add), mod) +
        "    buf[1] = %s;\n" % _c_floor_mod("bb + %d" % (1 * mul + add), mod) +
        "    buf[2] = %s;\n" % _c_floor_mod("bc + %d" % (2 * mul + add), mod) +
        "    /* Select the median of the three working values by comparison. */\n"
        "    return median3_%d(buf[0], buf[1], buf[2]);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d maps each of the three arguments into [0, %d) with a floored modulo "
        "(((x %% %d) + %d) %% %d) so that, per SEI CERT INT30-C/INT32-C, every working "
        "value is small and bounded no matter how large the argument is -- no signed "
        "overflow is possible even at INT_MAX. It then stores the three derived values "
        "in a stack buffer and selects their median (the middle value) purely by "
        "relational comparison (ISO C11 6.5.8 ordered comparisons) in median3_%d, which "
        "performs no arithmetic on its operands. Distinct argument triples yield distinct "
        "medians, so the testbench discriminates against any constant-return stub." %
        (idx, mod, mod, mod, mod, idx)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): map each argument into [0, %d) via a "
        "floored modulo, then return the median (middle value) of the three derived "
        "values, computed purely by relational comparison." % (fn, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, triples, exps,
                 "median of three integers via relational comparison")


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + sliding-window median-of-medians fold.                   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, mod, mul, add, triples):
    n = 5  # window length -> 3 consecutive triples

    def window(a, b, c):
        # Build a length-5 window of derived values from the three arguments.
        base = [_floor_mod(a, mod), _floor_mod(b, mod), _floor_mod(c, mod)]
        win = []
        for i in range(n):
            src = base[i % 3]
            win.append(_floor_mod(src + i * mul + add, mod))
        return win

    def ref(a, b, c):
        win = window(a, b, c)
        acc = 0
        for i in range(n - 2):
            m = _median3(win[i], win[i + 1], win[i + 2])
            acc = _floor_mod(acc + m, mod)
        return acc

    exps = [ref(*t) for t in triples]
    code = (
        "#include <stddef.h>\n\n"
        + _c_median_helper(idx) +
        "/* Build a length-%d window of bounded working values from the args. */\n" % n +
        "static void fill_window_%d(int a, int b, int c, int *win) {\n" % idx +
        "    int base[3];\n"
        "    base[0] = %s;\n" % _c_floor_mod("a", mod) +
        "    base[1] = %s;\n" % _c_floor_mod("b", mod) +
        "    base[2] = %s;\n" % _c_floor_mod("c", mod) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int src = base[i %% 3];\n"
        "        win[i] = %s;\n" % _c_floor_mod("src + (int)i * %d + %d" % (mul, add), mod) +
        "    }\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int win[%d];\n" % n +
        "    fill_window_%d(a, b, c, win);\n" % idx +
        "    /* Sliding median-of-medians: median of each consecutive triple,\n"
        "     * accumulated modulo %d so the fold stays bounded (F6-safe). */\n" % mod +
        "    int acc = 0;\n"
        "    for (size_t i = 0; i + 2 < %d; ++i) {\n" % n +
        "        int m = median3_%d(win[i], win[i + 1], win[i + 2]);\n" % idx +
        "        acc = %s;\n" % _c_floor_mod("acc + m", mod) +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d first runs a pre-processing stage -- fill_window builds a length-%d window of "
        "values each bounded in [0, %d) by a floored modulo (((x %% %d) + %d) %% %d), so per "
        "SEI CERT INT30-C/INT32-C no value can overflow even when an argument is INT_MAX. A "
        "second pass then slides a width-3 window across it, taking the median of each "
        "consecutive triple purely by relational comparison (ISO C11 6.5.8) in median3_%d, and "
        "accumulates the medians modulo %d so the running total also stays in [0, %d) and cannot "
        "overflow. Distinct argument triples yield distinct folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, mod, mod, mod, idx, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): build a bounded length-%d window from the three "
        "arguments, take the median of each consecutive triple by relational comparison, and "
        "return their sum modulo %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, triples, exps,
                 "median of three integers via relational comparison")


# --------------------------------------------------------------------------- #
# Level 2 -- struct-Cell array + rank + second computed quantity folded in.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, mod, mul, add, triples):
    n = 5

    def cells(a, b, c):
        base = [_floor_mod(a, mod), _floor_mod(b, mod), _floor_mod(c, mod)]
        vals = [_floor_mod(base[i % 3] + i * mul + add, mod) for i in range(n)]
        return vals

    def ref(a, b, c):
        vals = cells(a, b, c)
        # rank[i] = number of cells strictly less than cell i (relational only).
        ranks = []
        for i in range(n):
            r = 0
            for j in range(n):
                if vals[j] < vals[i]:
                    r += 1
            ranks.append(r)
        # Windowed median over the values.
        med = 0
        for i in range(n - 2):
            med = _floor_mod(med + _median3(vals[i], vals[i + 1], vals[i + 2]), mod)
        # Second quantity: count of cells whose rank == middle rank (n-1)//2.
        mid_rank = (n - 1) // 2
        cnt = sum(1 for r in ranks if r == mid_rank)
        return _floor_mod(med + cnt, mod)

    exps = [ref(*t) for t in triples]
    code = (
        "#include <stddef.h>\n\n"
        "struct Cell_%d {\n" % idx +
        "    int v;\n"
        "    int rank;\n"
        "};\n\n"
        + _c_median_helper(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    struct Cell_%d cells[%d];\n" % (idx, n) +
        "    int base[3];\n"
        "    base[0] = %s;\n" % _c_floor_mod("a", mod) +
        "    base[1] = %s;\n" % _c_floor_mod("b", mod) +
        "    base[2] = %s;\n" % _c_floor_mod("c", mod) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int src = base[i %% 3];\n"
        "        cells[i].v = %s;\n" % _c_floor_mod("src + (int)i * %d + %d" % (mul, add), mod) +
        "        cells[i].rank = 0;\n"
        "    }\n"
        "    /* rank[i] = number of cells strictly less than cell i (comparison only). */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        for (size_t j = 0; j < %d; ++j) {\n" % n +
        "            if (cells[j].v < cells[i].v) cells[i].rank += 1;\n"
        "        }\n"
        "    }\n"
        "    /* Windowed median-of-medians over the cell values. */\n"
        "    int med = 0;\n"
        "    for (size_t i = 0; i + 2 < %d; ++i) {\n" % n +
        "        int m = median3_%d(cells[i].v, cells[i + 1].v, cells[i + 2].v);\n" % idx +
        "        med = %s;\n" % _c_floor_mod("med + m", mod) +
        "    }\n"
        "    /* Second quantity: count of cells whose rank is the middle rank. */\n"
        "    int mid_rank = %d;\n" % ((n - 1) // 2) +
        "    int cnt = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        if (cells[i].rank == mid_rank) cnt += 1;\n"
        "    }\n"
        "    return %s;\n" % _c_floor_mod("med + cnt", mod) +
        "}\n"
    )
    reasoning = (
        "f_%d parses the three arguments into a struct Cell array of %d cells, each value bounded "
        "in [0, %d) by a floored modulo (((x %% %d) + %d) %% %d) so per SEI CERT INT30-C/INT32-C no "
        "value overflows even at INT_MAX. It computes each cell's rank -- the number of cells "
        "strictly less than it -- purely by relational comparison (ISO C11 6.5.8), then folds two "
        "quantities into the result: a windowed median-of-medians (median of each consecutive triple "
        "by comparison in median3_%d) and the count of cells whose rank equals the middle rank %d, "
        "combined modulo %d so the result stays in [0, %d). Distinct argument triples yield distinct "
        "results, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, idx, (n - 1) // 2, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): build a struct-array of %d bounded cells, rank each "
        "by relational comparison, then return (windowed median-of-medians + count of middle-ranked "
        "cells) modulo %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, triples, exps,
                 "median of three integers via relational comparison")


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd linked list + array collect + recursive endpoint fold.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, mod, mul, add, triples):
    n = 6

    def derived(a, b, c):
        base = [_floor_mod(a, mod), _floor_mod(b, mod), _floor_mod(c, mod)]
        return [_floor_mod(base[i % 3] + i * mul + add, mod) for i in range(n)]

    def ref(a, b, c):
        vals = derived(a, b, c)
        # List built by push-front -> reverses order (mirrors the C push).
        lst = []
        for v in vals:
            lst.insert(0, v)
        # Windowed median-of-medians over the collected (list-order) array.
        med = 0
        for i in range(len(lst) - 2):
            med = _floor_mod(med + _median3(lst[i], lst[i + 1], lst[i + 2]), mod)
        # Recursive endpoint fold: median of (first, middle, last) of the list.
        first = lst[0]
        last = lst[-1]
        mid = lst[len(lst) // 2]
        endpoint_med = _median3(first, mid, last)
        return _floor_mod(med + endpoint_med, mod)

    exps = [ref(*t) for t in triples]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int v;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _c_median_helper(idx) +
        "/* Allocate a node holding v, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->v = v;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Free the whole list. */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int base[3];\n"
        "    base[0] = %s;\n" % _c_floor_mod("a", mod) +
        "    base[1] = %s;\n" % _c_floor_mod("b", mod) +
        "    base[2] = %s;\n" % _c_floor_mod("c", mod) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int src = base[i %% 3];\n"
        "        int v = %s;\n" % _c_floor_mod("src + (int)i * %d + %d" % (mul, add), mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        head = next;\n"
        "    }\n"
        "    /* Collect list values into an array (list order: most-recent first). */\n"
        "    int vals[%d];\n" % n +
        "    size_t m = 0;\n"
        "    for (struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        vals[m++] = p->v;\n"
        "    }\n"
        "    /* Windowed median-of-medians over the collected array. */\n"
        "    int med = 0;\n"
        "    for (size_t i = 0; i + 2 < m; ++i) {\n"
        "        int mm = median3_%d(vals[i], vals[i + 1], vals[i + 2]);\n" % idx +
        "        med = %s;\n" % _c_floor_mod("med + mm", mod) +
        "    }\n"
        "    /* Second pass: median of the list endpoints (first, middle, last). */\n"
        "    int endpoint_med = median3_%d(vals[0], vals[m / 2], vals[m - 1]);\n" % idx +
        "    int result = %s;\n" % _c_floor_mod("med + endpoint_med", mod) +
        "    free_list_%d(head);\n" % idx +
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives %d values from the three arguments, each bounded in [0, %d) by a floored "
        "modulo (((x %% %d) + %d) %% %d) so per SEI CERT INT30-C/INT32-C no value overflows even at "
        "INT_MAX, and pushes each onto a malloc'd singly-linked list. It collects the node values "
        "into an array, runs a windowed median-of-medians (median of each consecutive triple purely "
        "by relational comparison, ISO C11 6.5.8, in median3_%d) accumulated modulo %d, then a second "
        "pass folds in the median of the list endpoints (first, middle, last). Every node is freed on "
        "every path including the OOM path per SEI CERT MEM31-C, so there is no leak. Distinct "
        "argument triples yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, mod, mod, idx, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): derive %d bounded values from the arguments onto a "
        "linked list, collect them, compute a windowed median-of-medians, then add the median of the "
        "list endpoints (modulo %d)." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, triples, exps,
                 "median of three integers via relational comparison")


# --- shared quadruplet assembly ---------------------------------------------

def _pack(idx, fn, code, reasoning, instruction, triples, exps, topic):
    asserts = "\n".join(
        "    assert(%s(%d, %d, %d) == %d);" % (fn, a, b, c, e)
        for (a, b, c), e in zip(triples, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int a, int b, int c);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (multi-arg; same shape as family_sum_n at 24d6a38). #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    mod = 60 + (idx % 40)
    mul = 1 + (idx % 7)
    add = idx % 13
    return mod, mul, add


def _oracle_median3(a, b, c, complexity, mod, mul, add):
    """Tier-specific oracle mirroring family_median3's per-tier ref(a,b,c).
    Uses the family's own module-level helpers (_floor_mod / _derive /
    _median3) — single SSOT avoids the mirror-drift class entirely for this
    family (unlike clamp/affine which duplicate the helpers internally)."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        buf = [_derive(a, mod, mul, add, 0),
               _derive(b, mod, mul, add, 1),
               _derive(c, mod, mul, add, 2)]
        return _median3(buf[0], buf[1], buf[2])
    if complexity == 1:
        n = 5
        base = [_floor_mod(a, mod), _floor_mod(b, mod), _floor_mod(c, mod)]
        win = [_floor_mod(base[i % 3] + i * mul + add, mod) for i in range(n)]
        acc = 0
        for i in range(n - 2):
            acc = _floor_mod(acc + _median3(win[i], win[i + 1], win[i + 2]), mod)
        return acc
    if complexity == 2:
        n = 5
        base = [_floor_mod(a, mod), _floor_mod(b, mod), _floor_mod(c, mod)]
        vals = [_floor_mod(base[i % 3] + i * mul + add, mod) for i in range(n)]
        ranks = [sum(1 for j in range(n) if vals[j] < vals[i]) for i in range(n)]
        med = 0
        for i in range(n - 2):
            med = _floor_mod(med + _median3(vals[i], vals[i + 1], vals[i + 2]), mod)
        mid_rank = (n - 1) // 2
        cnt = sum(1 for r in ranks if r == mid_rank)
        return _floor_mod(med + cnt, mod)
    # complexity == 3 — push-front list (reverses order)
    n = 6
    base = [_floor_mod(a, mod), _floor_mod(b, mod), _floor_mod(c, mod)]
    vals = [_floor_mod(base[i % 3] + i * mul + add, mod) for i in range(n)]
    lst = list(reversed(vals))
    med = 0
    for i in range(len(lst) - 2):
        med = _floor_mod(med + _median3(lst[i], lst[i + 1], lst[i + 2]), mod)
    endpoint_med = _median3(lst[0], lst[len(lst) // 2], lst[-1])
    return _floor_mod(med + endpoint_med, mod)


def gen_median3_tests(idx, complexity=0):
    """Spec-derived testpoints for family_median3's int f_idx(int a, int b, int c).
    Multi-arg family (3 ints). Each test input is a 3-int list."""
    from sample_test_entry import TestEntry
    mod, mul, add = _params_for_idx(idx)

    tuple_specs = [
        ([0, 0, 0],                  "boundary:all_zero"),
        ([mod - 1, 0, 0],            "boundary:a=mod-1_pre_wraparound"),
        ([0, mod - 1, 0],            "boundary:b=mod-1_pre_wraparound"),
        ([0, 0, mod - 1],            "boundary:c=mod-1_pre_wraparound"),
        ([mod // 2, mod // 2, mod // 2], "interior:all_midpoint"),
        ([-1, -1, -1],               "boundary:all_negative_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=args,
            expected=_oracle_median3(args[0], args[1], args[2], complexity, mod, mul, add),
            discriminates_because=why,
        )
        for args, why in tuple_specs
    ]


family_median3.gen_tests = gen_median3_tests


def gen_median3_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_median3 via shared mutation library.

    Phase 4 multi-arg fan-out (second multi-arg adoption after family_sum_n).
    3-int median-tracking entry; same multi-arg pattern as sum_n.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    mod, mul, add = _params_for_idx(idx)
    sample_inputs = (
        [0, 0, 0],
        [mod - 1, 0, 0],
        [0, mod - 1, 0],
        [0, 0, mod - 1],
        [mod // 2, mod // 2, mod // 2],
        [-1, -1, -1],
    )
    positive_quad = family_median3(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int a, int b, int c)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda args: _oracle_median3(args[0], args[1], args[2],
                                                  complexity, mod, mul, add),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_median3.gen_negatives = gen_median3_negatives
