"""Double-pointer (pointer-to-pointer) family, COMPLEXITY-TIERED into four
structurally distinct skeletons (complexity 0..3, clamped internally).

The topic is genuine two-level indirection (`int **` / `Node **`): every tier
threads a pointer-to-pointer somewhere load-bearing (an out-parameter written
through `**`, a row-pointer table, a list head spliced through `Node **`), not
merely as decoration.

  Level 0 -- baseline: build ONE heap `int` buffer, hold its address in an
    `int **` handle, fill it through the handle, and a `sum_through` helper that
    takes the `int **` walks it via double dereference returning a bounded
    modular sum. One helper + the entry point; single forward pass.

  Level 1 -- + a pre/post FILTER stage: after building the buffer through the
    handle, a second helper `compact_ge` takes an `int **` out-parameter and
    writes a freshly-malloc'd compacted buffer (only values >= a threshold)
    through it; the result folds the compacted run. Adds a helper that RETURNS a
    new buffer through a double pointer and an extra traversal.

  Level 2 -- contiguous ROW table exposed through `int **` + a SECOND computed
    quantity: build a row-pointer table over one cell slab, a `select_row` helper writes a chosen
    row pointer through an `int **` out-param, then fold BOTH a per-row max and a
    diagonal sum into one combined scalar. A richer 2D structure and a second
    folded quantity.

  Level 3 -- singly-linked list spliced through `Node **`: parse the seed into
    malloc'd nodes inserted in sorted order using a `Node **` walking pointer
    (the classic "pointer to the link we may rewrite"), then two traversals --
    sum every other node, and via a `Node **` cursor count rewrites -- folded
    modularly. A pointer-linked structure, a double-pointer insert, an explicit
    free walk.

Every level is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int p, int q), discriminates on (p, q) (>=4 asserts, >=2 distinct
expected values from a Python oracle that EXACTLY mirrors the C), is
F6-overflow-safe (both int parameters are reduced by a FLOORED modulo into
[0, mod) with mod < 64 the instant they enter, and every accumulator is taken
modulo `mod`, so even the forced-edge audit's balanced-moderate boundary inputs
stay provably in range), and frees every malloc (no ASan leak).
"""


def family_topic_12(idx, complexity=0):
    """Return a verified strict-C quadruplet for the double-pointer family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


# --- shared helpers (oracle parity) ----------------------------------------- #

def _fmod(x, m):
    """Floored (non-negative) modulo -- mirrors the C ((x % m) + m) % m so the
    Python oracle agrees with C for ANY (even forced-edge) input sign."""
    return ((x % m) + m) % m


_TOPIC = "Pointer Manipulation: Double Pointers (Pointer to Pointer)"

_INPUTS = (
    (3, 5),
    (17, 0),
    (42, 20),
    (8, 9),
    (-2147483648, 2147483647),
    (2147483647, -2147483648),
    (-2147483648, -2147483648),
    (2147483647, 2147483647),
)


def _oracle_topic_12(p, q, idx, complexity=0):
    """Mirror every double-pointer tier for the complete signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    mod = 32 + (idx % 24)
    a = _fmod(p, mod)
    b = _fmod(q, mod)

    if complexity == 2:
        nrows = 3 + (idx % 3)
        rowlen = 3 + (idx % 3)
        mul = 1 + (idx % 5)
        add = idx % 7
        table = [
            [
                (a + r * rowlen * mul + c * mul + add) % mod
                for c in range(rowlen)
            ]
            for r in range(nrows)
        ]
        rowmax_sum = sum(max(row) for row in table if max(row) > b) % mod
        diag = sum(table[d][d] for d in range(min(nrows, rowlen))) % mod
        return (rowmax_sum + diag) % mod

    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    values = [(a + i * mul + add) % mod for i in range(n)]
    if complexity == 0:
        return sum(value for value in values if value > b) % mod
    if complexity == 1:
        threshold = (b % (mod // 4)) + 1
        kept = [value for value in values if value >= threshold]
        return sum(value + i for i, value in enumerate(kept)) % mod

    ordered = sorted(values)
    alternate_sum = sum(ordered[::2]) % mod
    greater_count = sum(value > b for value in ordered)
    return (alternate_sum + greater_count) % mod


# A C snippet shared by every tier: reduce both int params to [0, mod) with a
# floored modulo the instant they enter, so no later op can overflow regardless
# of how extreme the forced-edge audit's inputs are.
def _reduce_params(mod):
    return (
        "    /* Floored-modulo reduce both params into [0, %d) up front so every\n"
        "       later operation is provably in range (F6: even forced-edge boundary\n"
        "       inputs like 46341 collapse to a small value before any arithmetic). */\n"
        "    int a = (int)((((long)p %% %d) + %d) %% %d);\n"
        "    int b = (int)((((long)q %% %d) + %d) %% %d);\n"
        % (mod, mod, mod, mod, mod, mod, mod)
    )


# === complexity 0 : single buffer behind an int **; sum through the handle === #

def _level0(idx, fn):
    n = 5 + (idx % 4)            # 5..8 elements
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11
    mod = 32 + (idx % 24)       # 32..55

    pairs = list(_INPUTS)
    exps = [_oracle_topic_12(p, q, idx, 0) for p, q in pairs]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Sum (modularly) the entries strictly greater than `thr`, walking the\n"
        "   buffer through a pointer-to-pointer (double dereference). */\n"
        + ("static int sum_through_%d(int **handle, int thr) {\n" % idx)
        + "    if (handle == NULL || *handle == NULL) return 0;\n"
        "    unsigned total = 0U;\n"
        + ("    for (size_t i = 0; i < %dU; ++i) {\n" % n)
        + "        int v = (*handle)[i];   /* *handle -> int*, [i] -> int */\n"
        "        unsigned contribution = v > thr ? (unsigned)v : 0U;\n"
        "        total += contribution;\n"
        + ("        if (total >= %dU) total -= %dU;\n" % (mod, mod))
        + "    }\n"
        "    return (int)total;\n"
        "}\n\n"
        + ("int %s(int p, int q) {\n" % fn)
        + ("    int p_rem = p %% %d;\n" % mod)
        + ("    int q_rem = q %% %d;\n" % mod)
        + ("    unsigned a = (unsigned)(p_rem < 0 ? p_rem + %d : p_rem);\n" % mod)
        + ("    int b = q_rem < 0 ? q_rem + %d : q_rem;\n" % mod)
        + ("    int *buf = malloc(sizeof(int[%d]));\n" % n)
        + "    if (buf == NULL) return -1;\n"
        "    /* `handle` is an int ** -- the address of the buffer pointer. */\n"
        "    int **handle = &buf;\n"
        + "    unsigned value_raw = a;\n"
        + ("    value_raw += %dU;\n" % add)
        + ("    if (value_raw >= %dU) value_raw -= %dU;\n" % (mod, mod))
        + ("    for (size_t i = 0; i < %dU; ++i) {\n" % n)
        + "        (*handle)[i] = (int)value_raw;\n"
        + ("        value_raw += %dU;\n" % mul)
        + ("        if (value_raw >= %dU) value_raw -= %dU;\n" % (mod, mod))
        + "    }\n"
        + ("    int result = sum_through_%d(handle, b);\n" % idx)
        + "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d allocates one heap `int` buffer and holds its address in an `int **` handle, so "
        "`*handle` is the buffer pointer and `(*handle)[i]` is the two-level indirection ISO C11 "
        "6.5.3.2 describes for pointer-to-pointer access. Both parameters are reduced by a FLOORED "
        "modulo into [0, %d) the instant they enter (matching the Python oracle for any sign), and "
        "every accumulation is taken modulo %d, so per SEI CERT INT30-C/INT32-C no intermediate can "
        "overflow even for the forced-edge audit's balanced-moderate boundary inputs. The malloc'd "
        "buffer is freed before return per SEI CERT MEM31-C (no leak), and distinct (p, q) yield "
        "distinct modular sums, so the testbench discriminates against any constant-return stub." %
        (idx, mod, mod)
    )
    instruction = (
        "Implement int %s(int p, int q): allocate a heap int buffer of %d elements, hold it through "
        "a pointer-to-pointer (int **) handle, fill element i with ((p mod %d) + i*%d + %d) mod %d, "
        "and return the sum (mod %d) of the entries strictly greater than (q mod %d), summed by "
        "walking the buffer through the handle." % (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _quad(fn, pairs, exps, code, reasoning, instruction, _TOPIC)


# === complexity 1 : + compact_ge writes a NEW buffer through an int ** ======= #

def _level1(idx, fn):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 32 + (idx % 24)

    pairs = list(_INPUTS)
    exps = [_oracle_topic_12(p, q, idx, 1) for p, q in pairs]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Compact: malloc a fresh buffer holding only values >= thr and write it\n"
        "   through the int ** out-parameter; return the compacted length (SIZE_MAX\n"
        "   on OOM). The caller observes the callee's allocation via the double ptr. */\n"
        "static size_t compact_ge_%d(const int *src, size_t n, int thr, int **out) {\n" % idx +
        "    if (out == NULL) return (size_t)-1;\n"
        "    int *dst = malloc((n == 0 ? 1 : n) * sizeof *dst);\n"
        "    if (dst == NULL) { *out = NULL; return (size_t)-1; }\n"
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] >= thr) dst[w++] = src[i];\n"
        "    }\n"
        "    *out = dst;   /* write the new buffer pointer back through int ** */\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int p, int q) {\n" % fn +
        _reduce_params(mod) +
        "    size_t n = %d;\n" % n +
        "    int mod = %d;\n" % mod +
        "    int *buf = malloc(n * sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (a + (int)i * %d + %d) %% mod;\n" % (mul, add) +
        "    }\n"
        "    int thr = (b %% (mod / 4)) + 1;\n"
        "    int *kept = NULL;\n"
        "    size_t c = compact_ge_%d(buf, n, thr, &kept);\n" % idx +
        "    if (c == (size_t)-1 || kept == NULL) { free(kept); free(buf); return -1; }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < c; ++i) {\n"
        "        total = (total + (kept[i] + (int)i)) % mod;\n"
        "    }\n"
        "    free(kept);\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a heap `int` buffer, then runs a two-stage pipeline whose second stage uses a "
        "genuine pointer-to-pointer out-parameter: compact_ge takes an `int **` out, malloc's a fresh "
        "buffer holding only the values >= a threshold, and writes that new buffer pointer back "
        "through the double pointer (`*out = dst`), so the caller observes the callee's allocation -- "
        "the canonical ISO C11 6.5.3.2 double-indirection idiom. Both parameters are reduced by a "
        "FLOORED modulo into [0, %d) on entry and every fold is taken modulo %d, so per SEI CERT "
        "INT30-C/INT32-C nothing overflows even for forced-edge boundary inputs. Both malloc'd buffers "
        "are freed on every path per SEI CERT MEM31-C (no leak), and distinct (p, q) yield distinct "
        "compacted folds, so the testbench discriminates against any constant-return stub." %
        (idx, mod, mod)
    )
    instruction = (
        "Implement int %s(int p, int q): build a heap int buffer of %d elements (element i = "
        "((p mod %d) + i*%d + %d) mod %d), then compact it into a NEW buffer (written back through an "
        "int ** out-parameter) keeping only values >= ((q mod %d) mod (%d/4))+1, and return the sum "
        "(mod %d) of (value + index) over the compacted buffer." %
        (fn, n, mod, mul, add, mod, mod, mod, mod)
    )
    return _quad(fn, pairs, exps, code, reasoning, instruction, _TOPIC)


# === complexity 2 : contiguous row table int ** + second folded quantity === #

def _level2(idx, fn):
    nrows = 3 + (idx % 3)        # 3..5 rows
    rowlen = 3 + (idx % 3)       # 3..5 cols
    mul = 1 + (idx % 5)
    add = idx % 7
    mod = 32 + (idx % 24)

    pairs = list(_INPUTS)
    exps = [_oracle_topic_12(p, q, idx, 2) for p, q in pairs]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Write the chosen row pointer through the int ** out-parameter (genuine\n"
        "   second-level write through a pointer-to-pointer). */\n"
        "static int select_row_%d(int **table, size_t nrows, size_t which, int **out) {\n" % idx +
        "    if (table == NULL || out == NULL || which >= nrows) return -1;\n"
        "    *out = table[which];\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int p, int q) {\n" % fn +
        _reduce_params(mod) +
        "    size_t nrows = %d;\n" % nrows +
        "    size_t rowlen = %d;\n" % rowlen +
        "    int mod = %d;\n" % mod +
        "    int **table = malloc(nrows * sizeof *table);\n"
        "    if (table == NULL) return -1;\n"
        "    int *cells = malloc(nrows * rowlen * sizeof *cells);\n"
        "    if (cells == NULL) { free(table); return -1; }\n"
        "    for (size_t r = 0; r < nrows; ++r) {\n"
        "        table[r] = cells + r * rowlen;\n"
        "        for (size_t c = 0; c < rowlen; ++c) {\n"
        "            table[r][c] = (a + (int)r * (int)rowlen * %d + (int)c * %d + %d) %% mod;\n" % (mul, mul, add) +
        "        }\n"
        "    }\n"
        "    /* Quantity 1: sum (mod) of per-row maxima for rows whose max > b. */\n"
        "    int rowmax_sum = 0;\n"
        "    for (size_t r = 0; r < nrows; ++r) {\n"
        "        int *row = NULL;\n"
        "        if (select_row_%d(table, nrows, r, &row) != 0 || row == NULL) continue;\n" % idx +
        "        int m = row[0];\n"
        "        for (size_t c = 1; c < rowlen; ++c) {\n"
        "            if (row[c] > m) m = row[c];\n"
        "        }\n"
        "        if (m > b) rowmax_sum = (rowmax_sum + m) %% mod;\n"
        "    }\n"
        "    /* Quantity 2: diagonal sum (cells r == c within bounds). */\n"
        "    int diag = 0;\n"
        "    size_t k = (nrows < rowlen) ? nrows : rowlen;\n"
        "    for (size_t d = 0; d < k; ++d) {\n"
        "        int *row = NULL;\n"
        "        if (select_row_%d(table, nrows, d, &row) != 0 || row == NULL) continue;\n" % idx +
        "        diag = (diag + row[d]) % mod;\n"
        "    }\n"
        "    int result = (rowmax_sum + diag) % mod;\n"
        "    free(cells);\n"
        "    free(table);\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a contiguous %dx%d row table exposed as an `int **` (one dereference yields an `int *` row, a "
        "second yields an `int` -- the ISO C11 6.5.3.2 two-level indirection), with a select_row helper "
        "that writes a chosen row pointer through an `int **` out-parameter. It folds TWO quantities "
        "into the result: a modular sum of the per-row maxima of rows whose max exceeds b, plus a "
        "modular diagonal sum. Both parameters are reduced by a FLOORED modulo into [0, %d) on entry "
        "and every accumulation is taken modulo %d, so per SEI CERT INT30-C/INT32-C nothing overflows "
        "even for forced-edge boundary inputs (the cell index arithmetic uses only the small bounded "
        "row/col indices and compile-time constants). One contiguous cell slab replaces one allocation "
        "per row while the row-pointer table preserves load-bearing `int **` access. The slab and table "
        "are freed (including on the OOM path) per SEI CERT MEM31-C, and distinct (p, q) yield distinct combined folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, nrows, rowlen, mod, mod)
    )
    instruction = (
        "Implement int %s(int p, int q): build a contiguous %dx%d integer row table held through a "
        "pointer-to-pointer (int **), where cell (r,c) = ((p mod %d) + r*%d*%d + c*%d + %d) mod %d, "
        "then return (mod %d) the sum of per-row maxima (only rows whose max exceeds (q mod %d)) plus "
        "the diagonal sum." % (fn, nrows, rowlen, mod, rowlen, mul, mul, add, mod, mod, mod)
    )
    return _quad(fn, pairs, exps, code, reasoning, instruction, _TOPIC)


# === complexity 3 : linked list spliced through Node ** + two traversals ===== #

def _level3(idx, fn):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 32 + (idx % 24)

    pairs = list(_INPUTS)
    exps = [_oracle_topic_12(p, q, idx, 3) for p, q in pairs]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "/* Sorted insert using a Node ** walking pointer -- `link` points at the\n"
        "   pointer we may rewrite (head, or some node's next), so the same code\n"
        "   inserts at the head and in the middle without a special case. Returns 0\n"
        "   on success, -1 on OOM (no node leaked: nothing was linked). */\n"
        "static int insert_sorted_%d(Node_%d **link, int v) {\n" % (idx, idx) +
        "    while (*link != NULL && (*link)->val < v) {\n"
        "        link = &(*link)->next;   /* advance the pointer-to-pointer */\n"
        "    }\n"
        "    Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return -1;\n"
        "    node->val = v;\n"
        "    node->next = *link;   /* splice in front of the link target */\n"
        "    *link = node;         /* rewrite the link THROUGH the double pointer */\n"
        "    return 0;\n"
        "}\n\n"
        "static void free_list_%d(Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int p, int q) {\n" % fn +
        _reduce_params(mod) +
        "    size_t n = %d;\n" % n +
        "    int mod = %d;\n" % mod +
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = (a + (int)i * %d + %d) %% mod;\n" % (mul, add) +
        "        if (insert_sorted_%d(&head, v) != 0) {\n" % idx +
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    /* Traversal 1: sum every other node (0,2,4,...) modularly. */\n"
        "    int acc = 0;\n"
        "    size_t k = 0;\n"
        "    for (Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (k %% 2 == 0) acc = (acc + cur->val) %% mod;\n"
        "        ++k;\n"
        "    }\n"
        "    /* Traversal 2 (via a Node ** cursor): count nodes with val > b. */\n"
        "    int gt = 0;\n"
        "    for (Node_%d **cur = &head; *cur != NULL; cur = &(*cur)->next) {\n" % idx +
        "        if ((*cur)->val > b) ++gt;\n"
        "    }\n"
        "    int result = (acc + gt) %% mod;\n"
        "    free_list_%d(head);\n" % idx +
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a sorted singly-linked list by inserting each value through a `Node **` walking "
        "pointer -- `link` points AT the pointer that must be rewritten (the head, or some node's "
        "`next`), the classic pointer-to-pointer insert that unifies head and mid-list insertion "
        "without a special case (ISO C11 6.5.3.2 indirection). Two traversals fold the result: one "
        "sums every other node modularly, and a second walks a `Node **` cursor counting nodes whose "
        "value exceeds b. Both parameters are reduced by a FLOORED modulo into [0, %d) on entry and "
        "every accumulation is taken modulo %d, so per SEI CERT INT30-C/INT32-C nothing overflows even "
        "for forced-edge boundary inputs. Every node is freed on every path (including OOM) per SEI "
        "CERT MEM31-C (no leak), and distinct (p, q) yield distinct folds, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, mod)
    )
    instruction = (
        "Implement int %s(int p, int q): insert %d values (value i = ((p mod %d) + i*%d + %d) mod %d) "
        "into a sorted singly-linked list using a Node ** walking pointer, then return (mod %d) the "
        "sum of every other node (indices 0,2,4,...) plus the count of nodes greater than (q mod %d)." %
        (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _quad(fn, pairs, exps, code, reasoning, instruction, _TOPIC)


# --- shared quadruplet assembly --------------------------------------------- #

def _quad(fn, pairs, exps, code, reasoning, instruction, topic):
    asserts = "\n".join(
        "    assert(%s(%d, %d) == %d);" % (fn, p, q, e)
        for (p, q), e in zip(pairs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int p, int q);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_12_tests(idx, complexity=0):
    """Spec-derived ordinary and signed-int boundary parameter pairs."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=pair,
            expected=_oracle_topic_12(pair[0], pair[1], idx, complexity),
            discriminates_because=f"double-pointer-params:{pair[0]}:{pair[1]}",
        )
        for pair in _INPUTS
    ]


family_topic_12.gen_tests = gen_topic_12_tests


def gen_topic_12_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for double-pointer outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_INPUTS)
    positive_quad = family_topic_12(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int p, int q)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda pair: _oracle_topic_12(
                pair[0], pair[1], idx, complexity,
            ),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_12.gen_negatives = gen_topic_12_negatives
