"""Strict-C candidate family: Pointer Manipulation -- Multi-dimensional Arrays and Pointers.

family_topic_11(idx, complexity=0) returns ONE deterministic 5-key quadruplet
{instruction, reasoning, code, testbench, topic} that the real admission gate
(admit_c_quad) ADMITS, COMPLEXITY-TIERED into four structurally distinct
skeletons (complexity 0..3, clamped internally).

The topic is exercised genuinely at every tier: f_{idx}(int seed) builds one or
more 2-D matrices of `int` from the seed and walks them through a
pointer-to-array (`int (*m)[C]`, the canonical multi-dimensional-array /
pointer idiom of ISO C11 6.5.6) -- `m[i]` selects a row and decays to
`const int *`, `m[i][j]` designates an element via pointer arithmetic. The four
tiers differ in CODE SKELETON, not just constants:

  Level 0 -- baseline: fill a fixed R-by-C matrix from the seed, walk it once
    with a row-pointer helper that returns a per-row modular reduction, and fold
    the row results into a single bounded scalar. One helper + the entry point.

  Level 1 -- + a transpose pre-pass: build the R-by-C matrix, transpose it into a
    C-by-R matrix through pointer-to-array writes, then reduce BOTH orientations
    with position-weighted folds (rows in the original, columns via transpose)
    and combine. Adds a second matrix object and a load-bearing traversal stage.

  Level 2 -- richer derived structure: alongside the matrix, compute a per-row
    "signature" array (a struct {sum, hi} per row via a row-pointer walk), then a
    second computed quantity (the max row-sum AND the count of rows whose hi is
    even) folded together into the result. A record array + two folded quantities.

  Level 3 -- heap matrix + second pass: malloc a single contiguous R-by-C block,
    view it through a `int (*g)[C]` pointer-to-array, fill it, run a first pass to
    derive a per-matrix threshold, then a SECOND pass that modularly accumulates
    only the elements at or below that threshold. Every malloc is freed on every
    path (OOM included). The most elaborate skeleton.

Every level: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit), and F6-overflow-safe -- every matrix element is
bounded in [0, mod) with mod < 1000 via a floored modular map, and every
modular folds stay bounded; the level-3 mean total is independently bounded by
the fixed matrix size. No unbounded sums. malloc (level 3) is freed on every path.
"""


_SEEDS = (-2147483648, -1, 0, 3, 17, 42, 100, 2147483647)


def _params(idx):
    return (
        3 + (idx % 3),
        3 + ((idx // 3) % 3),
        1 + (idx % 7),
        idx % 11,
        40 + (idx % 30),
    )


def _elem_topic_11(seed, i, j, idx):
    _rows, cols, mul, add, mod = _params(idx)
    base = ((seed % mod) + mod) % mod
    return (base + (i * cols + j) * mul + add) % mod


def _oracle_topic_11(seed, idx, complexity=0):
    """Mirror all matrix-pointer tiers over the complete signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    rows, cols, _mul, _add, mod = _params(idx)
    matrix = [
        [_elem_topic_11(seed, i, j, idx) for j in range(cols)]
        for i in range(rows)
    ]
    if complexity == 0:
        return sum(sum(row) % mod for row in matrix) % mod
    if complexity == 1:
        row_fold = sum(
            (i + 1) * (sum(row) % mod) for i, row in enumerate(matrix)
        ) % mod
        col_fold = sum(
            (j + 1) * (sum(matrix[i][j] for i in range(rows)) % mod)
            for j in range(cols)
        ) % mod
        return (row_fold + col_fold) % mod
    if complexity == 2:
        signatures = [(sum(row) % mod, max(row)) for row in matrix]
        return (
            max(row_sum for row_sum, _hi in signatures)
            + sum(hi % 2 == 0 for _row_sum, hi in signatures)
        ) % mod
    flat = [value for row in matrix for value in row]
    threshold = sum(flat) // len(flat)
    return sum(value for value in flat if value <= threshold) % mod


def family_topic_11(idx, complexity=0):
    """Return a verified strict-C quadruplet for the multi-dim pointer family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Matrix shape and the bounded modular map. Vary by idx so bodies differ
    # globally, but keep R/C small and mod < 1000 so every fold stays in range.
    rows, cols, mul, add, mod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, rows, cols, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, rows, cols, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, rows, cols, mul, add, mod)
    return _level3(idx, fn, rows, cols, mul, add, mod)


def _emit_fill_matrix(rows, cols, mul, add, mod, dest):
    """Shared C snippet: fill dest[i][j] (a `int (*)[cols]` view) from seed.

    `dest` is the lvalue expression for the pointer-to-array (e.g. "mat" or "g").
    Element (i,j) = (((seed % mod) + mod) % mod + (i*cols + j)*mul + add) % mod,
    all in [0, mod). Uses a row pointer to write across each row.
    """
    return (
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        int *row = %s[i];\n" % dest +
        "        for (size_t j = 0; j < %d; ++j) {\n" % cols +
        "            row[j] = (base + (int)(i * %d + j) * %d + %d) %% %d;\n" % (cols, mul, add, mod) +
        "        }\n"
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: fill matrix, per-row modular reduction, fold rows.      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, rows, cols, mul, add, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_11(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Modular sum of one row, walked through a const int * row pointer. */\n"
        "static int row_reduce_%d(const int *row, size_t cols) {\n" % idx +
        "    int acc = 0;\n"
        "    for (size_t j = 0; j < cols; ++j) {\n"
        "        acc = (acc + row[j]) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int mat[%d][%d];\n" % (rows, cols) +
        _emit_fill_matrix(rows, cols, mul, add, mod, "mat") +
        "    /* Walk the matrix via a pointer-to-array; fold the per-row reductions. */\n"
        "    int (*m)[%d] = mat;\n" % cols +
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        int r = row_reduce_%d(m[i], %d);\n" % (idx, cols) +
        "        acc = (acc + r) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a %d-by-%d `int` matrix from the seed, every element bounded in [0, %d) by a floored "
        "modular map, then walks it through a pointer-to-array `int (*m)[%d]`: `m[i]` selects row i and "
        "decays to a `const int *` (ISO C11 6.5.6 additive operators on pointers into array objects, the "
        "multi-dimensional subscripting model), which a helper reduces modulo %d. The per-row reductions are "
        "folded under `%% %d`, so every intermediate stays in [0, %d) and per SEI CERT INT30-C/INT32-C no "
        "signed overflow can occur; accesses stay within the %d-column rows so no out-of-bounds pointer is "
        "formed (SEI CERT ARR30-C). Distinct seeds yield distinct folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, rows, cols, mod, cols, mod, mod, mod, cols)
    )
    instruction = (
        "Implement int %s(int seed): fill a %d-by-%d int matrix where element (i,j) = "
        "((seed%%%d)+(i*%d+j)*%d+%d)%%%d, then walk it via a pointer-to-array and return the sum modulo %d of "
        "the per-row modular reductions." % (fn, rows, cols, mod, cols, mul, add, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + transpose pre-pass: reduce both orientations, combine.         #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, rows, cols, mul, add, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_11(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Modular sum of one row, walked through a const int * row pointer. */\n"
        "static int row_reduce_%d(const int *row, size_t cols) {\n" % idx +
        "    int acc = 0;\n"
        "    for (size_t j = 0; j < cols; ++j) {\n"
        "        acc = (acc + row[j]) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "/* Position-weighted row reductions make row order load-bearing. */\n"
        "static int fold_rows_%d(int (*m)[%d], size_t r, size_t k) {\n" % (idx, rows) +
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < r; ++i) {\n"
        "        int row_sum = row_reduce_%d(m[i], k);\n" % idx +
        "        acc = (acc + (int)(i + 1U) * row_sum) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int mat[%d][%d];\n" % (rows, cols) +
        _emit_fill_matrix(rows, cols, mul, add, mod, "mat") +
        "    /* Pre-pass: transpose mat (R-by-C) into tr (C-by-R) via pointer-to-array writes. */\n"
        "    int tr[%d][%d];\n" % (cols, rows) +
        "    int (*ms)[%d] = mat;\n" % cols +
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        for (size_t j = 0; j < %d; ++j) {\n" % cols +
        "            tr[j][i] = ms[i][j];\n"
        "        }\n"
        "    }\n"
        "    /* Position-weighted row fold, then weighted column fold via transpose. */\n"
        "    int (*mr)[%d] = mat;\n" % cols +
        "    int row_fold = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        int row_sum = row_reduce_%d(mr[i], %d);\n" % (idx, cols) +
        "        row_fold = (row_fold + (int)(i + 1U) * row_sum) %% %d;\n" % mod +
        "    }\n"
        "    int (*mt)[%d] = tr;\n" % rows +
        "    int col_fold = fold_rows_%d(mt, %d, %d);\n" % (idx, cols, rows) +
        "    return (row_fold + col_fold) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills a %d-by-%d `int` matrix (every element in [0, %d) by a floored modular map) and views it "
        "through a pointer-to-array `int (*)[%d]` (ISO C11 6.5.6). A pre-pass TRANSPOSES it into a "
        "%d-by-%d matrix tr via pointer-to-array indexed writes (tr[j][i] = mat[i][j]), then two distinct "
        "traversals run: a position-weighted row fold of the original and a position-weighted row fold of "
        "the transpose (the original's column fold). Weighting makes orientation and transpose placement "
        "load-bearing. Each fold reduces modulo %d; before reduction each weighted term is below 6*%d, so per "
        "SEI CERT INT30-C/INT32-C no signed overflow can occur. All subscripts stay "
        "within their array bounds (SEI CERT ARR30-C). Distinct seeds yield distinct combined folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, rows, cols, mod, cols, cols, rows, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): fill a %d-by-%d int matrix where element (i,j) = "
        "((seed%%%d)+(i*%d+j)*%d+%d)%%%d, transpose it, then return modulo %d the sum of the original's per-row "
        "position-weighted modular reductions plus the transpose's position-weighted reductions." %
        (fn, rows, cols, mod, cols, mul, add, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- per-row signature struct array + two folded quantities.          #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, rows, cols, mul, add, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_11(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct RowSig_%d {\n" % idx +
        "    int sum;\n"
        "    int hi;\n"
        "};\n\n"
        "/* Build a row's signature {modular sum, max element} from a row pointer. */\n"
        "static struct RowSig_%d row_sig_%d(const int *row, size_t cols) {\n" % (idx, idx) +
        "    struct RowSig_%d s;\n" % idx +
        "    s.sum = 0;\n"
        "    s.hi = 0;\n"
        "    for (size_t j = 0; j < cols; ++j) {\n"
        "        s.sum = (s.sum + row[j]) %% %d;\n" % mod +
        "        if (row[j] > s.hi) { s.hi = row[j]; }\n"
        "    }\n"
        "    return s;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int mat[%d][%d];\n" % (rows, cols) +
        _emit_fill_matrix(rows, cols, mul, add, mod, "mat") +
        "    /* Compute a per-row signature record via pointer-to-array row walks. */\n"
        "    int (*m)[%d] = mat;\n" % cols +
        "    struct RowSig_%d sigs[%d];\n" % (idx, rows) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        sigs[i] = row_sig_%d(m[i], %d);\n" % (idx, cols) +
        "    }\n"
        "    /* Quantity A: max per-row modular sum.  Quantity B: rows with even hi. */\n"
        "    int max_sum = 0;\n"
        "    int even_hi = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        if (sigs[i].sum > max_sum) { max_sum = sigs[i].sum; }\n"
        "        if (sigs[i].hi %% 2 == 0) { ++even_hi; }\n"
        "    }\n"
        "    return (max_sum + even_hi) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills a %d-by-%d `int` matrix (every element in [0, %d) by a floored modular map) and walks it "
        "through a pointer-to-array `int (*m)[%d]` (ISO C11 6.5.6). For each row it builds a signature "
        "record `struct RowSig {int sum; int hi;}` -- a modular row sum (in [0, %d)) and the row maximum (an "
        "existing element, so in [0, %d)) -- then folds TWO derived quantities: the maximum per-row modular "
        "sum and the count of rows whose maximum is even. Their sum is reduced under `%% %d`, so every "
        "intermediate stays bounded and per SEI CERT INT30-C/INT32-C no signed overflow can occur; all "
        "subscripts stay in bounds (SEI CERT ARR30-C). Distinct seeds yield distinct results, so the "
        "testbench discriminates against any constant-return stub." % (idx, rows, cols, mod, cols, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): fill a %d-by-%d int matrix where element (i,j) = "
        "((seed%%%d)+(i*%d+j)*%d+%d)%%%d, compute per-row {modular sum, max} signatures, then return modulo %d "
        "the maximum row sum plus the count of rows whose max element is even." %
        (fn, rows, cols, mod, cols, mul, add, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap matrix (int (*)[C]) + threshold first pass + second pass.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, rows, cols, mul, add, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_11(seed, idx, 3) for seed in seeds]
    n = rows * cols
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    /* Heap-allocate a contiguous R-by-C block, viewed as pointer-to-array. */\n"
        "    int (*g)[%d] = malloc(%d * sizeof *g);\n" % (cols, rows) +
        "    if (g == NULL) { return -1; }\n"
        + _emit_fill_matrix(rows, cols, mul, add, mod, "g") +
        "    /* First pass: integer mean over all elements (every element in [0, %d)). */\n" % mod +
        "    long total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        const int *row = g[i];\n"
        "        for (size_t j = 0; j < %d; ++j) {\n" % cols +
        "            total += row[j];\n"
        "        }\n"
        "    }\n"
        "    int thresh = (int)(total / %d);\n" % n +
        "    /* Second pass: modularly accumulate only elements at or below the threshold. */\n"
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % rows +
        "        const int *row = g[i];\n"
        "        for (size_t j = 0; j < %d; ++j) {\n" % cols +
        "            if (row[j] <= thresh) { acc = (acc + row[j]) %% %d; }\n" % mod +
        "        }\n"
        "    }\n"
        "    free(g);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d malloc's a single contiguous %d-by-%d `int` block and views it through a pointer-to-array "
        "`int (*g)[%d]` (ISO C11 6.5.6 multi-dimensional pointer arithmetic): `g[i]` selects row i and decays "
        "to an `int *`. Every element is bounded in [0, %d) by a floored modular map. A first pass totals all "
        "%d elements in a `long` accumulator -- bounded by %d * %d which is far below LONG_MAX, so per SEI "
        "CERT INT30-C/INT32-C no overflow occurs -- to derive an integer-mean threshold; a SECOND pass "
        "modularly accumulates only elements at or below it, keeping the result in [0, %d). The single malloc "
        "is freed on every path (the OOM path returns before any further allocation) per SEI CERT MEM31-C, so "
        "no leak; all subscripts stay in bounds (SEI CERT ARR30-C). Distinct seeds yield distinct thresholds "
        "and accumulations, so the testbench discriminates against any constant-return stub." %
        (idx, rows, cols, cols, mod, n, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): heap-allocate a %d-by-%d int matrix where element (i,j) = "
        "((seed%%%d)+(i*%d+j)*%d+%d)%%%d, viewed as a pointer-to-array, compute the integer mean of all "
        "elements, then return modulo %d the sum of all elements at or below that mean. Free the matrix." %
        (fn, rows, cols, mod, cols, mul, add, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _pack(fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "Pointer Manipulation: Multi-dimensional Arrays and Pointers",
    }


def gen_topic_11_tests(idx, complexity=0):
    """Spec-derived ordinary and signed-int boundary seed probes."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_11(seed, idx, complexity),
            discriminates_because=f"matrix-pointer-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_11.gen_tests = gen_topic_11_tests


def gen_topic_11_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for matrix-pointer outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_11(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_11(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_11.gen_negatives = gen_topic_11_negatives
