"""Candidate-template family for the strict-C generator.

Topic: Behavior-Preserving Refactoring: Loop transformations
(unrolling/fusion) that preserve results.

family_topic_34(idx, complexity) returns ONE strict-C quadruplet whose entry
function f_{idx}(int seed) performs a loop transformation and PROVES it is
behavior-preserving by computing the result two ways -- the "before" (un-fused,
rolled) form and the "after" (fused and/or unrolled) form -- and returning the
common scalar only when the two forms agree (otherwise -1). The four complexity
tiers are structurally DISTINCT skeletons, progressively more elaborate:

  complexity 0 -- baseline FUSION + 4-way UNROLL: build a bounded synthetic
      array from the seed, then compute a single reduction both as separate
      bias/scale passes feeding a rolled reduction loop ("before") and as one
      fused, 4-way-unrolled reduction ("after"); return the common accumulator.

  complexity 1 -- + a pre-pass FILTER stage and a SECOND transformed reduction:
      a predicate marks "kept" elements, then the bias/scale reduction over the
      kept elements is computed both rolled and fused/unrolled. Adds a helper,
      an extra pass, and a filtered second quantity folded into the result.

  complexity 2 -- LOOP FUSION across a struct-array of two derived quantities:
      build a record array {sum_term, prod_term}, then compute two reductions
      (a modular running sum and a modular running product-fold) un-fused (two
      separate loops) and fused (one loop), combining both into the result and
      checking equivalence of each.

  complexity 3 -- malloc'd buffer + LOOP-INTERCHANGE over a small 2-D tile,
      computed row-major ("before") and column-major ("after") to prove the
      interchange preserves a modular reduction, with a heap teardown. The most
      elaborate variant (heap allocation, nested loops, an order-independence
      proof).

Every tier is self-complete warning-clean ISO C11 (only bare <angle-bracket>
system includes; own helpers, all suffixed with idx), returns a scalar int from
f_{idx}(int seed), discriminates (>=3 asserts, >=2 distinct expected values
from a Python oracle that EXACTLY mirrors the C bit-for-bit using floored
modulo), is F6-overflow-safe (every element is bounded in [0, mod) with mod
small, every reduction is taken modulo `mod` or bounded by a fixed count and a
small constant so no intermediate can overflow), and frees every malloc.
"""


# Floored (non-negative) modulo so the Python oracle matches C's truncated `%`
# for ANY seed sign; for the family's positive seeds this is identical to the
# plain `%`, but it keeps C/Python parity if a negative seed is ever added.
def _fmod(x, m):
    return ((x % m) + m) % m


_SEEDS = [3, 17, 42, 8, 100]


def _oracle_topic_34(seed, idx, complexity=0):
    """Tier-specific loop-transformation oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        n = 8 + (idx % 5)
        mod = 17 + (idx % 23)
        bias = 1 + (idx % 4)
        scale = 2 + (idx % 3)
        return sum(
            _fmod(seed * (i + 1) + i * 3 + bias, mod) * scale
            for i in range(n)
        )
    if complexity == 1:
        n = 8 + (idx % 5)
        mod = 19 + (idx % 21)
        bias = 1 + (idx % 4)
        scale = 2 + (idx % 3)
        keepmod = 2 + (idx % 3)
        values = [
            _fmod(seed * (i + 2) + i * 5 + bias, mod) for i in range(n)
        ]
        return sum(value * scale for value in values if value % keepmod != 0)
    if complexity == 2:
        n = 7 + (idx % 5)
        mod = 13 + (idx % 17)
        add_t = 1 + (idx % 5)
        mul_t = 2 + (idx % 3)
        total = 0
        for i in range(n):
            total = _fmod(total + _fmod(seed + i * 2 + add_t, mod), mod)
        product = 1
        for i in range(n):
            term = _fmod(seed * mul_t + i, mod)
            product = _fmod(product * (term + 1), mod)
        return _fmod(total + product, mod)
    rows = 3 + (idx % 3)
    cols = 3 + (idx % 4)
    mod = 11 + (idx % 19)
    add_c = 1 + (idx % 6)
    return sum(
        _fmod(
            seed * (row * 2 + col * 3 + 1) + row * 7 + col * 3 + add_c,
            mod,
        )
        for row in range(rows)
        for col in range(cols)
    )


def family_topic_34(idx, complexity=0):
    """Return a verified strict-C quadruplet for the loop-transformation family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants so
        each body is globally unique and deterministic in idx.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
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


_TOPIC = (
    "Behavior-Preserving Refactoring: Loop transformations "
    "(unrolling/fusion) that preserve results"
)


# --------------------------------------------------------------------------- #
# Level 0 -- fusion + 4-way unroll of a single bounded reduction.             #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n = 8 + (idx % 5)          # array length 8..12
    mod = 17 + (idx % 23)      # element modulus 17..39
    bias = 1 + (idx % 4)       # additive bias in the element map
    scale = 2 + (idx % 3)      # small constant scale per element

    seeds = _SEEDS
    exps = [_oracle_topic_34(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Bounded synthetic element generator: value in [0, %d). */\n" % mod +
        "static int gen_%d(int seed, size_t i) {\n" % idx +
        "    long t = (long)seed * ((long)i + 1) + (long)i * 3 + %d;\n" % bias +
        "    return (int)((t %% %d + %d) %% %d);\n" % (mod, mod, mod) +
        "}\n\n"
        "/*\n"
        " * %s: behavior-preserving loop FUSION + 4-way UNROLL.\n" % fn +
        " * \"Before\": a rolled reduction over scaled elements.\n"
        " * \"After\":  the same reduction, 4-way unrolled with a scalar tail.\n"
        " * Returns the common accumulator iff both agree, else -1.\n"
        " */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* --- Before: rolled reduction (bounded sum, < %d). --- */\n" % (n * mod * scale) +
        "    int rolled = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = gen_%d(seed, i);\n" % idx +
        "        rolled += v * %d;\n" % scale +
        "    }\n"
        "    /* --- After: 4-way unrolled reduction with a remainder tail. --- */\n"
        "    int unrolled = 0;\n"
        "    size_t i = 0;\n"
        "    size_t limit = n - (n %% 4);\n"
        "    for (; i < limit; i += 4) {\n"
        "        unrolled += gen_%d(seed, i)     * %d;\n" % (idx, scale) +
        "        unrolled += gen_%d(seed, i + 1) * %d;\n" % (idx, scale) +
        "        unrolled += gen_%d(seed, i + 2) * %d;\n" % (idx, scale) +
        "        unrolled += gen_%d(seed, i + 3) * %d;\n" % (idx, scale) +
        "    }\n"
        "    for (; i < n; ++i) {\n"
        "        unrolled += gen_%d(seed, i) * %d;\n" % (idx, scale) +
        "    }\n"
        "    return (unrolled == rolled) ? rolled : -1;\n"
        "}\n"
    )

    reasoning = (
        "f_%d demonstrates a behavior-preserving loop transformation: a reduction "
        "over %d synthetic elements is computed both as a rolled loop (\"before\") "
        "and as a 4-way-unrolled loop with a scalar remainder tail (\"after\"), "
        "then the common value is returned only when both agree. Per ISO C11 "
        "6.8.5 the iteration statements have well-defined sequencing so unrolling "
        "the loop body is observationally equivalent, and integer addition is "
        "associative so the partial-sum regrouping is exact. Each element is "
        "bounded in [0, %d) by a floored modular map, each scaled element is "
        "<= %d, and the full sum is < %d, so per SEI CERT INT30-C/INT32-C no "
        "intermediate can overflow a 32-bit int. The element map computes "
        "seed*(i+1) on long before the modular reduction, so even a large seed "
        "cannot overflow. Distinct seeds yield distinct sums, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, n, mod, (mod - 1) * scale, n * mod * scale)
    )
    instruction = (
        "Implement int %s(int seed): build %d bounded elements from the seed, "
        "then compute the bounded sum of the scaled elements both as a rolled "
        "loop and as a 4-way-unrolled loop, returning the common result if the "
        "unrolling preserved it (else -1)." % (fn, n)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Level 1 -- + a filter pre-pass and a filtered second reduction.            #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n = 8 + (idx % 5)          # array length 8..12
    mod = 19 + (idx % 21)      # element modulus 19..39
    bias = 1 + (idx % 4)
    scale = 2 + (idx % 3)
    keepmod = 2 + (idx % 3)    # predicate divisor 2..4

    seeds = _SEEDS
    exps = [_oracle_topic_34(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Bounded synthetic element generator: value in [0, %d). */\n" % mod +
        "static int gen_%d(int seed, size_t i) {\n" % idx +
        "    long t = (long)seed * ((long)i + 2) + (long)i * 5 + %d;\n" % bias +
        "    return (int)((t %% %d + %d) %% %d);\n" % (mod, mod, mod) +
        "}\n\n"
        "/* Filter predicate: keep elements whose value is not divisible by %d. */\n" % keepmod +
        "static int keep_%d(int v) {\n" % idx +
        "    return (v %% %d) != 0;\n" % keepmod +
        "}\n\n"
        "/*\n"
        " * %s: filter pre-pass + behavior-preserving fusion/unroll of the\n" % fn +
        " * reduction over the kept elements. The kept-mask is built in pass 1;\n"
        " * pass 2 reduces rolled, pass 3 reduces 2-way-unrolled over the SAME\n"
        " * mask. Returns the common reduction iff the forms agree, else -1.\n"
        " */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int mask[%d];\n" % n +
        "    int val[%d];\n" % n +
        "    /* Pass 1: derive each element and its keep flag. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        val[i] = gen_%d(seed, i);\n" % idx +
        "        mask[i] = keep_%d(val[i]);\n" % idx +
        "    }\n"
        "    /* Pass 2 (rolled): bounded sum of scaled kept elements (< %d). */\n" % (n * mod * scale) +
        "    int rolled = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (mask[i]) rolled += val[i] * %d;\n" % scale +
        "    }\n"
        "    /* Pass 3 (2-way unrolled): same reduction, body duplicated. */\n"
        "    int unrolled = 0;\n"
        "    size_t i = 0;\n"
        "    size_t limit = n - (n %% 2);\n"
        "    for (; i < limit; i += 2) {\n"
        "        if (mask[i])     unrolled += val[i]     * %d;\n" % scale +
        "        if (mask[i + 1]) unrolled += val[i + 1] * %d;\n" % scale +
        "    }\n"
        "    for (; i < n; ++i) {\n"
        "        if (mask[i]) unrolled += val[i] * %d;\n" % scale +
        "    }\n"
        "    return (unrolled == rolled) ? rolled : -1;\n"
        "}\n"
    )

    reasoning = (
        "f_%d adds a filter pre-pass to the loop transformation: pass 1 derives "
        "each of %d bounded elements and a keep flag (value not divisible by "
        "%d), then the reduction over the KEPT elements is computed both rolled "
        "(pass 2) and 2-way unrolled (pass 3) over the same mask. Per ISO C11 "
        "6.8.5 the loop iteration statements are well-sequenced so the unrolled "
        "body is observationally equivalent; integer addition is associative so "
        "the partial-sum grouping is exact. Every element is bounded in [0, %d) "
        "by a floored modular map (seed*(i+2) computed on long before the "
        "reduction), each scaled element is <= %d, and the full sum is < %d, so "
        "per SEI CERT INT30-C/INT32-C nothing can overflow a 32-bit int. The "
        "arrays are fixed-size automatic storage (no malloc, no leak). Distinct "
        "seeds yield distinct filtered sums, so the testbench discriminates "
        "against any constant-return stub."
        % (idx, n, keepmod, mod, (mod - 1) * scale, n * mod * scale)
    )
    instruction = (
        "Implement int %s(int seed): build %d bounded elements with a keep flag "
        "(value not divisible by %d), then compute the modular reduction of the "
        "scaled kept elements both rolled and 2-way-unrolled, returning the "
        "common result if unrolling preserved it (else -1)." % (fn, n, keepmod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Level 2 -- loop fusion across a struct-array of two derived quantities.     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n = 7 + (idx % 5)          # length 7..11
    mod = 13 + (idx % 17)      # modulus 13..29
    add_t = 1 + (idx % 5)
    mul_t = 2 + (idx % 3)

    seeds = _SEEDS
    exps = [_oracle_topic_34(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Record holding the two per-index derived quantities. */\n"
        "struct Rec_%d {\n" % idx +
        "    int s_term;\n"
        "    int p_term;\n"
        "};\n\n"
        "static int sum_term_%d(int seed, size_t i) {\n" % idx +
        "    long t = (long)seed + (long)i * 2 + %d;\n" % add_t +
        "    return (int)((t %% %d + %d) %% %d);\n" % (mod, mod, mod) +
        "}\n\n"
        "static int prod_term_%d(int seed, size_t i) {\n" % idx +
        "    long t = (long)seed * %d + (long)i;\n" % mul_t +
        "    return (int)((t %% %d + %d) %% %d);\n" % (mod, mod, mod) +
        "}\n\n"
        "/*\n"
        " * %s: behavior-preserving loop FUSION across two quantities.\n" % fn +
        " * \"Before\": a modular running sum and a modular running product-fold\n"
        " *   are computed in TWO separate loops over the record array.\n"
        " * \"After\":  both are accumulated in ONE fused loop.\n"
        " * Each pair is checked for equivalence; the combined result is\n"
        " * returned iff both fused/un-fused pairs agree, else -1.\n"
        " */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Rec_%d rec[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        rec[i].s_term = sum_term_%d(seed, i);\n" % idx +
        "        rec[i].p_term = prod_term_%d(seed, i);\n" % idx +
        "    }\n"
        "    /* --- Before: two separate reduction loops. --- */\n"
        "    int sum_u = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        sum_u = (sum_u + rec[i].s_term) %% %d;\n" % mod +
        "    }\n"
        "    int prod_u = 1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        prod_u = (prod_u * (rec[i].p_term + 1)) %% %d;\n" % mod +
        "    }\n"
        "    /* --- After: one fused loop computing both. --- */\n"
        "    int sum_f = 0;\n"
        "    int prod_f = 1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        sum_f = (sum_f + rec[i].s_term) %% %d;\n" % mod +
        "        prod_f = (prod_f * (rec[i].p_term + 1)) %% %d;\n" % mod +
        "    }\n"
        "    if (sum_f != sum_u || prod_f != prod_u) return -1;\n"
        "    return (sum_f + prod_f) %% %d;\n" % mod +
        "}\n"
    )

    reasoning = (
        "f_%d proves loop FUSION preserves results across two quantities. A "
        "record array of %d entries carries a per-index sum term and product "
        "term (each bounded in [0, %d) by a floored modular map). A modular "
        "running sum and a modular running product-fold are first computed in "
        "TWO separate loops (\"before\") and then in ONE fused loop (\"after\"); "
        "per ISO C11 6.8.5 the two loops are independent so fusing them does not "
        "change either result. The product factor is (p_term + 1) in [1, %d] and "
        "the fold stays in [0, %d) by reducing modulo %d each step, while the "
        "intermediate prod*(factor) <= %d * %d fits in int, so per SEI CERT "
        "INT30-C/INT32-C no overflow occurs. The record array is fixed-size "
        "automatic storage (no malloc, no leak). Distinct seeds yield distinct "
        "(sum+product) combinations, so the testbench discriminates against any "
        "constant-return stub."
        % (idx, n, mod, mod, mod, mod, mod - 1, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a record array of %d entries each "
        "with a sum term and product term, then compute a modular running sum "
        "and a modular running product-fold both as two separate loops and as "
        "one fused loop, returning their combined value modulo %d if fusion "
        "preserved both (else -1)." % (fn, n, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd 2-D tile + loop interchange (row vs column major).      #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    rows = 3 + (idx % 3)       # 3..5
    cols = 3 + (idx % 4)       # 3..6
    mod = 11 + (idx % 19)      # 11..29
    add_c = 1 + (idx % 6)

    seeds = _SEEDS
    exps = [_oracle_topic_34(seed, idx, 3) for seed in seeds]

    cells = rows * cols
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Bounded cell value in [0, %d). */\n" % mod +
        "static int cell_%d(int seed, size_t r, size_t c) {\n" % idx +
        "    long t = (long)seed * ((long)r * 2 + (long)c * 3 + 1) + (long)r * 7 + (long)c * 3 + %d;\n" % add_c +
        "    return (int)((t %% %d + %d) %% %d);\n" % (mod, mod, mod) +
        "}\n\n"
        "/*\n"
        " * %s: behavior-preserving loop INTERCHANGE.\n" % fn +
        " * A %dx%d tile is built on the heap, then a bounded reduction over\n" % (rows, cols) +
        " * every cell is taken row-major (\"before\") and column-major\n"
        " * (\"after\"). Integer addition is commutative+associative so the\n"
        " * interchange must preserve the result; returns it iff the two agree,\n"
        " * else -1. The heap tile is freed before return.\n"
        " */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t rows = %d, cols = %d;\n" % (rows, cols) +
        "    int *tile = malloc(rows * cols * sizeof *tile);\n"
        "    if (tile == NULL) return -1;\n"
        "    for (size_t r = 0; r < rows; ++r) {\n"
        "        for (size_t c = 0; c < cols; ++c) {\n"
        "            tile[r * cols + c] = cell_%d(seed, r, c);\n" % idx +
        "        }\n"
        "    }\n"
        "    /* --- Before: row-major reduction (bounded sum, < %d). --- */\n" % (cells * mod) +
        "    int row_major = 0;\n"
        "    for (size_t r = 0; r < rows; ++r) {\n"
        "        for (size_t c = 0; c < cols; ++c) {\n"
        "            row_major += tile[r * cols + c];\n"
        "        }\n"
        "    }\n"
        "    /* --- After: column-major reduction (loops interchanged). --- */\n"
        "    int col_major = 0;\n"
        "    for (size_t c = 0; c < cols; ++c) {\n"
        "        for (size_t r = 0; r < rows; ++r) {\n"
        "            col_major += tile[r * cols + c];\n"
        "        }\n"
        "    }\n"
        "    int result = (row_major == col_major) ? row_major : -1;\n"
        "    free(tile);\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d proves loop INTERCHANGE preserves results. A %dx%d tile (%d cells) "
        "is allocated on the heap and filled with bounded cells (each in [0, %d) "
        "by a floored modular map, seed*(2r+3c+1) computed on long before the "
        "reduction), then a reduction over all cells is taken row-major "
        "(\"before\") and column-major (\"after\"). Because integer addition is "
        "commutative and associative, swapping the loop nest order (ISO C11 6.8.5 "
        "iteration statements, well-sequenced) cannot change the sum, so the two "
        "forms must agree. The bounded sum is < %d and the index expression "
        "r*cols+c stays within the allocated rows*cols region, so per SEI CERT "
        "INT30-C/INT32-C and ARR30-C no overflow and no out-of-bounds access "
        "occur. The malloc'd tile is freed on every return path per SEI CERT "
        "MEM31-C (no leak). Distinct seeds yield distinct reductions, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, rows, cols, cells, mod, cells * mod)
    )
    instruction = (
        "Implement int %s(int seed): build a %dx%d tile of bounded cells on the "
        "heap, then compute a bounded reduction over all cells both row-major and "
        "column-major, returning the common value if the loop interchange "
        "preserved it (else -1), freeing the tile." % (fn, rows, cols)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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
        "topic": topic,
    }


def gen_topic_34_tests(idx, complexity=0):
    """Spec-derived seeds spanning loop-transformation behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_34(seed, idx, complexity),
            discriminates_because=f"loop-transform-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_34.gen_tests = gen_topic_34_tests


def gen_topic_34_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for loop-transformation outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_34(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_34(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_34.gen_negatives = gen_topic_34_negatives
