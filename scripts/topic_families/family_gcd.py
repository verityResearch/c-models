"""Family family_gcd: iterative Euclidean GCD of two non-negative integers,
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

The topic stays EXACTLY "iterative Euclidean greatest common divisor of two
non-negative integers": every tier's load-bearing primitive is the iterative
(while-loop, no recursion) Euclidean GCD `gcd(a, b)` over two non-negative ints,
and the four tiers grow the surrounding composition rather than the primitive:

  tier 0 -- COMPACT MULTI-STEP: build a small array of non-negative values
            bounded in [0, mod), then GCD-FOLD the whole array left-to-right with
            the iterative two-argument Euclidean helper, returning the array GCD.
            (More than a single expression: buffer build + fold loop + helper.)

  tier 1 -- + a PRE-PROCESSING FILTER stage: a second helper keeps only the
            values that are not multiples of a small constant into a compacted
            array, then the SAME iterative GCD folds the filtered array (with a
            sensible empty-filter fallback). Adds a filter pass + extra helper.

  tier 2 -- RICHER DATA STRUCTURE + a SECOND computed quantity: parse the values
            into a `struct Pair {int value; int gcd_so_far;}` array recording the
            running prefix-GCD at each position, then fold a second quantity --
            the max adjacent pairwise GCD -- and combine both scalars (running
            GCD of the whole array, and the largest pairwise GCD) into one result
            via the iterative Euclidean GCD of the two. A record type + two
            distinct GCD-derived quantities folded together.

  tier 3 -- SINGLY-LINKED LIST + two traversals (one recursive): build malloc'd
            `struct Node` values pushed onto a list, traverse once iteratively to
            accumulate the prefix GCD, then a RECURSIVE traversal folds the GCD of
            only the nodes that exceed the list's first-pass GCD; the two results
            are combined with the iterative Euclidean GCD. A pointer-linked
            structure, a node allocator, a recursive accumulator, and a free walk.

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), exposes the entry point `f_{idx}(int seed)` returning a scalar int,
discriminates on seed (>=4 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C bit-for-bit -- a constant-return stub fails),
and is F6-overflow-safe: every value is bounded in [0, mod) with mod < 1000 via a
FLOORED modular map (((s % mod) + mod) % mod) on both the Python and C sides, the
GCD of bounded non-negative values never exceeds the larger operand, and every
malloc is paired with free on every path (no leak). Verified against
admit_c_quad for idx 0,1,2,777 at every complexity level.
"""


def family_gcd(idx, complexity=0):
    """Return a verified strict-C quadruplet for the iterative-Euclidean-GCD family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every emitted body is globally unique.
      complexity: 0..3 (clamped); selects one of four progressively more
        structurally complex code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 5 + (idx % 4)             # 5..8 values
    add = 1 + (idx % 4)          # 1..4   per-index factor offset
    bmod = 11 + (idx % 17)       # 11..27 seed-base modulus
    # Each value is base*(factor) with base in [1, bmod] and factor in
    # [add, add+n-1] (<= 4 + 7 = 11), so every value is bounded by bmod*(add+n-1)
    # <= 27 * 11 = 297 < 1000 -> F6-overflow-safe (per SEI CERT INT32-C/INT30-C).
    # CRUCIALLY the seed-derived `base` is a common factor of EVERY value, so the
    # array GCD scales with `base` and therefore varies across seeds (a
    # constant-return stub cannot match). `bound` is the proven upper bound.
    bound = bmod * (add + n - 1)
    seeds = [3, 17, 42, 8, 100]

    def base_of(seed):
        # Floored (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY seed sign; +1 keeps base in [1, bmod] (never 0, so it is a
        # genuine common factor of every value).
        return ((seed % bmod) + bmod) % bmod + 1

    def val(seed, i):
        # v[i] = base * factor[i]; factor[i] = add + i in [add, add+n-1].
        return base_of(seed) * (add + i)

    if complexity == 0:
        return _level0(idx, fn, n, add, bmod, bound, seeds, val)
    if complexity == 1:
        return _level1(idx, fn, n, add, bmod, bound, seeds, val)
    if complexity == 2:
        return _level2(idx, fn, n, add, bmod, bound, seeds, val)
    return _level3(idx, fn, n, add, bmod, bound, seeds, val)


def _ref_gcd(a, b):
    """Python mirror of the C iterative Euclidean GCD (non-negative inputs)."""
    while b != 0:
        a, b = b, a % b
    return a


# --------------------------------------------------------------------------- #
# Level 0 -- build a bounded array, GCD-fold it with the iterative helper.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, add, bmod, bound, seeds, val):
    def ref(seed):
        g = 0
        for i in range(n):
            g = _ref_gcd(g, val(seed, i))
        return g

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Iterative Euclidean GCD of two non-negative ints (while loop, no recursion). */\n"
        "static int gcd_%d(int a, int b) {\n" % idx +
        "    while (b != 0) {\n"
        "        int r = a %% b;\n"
        "        a = b;\n"
        "        b = r;\n"
        "    }\n"
        "    return a;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int base = ((seed %% %d) + %d) %% %d + 1;\n" % (bmod, bmod, bmod) +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = base * (%d + (int)i);\n" % add +
        "    }\n"
        "    /* GCD-fold the array left-to-right: gcd(0, x) == x seeds the fold. */\n"
        "    int g = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        g = gcd_%d(g, vals[i]);\n" % idx +
        "    }\n"
        "    return g;\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives a seed base in [1, %d] (floored modulo +1) and builds %d non-negative values "
        "v[i] = base*(%d+i); since base divides every value it is a common factor, so the array GCD "
        "scales with the seed and varies across seeds. Each value is bounded by %d*%d = %d < 1000, so "
        "per SEI CERT INT32-C/INT30-C no signed-integer operation can overflow. The array is then "
        "folded with the iterative Euclidean algorithm gcd(a,b): a while loop that repeatedly replaces "
        "(a,b) with (b, a%%b) until b is zero, at which point a holds the GCD (the remainder operator "
        "%% is defined by ISO C11 6.5.5); seeding the fold with 0 uses gcd(0,x)==x. All values are "
        "non-negative so remainders stay non-negative and each loop strictly decreases b (termination). "
        "Distinct seeds yield distinct array GCDs, so the testbench discriminates against any "
        "constant-return stub." % (idx, bmod, n, add, bmod, (add + n - 1), bound)
    )
    instruction = (
        "Implement int %s(int seed): derive base = ((seed%%%d)+1) and build an array of %d "
        "non-negative values v[i] = base*(%d+i), then return the greatest common divisor of all of "
        "them computed with the iterative Euclidean algorithm (a while loop, no recursion)." %
        (fn, bmod, n, add)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + a pre-processing FILTER pass before the GCD fold.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, add, bmod, bound, seeds, val):
    filt = 3 + (idx % 3)         # keep values that are NOT multiples of filt (3..5)

    def ref(seed):
        vals = [val(seed, i) for i in range(n)]
        kept = [v for v in vals if v % filt != 0]
        if not kept:
            # Fallback: GCD-fold the unfiltered array.
            kept = vals
        g = 0
        for v in kept:
            g = _ref_gcd(g, v)
        return g

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Iterative Euclidean GCD of two non-negative ints (while loop, no recursion). */\n"
        "static int gcd_%d(int a, int b) {\n" % idx +
        "    while (b != 0) {\n"
        "        int r = a %% b;\n"
        "        a = b;\n"
        "        b = r;\n"
        "    }\n"
        "    return a;\n"
        "}\n\n"
        "/* Filter pass: copy values that are NOT multiples of %d into out; return count. */\n" % filt +
        "static size_t filter_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% %d != 0) { out[w++] = src[i]; }\n" % filt +
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int base = ((seed %% %d) + %d) %% %d + 1;\n" % (bmod, bmod, bmod) +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = base * (%d + (int)i);\n" % add +
        "    }\n"
        "    /* Pre-processing stage: filter out multiples of %d. */\n" % filt +
        "    int kept[%d];\n" % n +
        "    size_t c = filter_%d(vals, n, kept);\n" % idx +
        "    /* Empty-filter fallback: fold the original array instead. */\n"
        "    const int *src = (c == 0) ? vals : kept;\n"
        "    size_t cnt = (c == 0) ? n : c;\n"
        "    int g = 0;\n"
        "    for (size_t i = 0; i < cnt; ++i) {\n"
        "        g = gcd_%d(g, src[i]);\n" % idx +
        "    }\n"
        "    return g;\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives a seed base in [1, %d] and builds %d values v[i] = base*(%d+i), each bounded by "
        "%d < 1000 (per SEI CERT INT32-C/INT30-C no overflow), then runs a two-stage pipeline. Stage 1 "
        "-- filter -- copies only the values that are not multiples of %d into a compacted array "
        "(ISO C11 6.5.5 remainder), with an empty-filter fallback to the original array. Stage 2 folds "
        "the surviving array with the iterative Euclidean algorithm gcd(a,b): a while loop replacing "
        "(a,b) with (b, a%%b) until b is zero. base divides every survivor so the filtered GCD scales "
        "with the seed; values are non-negative so remainders stay non-negative and the loop terminates. "
        "Distinct seeds yield distinct filtered GCDs, so the testbench discriminates against any "
        "constant-return stub." % (idx, bmod, n, add, bound, filt)
    )
    instruction = (
        "Implement int %s(int seed): derive base = ((seed%%%d)+1) and build an array of %d values "
        "v[i] = base*(%d+i), filter out the values that are multiples of %d, then return the greatest "
        "common divisor of the survivors computed with the iterative Euclidean algorithm (falling back "
        "to the full array if the filter empties it)." % (fn, bmod, n, add, filt)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array prefix-GCD record + a SECOND quantity folded in.     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, add, bmod, bound, seeds, val):
    def ref(seed):
        vals = [val(seed, i) for i in range(n)]
        # Quantity A: running prefix GCD of the whole array.
        prefix = 0
        for v in vals:
            prefix = _ref_gcd(prefix, v)
        # Quantity B: max adjacent pairwise GCD.
        best = 0
        for i in range(n - 1):
            g = _ref_gcd(vals[i], vals[i + 1])
            if g > best:
                best = g
        # Combine the two GCD-derived quantities with the iterative Euclidean GCD.
        return _ref_gcd(prefix, best)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Pair_%d {\n" % idx +
        "    int value;\n"
        "    int gcd_so_far;\n"
        "};\n\n"
        "/* Iterative Euclidean GCD of two non-negative ints (while loop, no recursion). */\n"
        "static int gcd_%d(int a, int b) {\n" % idx +
        "    while (b != 0) {\n"
        "        int r = a %% b;\n"
        "        a = b;\n"
        "        b = r;\n"
        "    }\n"
        "    return a;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int base = ((seed %% %d) + %d) %% %d + 1;\n" % (bmod, bmod, bmod) +
        "    struct Pair_%d recs[%d];\n" % (idx, n) +
        "    /* Build values and record the running prefix GCD at every position. */\n"
        "    int prefix = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = base * (%d + (int)i);\n" % add +
        "        prefix = gcd_%d(prefix, v);\n" % idx +
        "        recs[i].value = v;\n"
        "        recs[i].gcd_so_far = prefix;\n"
        "    }\n"
        "    /* Second quantity: largest GCD among adjacent value pairs. */\n"
        "    int best = 0;\n"
        "    for (size_t i = 0; i + 1 < n; ++i) {\n"
        "        int g = gcd_%d(recs[i].value, recs[i + 1].value);\n" % idx +
        "        if (g > best) { best = g; }\n"
        "    }\n"
        "    /* Fold the two GCD-derived quantities together with the same algorithm. */\n"
        "    return gcd_%d(recs[n - 1].gcd_so_far, best);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d derives a seed base in [1, %d] and builds %d values v[i] = base*(%d+i) (each bounded by "
        "%d < 1000, per SEI CERT INT32-C/INT30-C no overflow) into a `struct Pair` record array that "
        "also stores the running prefix GCD at every position, computed with the iterative Euclidean "
        "algorithm gcd(a,b) (ISO C11 6.5.5 remainder, while loop). It then derives a SECOND quantity -- "
        "the largest GCD among adjacent value pairs -- and combines the two GCD-derived scalars (the "
        "whole-array prefix GCD and the max adjacent pairwise GCD) with the same iterative Euclidean "
        "GCD. base divides every value so both quantities scale with the seed; every GCD output is at "
        "most the larger non-negative operand (< %d) so nothing overflows, and non-negative operands "
        "keep remainders non-negative so every loop terminates. Distinct seeds yield distinct combined "
        "GCDs, so the testbench discriminates against any constant-return stub." %
        (idx, bmod, n, add, bound, bound)
    )
    instruction = (
        "Implement int %s(int seed): derive base = ((seed%%%d)+1) and build %d values "
        "v[i] = base*(%d+i) into a struct array recording each prefix GCD, compute the largest GCD "
        "among adjacent pairs, and return the greatest common divisor (iterative Euclidean) of the "
        "whole-array GCD and that max adjacent pairwise GCD." % (fn, bmod, n, add)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- singly-linked list + iterative pass + recursive second pass.      #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, add, bmod, bound, seeds, val):
    def ref(seed):
        vals = [val(seed, i) for i in range(n)]
        # Build list by pushing onto the head (reverses order); order does not
        # affect the GCD fold, but the C mirrors this push-front for parity.
        lst = []
        for v in vals:
            lst.insert(0, v)
        # Pass 1 (iterative): prefix GCD of the whole list.
        whole = 0
        for v in lst:
            whole = _ref_gcd(whole, v)
        # Pass 2 (recursive in C): GCD-fold only the nodes strictly greater than
        # the whole-list GCD.
        sel = 0
        for v in lst:
            if v > whole:
                sel = _ref_gcd(sel, v)
        # Combine the two GCD-derived quantities with the iterative Euclidean GCD.
        return _ref_gcd(whole, sel)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Iterative Euclidean GCD of two non-negative ints (while loop, no recursion). */\n"
        "static int gcd_%d(int a, int b) {\n" % idx +
        "    while (b != 0) {\n"
        "        int r = a %% b;\n"
        "        a = b;\n"
        "        b = r;\n"
        "    }\n"
        "    return a;\n"
        "}\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Pass 1 (iterative): prefix GCD over the whole list. */\n"
        "static int list_gcd_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int g = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        g = gcd_%d(g, cur->value);\n" % idx +
        "    }\n"
        "    return g;\n"
        "}\n\n"
        "/* Pass 2 (recursive): GCD-fold only nodes whose value exceeds thresh. */\n"
        "static int gcd_above_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = gcd_above_%d(head->next, thresh);\n" % idx +
        "    if (head->value > thresh) return gcd_%d(head->value, rest);\n" % idx +
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int base = ((seed %% %d) + %d) %% %d + 1;\n" % (bmod, bmod, bmod) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = base * (%d + (int)i);\n" % add +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int whole = list_gcd_%d(head);\n" % idx +
        "    int sel = gcd_above_%d(head, whole);\n" % idx +
        "    int result = gcd_%d(whole, sel);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives a seed base in [1, %d] and builds %d values v[i] = base*(%d+i) (each bounded by "
        "%d < 1000, per SEI CERT INT32-C/INT30-C no overflow) into malloc'd `struct Node`s pushed onto "
        "a singly-linked list, then makes two traversals. Pass 1 (iterative) folds the prefix GCD over "
        "the whole list with the iterative Euclidean algorithm gcd(a,b): a while loop replacing (a,b) "
        "with (b, a%%b) until b is zero (ISO C11 6.5.5 remainder). Pass 2 (a recursive traversal) "
        "GCD-folds only the nodes whose value strictly exceeds the whole-list GCD, and the two "
        "GCD-derived quantities are combined with the same iterative Euclidean GCD. base divides every "
        "value so each quantity scales with the seed; every GCD output is < %d so nothing overflows, "
        "non-negative operands keep remainders non-negative, and every loop/recursion terminates (the "
        "list is finite). Every node is freed before return, including on the OOM path, per SEI CERT "
        "MEM31-C (no leak). Distinct seeds yield distinct results, so the testbench discriminates "
        "against any constant-return stub." % (idx, bmod, n, add, bound, bound)
    )
    instruction = (
        "Implement int %s(int seed): derive base = ((seed%%%d)+1) and build a singly-linked list of %d "
        "values v[i] = base*(%d+i), compute the iterative Euclidean GCD of the whole list, then the GCD "
        "of only the nodes whose value exceeds that whole-list GCD, and return the GCD of those two "
        "quantities." % (fn, bmod, n, add)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, seeds, exps, code, reasoning, instruction):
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
        "topic": "iterative Euclidean greatest common divisor of two non-negative integers",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (gen-PR iter-1, same shape as family_clamp /     #
# family_affine / family_digit_sum).                                          #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 5 + (idx % 4)
    add = 1 + (idx % 4)
    bmod = 11 + (idx % 17)
    filt = 3 + (idx % 3)  # L1 filter divisor
    return n, add, bmod, filt


def _base_of_py(seed, bmod):
    return ((seed % bmod) + bmod) % bmod + 1


def _val_py(seed, i, bmod, add):
    return _base_of_py(seed, bmod) * (add + i)


def _oracle_gcd(seed, complexity, n, add, bmod, filt):
    """Tier-specific oracle. Mirrors family_gcd's per-tier ref() exactly.
    _ref_gcd (top-of-file) is the iterative Euclidean GCD; we re-implement it
    locally to keep gen_tests independent of the family file's private names."""
    complexity = max(0, min(int(complexity), 3))

    def ref_gcd(a, b):
        while b != 0:
            a, b = b, a % b
        return a

    vals = [_val_py(seed, i, bmod, add) for i in range(n)]
    if complexity == 0:
        g = 0
        for v in vals:
            g = ref_gcd(g, v)
        return g
    if complexity == 1:
        kept = [v for v in vals if v % filt != 0]
        if not kept:
            kept = vals
        g = 0
        for v in kept:
            g = ref_gcd(g, v)
        return g
    if complexity == 2:
        prefix = 0
        for v in vals:
            prefix = ref_gcd(prefix, v)
        best = 0
        for i in range(n - 1):
            g = ref_gcd(vals[i], vals[i + 1])
            if g > best:
                best = g
        return ref_gcd(prefix, best)
    # complexity == 3 — push-front list; GCD-fold is order-invariant
    whole = 0
    for v in vals:
        whole = ref_gcd(whole, v)
    sel = 0
    for v in vals:
        if v > whole:
            sel = ref_gcd(sel, v)
    return ref_gcd(whole, sel)


def gen_gcd_tests(idx, complexity=0):
    """Spec-derived testpoints for family_gcd's int f_idx(int seed) entry.

    Seed picks exercise the seed→base→value pipeline at modular boundaries:
      seed=0      → base=1 (minimum common factor)
      seed=bmod-1 → base=bmod (max within first wraparound)
      seed=bmod   → base=1 (wraparound, but +1 in base_of distinguishes from 0
                   only via the +1 shift — both yield base=1 here)
      seed=bmod//2 (interior)
      seed=-1     → floored-modulo invariance probe
    """
    from sample_test_entry import TestEntry
    n, add, bmod, filt = _params_for_idx(idx)

    seed_specs = [
        (0,           "boundary:seed=0_min_base"),
        (bmod - 1,    "boundary:seed=bmod-1_max_base"),
        (bmod,        "boundary:seed=bmod_wraparound_floor"),
        (bmod // 2,   "interior:seed=bmod/2_midpoint"),
        (-1,          "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_gcd(seed, complexity, n, add, bmod, filt),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_gcd.gen_tests = gen_gcd_tests


def gen_gcd_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_gcd via shared mutation library.

    Phase 4 fan-out: recursive Euclidean GCD shape. Adds recursive-algorithm
    pattern to the diverse-few set (modulo-and-swap recursion).
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, add, bmod, filt = _params_for_idx(idx)
    sample_inputs = (0, bmod - 1, bmod, bmod // 2, -1)
    positive_quad = family_gcd(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_gcd(seed, complexity, n, add, bmod, filt),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_gcd.gen_negatives = gen_gcd_negatives
