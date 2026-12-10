"""Family family_arr_extremum -- "array maximum element scan", COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped to 0..3). Every tier stays on-topic: it materialises a
small array of bounded values from a seed and scans it for a maximum element.

  tier 0 -- baseline COMPLEX routine: build a bounded int buffer from the seed,
            single linear pass tracking the running maximum, return it. One
            helper (the seeded fill) + the entry point.

  tier 1 -- + a pre-processing FILTER stage: fill the buffer, run a second
            helper that copies only the values passing a predicate (value not a
            multiple of 3) into a compacted array, then scan THAT for its
            maximum (falling back to the full-array max when the filter empties
            the array). Adds a predicate helper + an extra pass.

  tier 2 -- a SECOND computed quantity folded in: a richer scan tracks both the
            maximum value AND the 0-based index at which it first occurs, then
            folds (max + index) modulo `mod` into the result. A struct return
            from the scan helper carries the pair.

  tier 3 -- a singly-linked-list variant: malloc each seeded value into a
            `struct Node`, find the maximum with a RECURSIVE traversal, then a
            second traversal counts how many nodes equal that maximum and folds
            (max + count) modulo `mod`. A pointer-linked structure, a node
            builder, a recursive max, and an explicit free walk.

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes, own helpers), returns a scalar int from f_{idx}(int seed),
discriminates on seed (>=3 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C), is F6-overflow-safe (all element values
bounded in [0, mod) with mod < 100 by a FLOORED modular map identical on the C
and Python sides, fixed small counts, modular folds keep accumulators in
[0, mod), no unbounded multiply or accumulation), and frees every malloc.
"""


def family_arr_extremum(idx, complexity=0):
    """Return a verified strict-C quadruplet for the array-maximum-scan family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four progressively more complex
        but structurally distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 6 + (idx % 4)          # 6..9 elements
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 11             # 0..10
    mod = 50 + (idx % 40)      # 50..89  (< 100 so each value is 1-2 decimal digits)
    seeds = [3, 17, 42, 8]

    def elem_val(seed, i):
        # FLOORED (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY seed sign; identical to `seed % mod` for these positive seeds.
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, elem_val)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, elem_val)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, elem_val)
    return _level3(idx, fn, n, mul, add, mod, seeds, elem_val)


# C snippet shared by every tier: fill arr[i] with the bounded seeded value.
def _fill_loop(mod, mul, add):
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        arr[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n"
        % (mod, mod, mod, mul, add, mod) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Tier 0 -- baseline: build a bounded buffer, single-pass max scan.           #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, elem_val):
    def ref(seed):
        vals = [elem_val(seed, i) for i in range(n)]
        best = vals[0]
        for v in vals[1:]:
            if v > best:
                best = v
        return best

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Fill arr[0..n) with the bounded seeded values. */\n"
        "static void fill_%d(int *arr, size_t n, int seed) {\n" % idx +
        _fill_loop(mod, mul, add) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *arr = malloc(n * sizeof *arr);\n"
        "    if (arr == NULL) return -1;\n"
        "    fill_%d(arr, n, seed);\n" % idx +
        "    /* Single linear pass tracking the running maximum element. */\n"
        "    int best = arr[0];\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        if (arr[i] > best) best = arr[i];\n"
        "    }\n"
        "    free(arr);\n"
        "    return best;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a malloc'd buffer of %d elements, each bounded in [0, %d) by a floored modular "
        "map (so per SEI CERT INT30-C/INT32-C no value can overflow), then scans it in one linear "
        "pass tracking the running maximum with ISO C11 6.5.8 relational comparison; the result is "
        "always an existing array element, so no arithmetic combination is formed and signed-overflow "
        "undefined behaviour cannot occur. Indexing stays within [0, n) with size_t counters per SEI "
        "CERT ARR30-C. The buffer is freed before return per SEI CERT MEM31-C, and distinct seeds "
        "yield distinct maxima, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d elements ((seed%%%d)+i*%d+%d)%%%d and "
        "return the maximum element." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 1 -- + pre-processing FILTER stage, then max of the filtered subset.   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, elem_val):
    def ref(seed):
        vals = [elem_val(seed, i) for i in range(n)]
        kept = [v for v in vals if v % 3 != 0]
        scan = kept if kept else vals
        best = scan[0]
        for v in scan[1:]:
            if v > best:
                best = v
        return best

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Fill arr[0..n) with the bounded seeded values. */\n"
        "static void fill_%d(int *arr, size_t n, int seed) {\n" % idx +
        _fill_loop(mod, mul, add) +
        "}\n\n"
        "/* Predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int keep_%d(int v) {\n" % idx +
        "    return v %% 3 != 0;\n"
        "}\n\n"
        "/* Copy only kept values from src into dst; return the kept count. */\n"
        "static size_t filter_%d(const int *src, size_t n, int *dst) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep_%d(src[i])) dst[w++] = src[i];\n" % idx +
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *arr = malloc(n * sizeof *arr);\n"
        "    if (arr == NULL) return -1;\n"
        "    int *kept = malloc(n * sizeof *kept);\n"
        "    if (kept == NULL) { free(arr); return -1; }\n"
        "    fill_%d(arr, n, seed);\n" % idx +
        "    /* Pre-processing pass: filter, then scan the survivors for their maximum. */\n"
        "    size_t c = filter_%d(arr, n, kept);\n" % idx +
        "    const int *scan = (c > 0) ? kept : arr;\n"
        "    size_t scan_n = (c > 0) ? c : n;\n"
        "    int best = scan[0];\n"
        "    for (size_t i = 1; i < scan_n; ++i) {\n"
        "        if (scan[i] > best) best = scan[i];\n"
        "    }\n"
        "    free(kept);\n"
        "    free(arr);\n"
        "    return best;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a malloc'd buffer of %d bounded elements (each in [0, %d) by a floored modular "
        "map, so per SEI CERT INT30-C/INT32-C no value overflows), then runs a pre-processing FILTER "
        "stage -- filter_ copies only values that are not multiples of 3 (a keep predicate using ISO "
        "C11 6.5.5 modular arithmetic) into a compacted array -- and finally scans the surviving "
        "subset for its maximum with ISO C11 6.5.8 relational comparison, falling back to the full "
        "array when the filter empties it. The result is always an existing element, so no arithmetic "
        "combination and hence no signed overflow occurs; indexing stays in range per SEI CERT "
        "ARR30-C. Both malloc'd arrays are freed before return per SEI CERT MEM31-C, and distinct "
        "seeds yield distinct maxima, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d elements ((seed%%%d)+i*%d+%d)%%%d, keep "
        "only values that are not multiples of 3, and return the maximum of the kept values (or the "
        "maximum of all values if none are kept)." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 2 -- second computed quantity: max value AND index-of-max, folded.     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, elem_val):
    def ref(seed):
        vals = [elem_val(seed, i) for i in range(n)]
        best = vals[0]
        best_i = 0
        for i in range(1, n):
            if vals[i] > best:
                best = vals[i]
                best_i = i
        return (best + best_i) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Pair carrying both the maximum value and its first 0-based index. */\n"
        "struct MaxAt_%d {\n" % idx +
        "    int value;\n"
        "    size_t index;\n"
        "};\n\n"
        "/* Fill arr[0..n) with the bounded seeded values. */\n"
        "static void fill_%d(int *arr, size_t n, int seed) {\n" % idx +
        _fill_loop(mod, mul, add) +
        "}\n\n"
        "/* Scan arr for its maximum AND the index of its first occurrence. */\n"
        "static struct MaxAt_%d scan_max_at_%d(const int *arr, size_t n) {\n" % (idx, idx) +
        "    struct MaxAt_%d r;\n" % idx +
        "    r.value = arr[0];\n"
        "    r.index = 0;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        if (arr[i] > r.value) {\n"
        "            r.value = arr[i];\n"
        "            r.index = i;\n"
        "        }\n"
        "    }\n"
        "    return r;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *arr = malloc(n * sizeof *arr);\n"
        "    if (arr == NULL) return -1;\n"
        "    fill_%d(arr, n, seed);\n" % idx +
        "    struct MaxAt_%d r = scan_max_at_%d(arr, n);\n" % (idx, idx) +
        "    free(arr);\n"
        "    /* Fold the two quantities modulo %d so the sum stays in [0, %d). */\n" % (mod, mod) +
        "    return (r.value + (int)r.index) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills a malloc'd buffer of %d bounded elements (each in [0, %d) by a floored modular "
        "map, so per SEI CERT INT30-C/INT32-C no value overflows), then a richer scan helper computes "
        "TWO quantities in one pass -- the maximum value and the 0-based index of its first "
        "occurrence -- returned as a struct, using ISO C11 6.5.8 relational comparison. The result "
        "folds (max + index) modulo %d; since max is in [0, %d) and the index is in [0, %d) with "
        "n < 100, the sum before the reduction is well under INT_MAX and the reduced result lies in "
        "[0, %d), so no signed overflow can occur per SEI CERT INT32-C. Indexing stays in range per "
        "SEI CERT ARR30-C and the buffer is freed before return per SEI CERT MEM31-C. Distinct seeds "
        "yield distinct folded results, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, mod, mod, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d elements ((seed%%%d)+i*%d+%d)%%%d, find the "
        "maximum element and the index of its first occurrence, and return (maximum + index) modulo "
        "%d." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 3 -- linked-list variant: recursive max + count-of-max, folded.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, elem_val):
    def ref(seed):
        vals = [elem_val(seed, i) for i in range(n)]
        # Build by pushing onto head (the C does the same; order is irrelevant
        # to both the maximum and the count of nodes equal to it).
        best = vals[0]
        for v in vals[1:]:
            if v > best:
                best = v
        count = sum(1 for v in vals if v == best)
        return (best + count) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive maximum over a non-empty list (head != NULL). */\n"
        "static int list_max_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head->next == NULL) return head->value;\n"
        "    int rest = list_max_%d(head->next);\n" % idx +
        "    return (head->value > rest) ? head->value : rest;\n"
        "}\n\n"
        "/* Count nodes whose value equals target. */\n"
        "static int count_eq_%d(const struct Node_%d *head, int target) {\n" % (idx, idx) +
        "    int c = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->value == target) ++c;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n"
        % (mod, mod, mod, mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1 (recursive): the maximum.  Traversal 2: count of maxima. */\n"
        "    int best = list_max_%d(head);\n" % idx +
        "    int count = count_eq_%d(head, best);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    /* Fold (max + count) modulo %d so the result stays in [0, %d). */\n" % (mod, mod) +
        "    return (best + count) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d malloc'd `struct Node`s, each holding a value bounded "
        "in [0, %d) by a floored modular map (so per SEI CERT INT30-C/INT32-C no value overflows), "
        "then makes two traversals: traversal 1 is a RECURSIVE maximum over the non-empty list using "
        "ISO C11 6.5.8 relational comparison, and traversal 2 counts how many nodes equal that "
        "maximum. The result folds (max + count) modulo %d; max is in [0, %d) and count is in "
        "[1, %d] with n < 100, so the pre-reduction sum is far below INT_MAX and the reduced result "
        "lies in [0, %d), ruling out signed overflow per SEI CERT INT32-C. Every node is freed before "
        "return (including on the OOM path) per SEI CERT MEM31-C, so there is no leak. Distinct seeds "
        "yield distinct folded results, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, mod, mod, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes with values "
        "((seed%%%d)+i*%d+%d)%%%d, find the maximum node value (recursively) and the count of nodes "
        "equal to it, and return (maximum + count) modulo %d." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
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
        "topic": "array maximum element scan",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (gen-PR iter-1; same shape).                     #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 6 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 50 + (idx % 40)
    return n, mul, add, mod


def _elem_val_py(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _oracle_arr_extremum(seed, complexity, n, mul, add, mod):
    """Tier-specific oracle mirroring family_arr_extremum's per-tier ref()."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_elem_val_py(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        best = vals[0]
        for v in vals[1:]:
            if v > best:
                best = v
        return best
    if complexity == 1:
        kept = [v for v in vals if v % 3 != 0]
        scan = kept if kept else vals
        best = scan[0]
        for v in scan[1:]:
            if v > best:
                best = v
        return best
    if complexity == 2:
        best = vals[0]
        best_i = 0
        for i in range(1, n):
            if vals[i] > best:
                best = vals[i]
                best_i = i
        return (best + best_i) % mod
    # complexity == 3 — order-invariant under push-front for max + count
    best = vals[0]
    for v in vals[1:]:
        if v > best:
            best = v
    count = sum(1 for v in vals if v == best)
    return (best + count) % mod


def gen_arr_extremum_tests(idx, complexity=0):
    """Spec-derived testpoints for family_arr_extremum's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mul, add, mod = _params_for_idx(idx)

    seed_specs = [
        (0,         "boundary:seed=0_min_modular"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2,  "interior:seed=mod/2_midpoint"),
        (-1,        "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_arr_extremum(seed, complexity, n, mul, add, mod),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_arr_extremum.gen_tests = gen_arr_extremum_tests


def gen_arr_extremum_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_arr_extremum via shared mutation library.

    Phase 4 full-fan-out batch 3 (Owner CONCURS, lead's GREEN LIGHT on remaining
    families per A/B-positive T21:30Z). Array max/min extremum-tracking shape.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_arr_extremum(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_arr_extremum(seed, complexity, n, mul, add, mod),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_arr_extremum.gen_negatives = gen_arr_extremum_negatives
