"""Strict-C family: Memory Management: Dynamic Allocation (malloc/free).

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier dynamically allocates with malloc and frees on
every path; the topic string is held EXACTLY constant across tiers.

  Level 0 -- baseline: malloc a heap array of `n` ints, fill it with a bounded
    modular pattern, count how many entries are strictly greater than a
    threshold, free the array, return that count. One helper + the entry point;
    a single fill+scan forward pass.

  Level 1 -- + a filter/transform pre/post stage: same heap array, but a second
    malloc'd "kept" record buffer is produced by a filter pass (keep entries whose
    value is not a multiple of 3), then a transform pass sums (value + index)
    over the kept entries. Adds a predicate helper and a second allocated buffer
    with its own free.

  Level 2 -- richer struct array + a second computed quantity: parse the pattern
    into a malloc'd `struct Item {int val; int idx;}` array, insertion-sort it
    ascending by value, then fold TWO quantities into one scalar -- the sum of
    the values at even sorted positions PLUS the original index of the maximum
    -- combined modulo `mod`. A record type, an ordering step,
    and two folded quantities absent below.

  Level 3 -- heap singly-linked list + two traversals + recursion: initialize
    each bounded value in one malloc'd node arena and link it onto a list, traverse once to
    total the values (deriving an integer mean threshold), then a RECURSIVE
    traversal sums every node whose value is at most that threshold. A
    pointer-linked structure, a node arena, and a recursive accumulator.

Every level is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only, own helpers), returns a scalar int from f_{idx}(int seed),
discriminates on seed (>=3 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C, so a constant-return stub fails), is
F6-overflow-safe (all element values bounded in [0, mod) with mod < 1000 and a
small fixed count, no two-param multiply of unbounded values, no unbounded
accumulation -- folds are taken modulo `mod`), and frees every malloc on every
path (no leak the analyzer/ASan can find). Floored modulo is used on BOTH the
Python and C sides so the parity holds for any seed sign.
"""

from functools import lru_cache


def family_topic_01(idx, complexity=0):
    """Return a verified strict-C quadruplet for the dynamic-allocation family.

    Args:
      idx: sample index; parameterizes the entry-fn / helper names and constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex, all on the malloc/free topic.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod)
    return _level3(idx, fn, n, mul, add, mod)


SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed-boundary witnesses discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(dict.fromkeys((-1, 0, 1, 3, 17, 42, *range(2, 256))))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_01(value, idx, tier) for value in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_01(seed, idx, tier)
                != _oracle_topic_01(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_01(value, idx, tier) for value in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 01 cannot find eight signed witnesses")


def _params(idx):
    return 6 + idx % 5, 1 + idx % 7, idx % 11, 23 + idx % 40


def _elem_val(seed, idx, i):
    _n, mul, add, mod = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return (reduced + i * mul + add) % mod


def _oracle_topic_01(seed, idx, complexity=0):
    """Mirror every allocation tier over the full signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, mod = _params(idx)
    values = [_elem_val(seed, idx, i) for i in range(n)]
    if complexity == 0:
        return sum(value > mod // 2 for value in values)
    if complexity == 1:
        return sum(value + i for i, value in enumerate(values) if value % 3)
    if complexity == 2:
        items = sorted(enumerate(values), key=lambda pair: pair[1])
        even_sum = sum(value for _idx, value in items[::2]) % mod
        return (even_sum + items[-1][0]) % mod
    mean = sum(values) // n
    return sum(value for value in values if value <= mean)


# Shared C snippet: write element i = floored((seed%mod)+i*mul+add)%mod into a
# heap int array `arr` (bounded in [0, mod), so it never overflows int).
def _fill_arr_snippet(mod, mul, add):
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        arr[i] = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: malloc array, fill, count > threshold, free, return.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    threshold = mod // 2
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_01(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Count heap-array entries strictly greater than thr. */\n"
        "static int count_gt_%d(const int *a, size_t n, int thr) {\n" % idx +
        "    int c = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] > thr) ++c;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *arr = malloc(n * sizeof *arr);\n"
        "    if (arr == NULL) return -1;\n"
        + _fill_arr_snippet(mod, mul, add) +
        "    int result = count_gt_%d(arr, n, %d);\n" % (idx, threshold) +
        "    free(arr);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d dynamically allocates (malloc) a heap array of %d ints, fills element i with a bounded "
        "modular value ((seed mod %d) + i*%d + %d) mod %d so every value lies in [0, %d) and per SEI "
        "CERT INT30-C/INT32-C no signed overflow can occur, then counts how many entries are strictly "
        "greater than the threshold %d (the count is bounded by %d, also no overflow). Per ISO C11 "
        "7.22.3.4 malloc's result is checked for NULL before any dereference, and per SEI CERT MEM31-C "
        "the single allocation is freed exactly once before return on every path, so there is no leak. "
        "Distinct seeds yield distinct counts, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mul, add, mod, mod, threshold, n)
    )
    instruction = (
        "Implement int %s(int seed): malloc a heap array of %d ints, set element i to "
        "((seed%%%d)+i*%d+%d)%%%d, count how many entries exceed %d, free the array, and return that "
        "count." % (fn, n, mod, mul, add, mod, threshold)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + filter -> transform two-stage pipeline (second heap buffer).   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_01(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int keep_%d(int v) {\n" % idx +
        "    return v %% 3 != 0;\n"
        "}\n\n"
        "struct Kept_%d { int value; int index; };\n\n" % idx +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *arr = malloc(n * sizeof *arr);\n"
        "    if (arr == NULL) return -1;\n"
        + _fill_arr_snippet(mod, mul, add) +
        "    /* Filter stage: copy kept values (and their original index) into a second buffer. */\n"
        "    struct Kept_%d *kept = malloc(sizeof(struct Kept_%d[%d]));\n" % (idx, idx, n) +
        "    if (kept == NULL) { free(arr); return -1; }\n"
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep_%d(arr[i])) { kept[w].value = arr[i]; kept[w].index = (int)i; ++w; }\n" % idx +
        "    }\n"
        "    /* Transform stage: sum (value + original index) over the kept entries. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < w; ++i) {\n"
        "        total += kept[i].value + kept[i].index;\n"
        "    }\n"
        "    free(kept);\n"
        "    free(arr);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d malloc's a heap array of %d ints filled with a bounded modular pattern (each value in "
        "[0, %d), so per SEI CERT INT30-C/INT32-C no value overflows), then runs a two-stage pipeline. "
        "The filter stage copies only the kept values (those not multiples of 3, ISO C11 6.5.5 modular "
        "arithmetic) together with their original index into one SECOND malloc'd record buffer; the transform "
        "stage sums (value + index) over the kept entries. The accumulator is bounded by %d*(%d + %d) "
        "which is far below INT_MAX, so no overflow occurs. Per ISO C11 7.22.3.4 each malloc is "
        "NULL-checked, and per SEI CERT MEM31-C both allocations are freed on every path "
        "(including each early-return OOM path), so there is no leak. Distinct seeds yield distinct "
        "sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, n, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): malloc a heap array of %d ints (element i = ((seed%%%d)+i*%d+%d)"
        "%%%d), filter into a second buffer keeping only entries that are not multiples of 3, then "
        "return the sum of (value + original index) over the kept entries." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array + sort + two folded quantities (modular combine).   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_01(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Item_%d {\n" % idx +
        "    int val;\n"
        "    int idx;\n"
        "};\n\n"
        "/* Ascending insertion sort by value; stable on ties (preserves idx order). */\n"
        "static void sort_items_%d(struct Item_%d *a, size_t n) {\n" % (idx, idx) +
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        struct Item_%d key = a[i];\n" % idx +
        "        size_t j = i;\n"
        "        while (j > 0 && a[j - 1].val > key.val) {\n"
        "            a[j] = a[j - 1];\n"
        "            --j;\n"
        "        }\n"
        "        a[j] = key;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Item_%d *items = malloc(n * sizeof *items);\n" % idx +
        "    if (items == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        items[i].val = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        items[i].idx = (int)i;\n"
        "    }\n"
        "    sort_items_%d(items, n);\n" % idx +
        "    /* Quantity A: sum of values at even sorted positions, mod %d. */\n" % mod +
        "    int qa = 0;\n"
        "    for (size_t pos = 0; pos < n; pos += 2) {\n"
        "        qa = (qa + items[pos].val) %% %d;\n" % mod +
        "    }\n"
        "    /* Quantity B: original index of the max-value item (last after ascending sort). */\n"
        "    int qb = items[n - 1].idx;\n"
        "    int result = (qa + qb) %% %d;\n" % mod +
        "    free(items);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d malloc's a heap array of %d `struct Item {int val; int idx;}` records, each value bounded "
        "in [0, %d) by a modular map (so per SEI CERT INT30-C/INT32-C no value overflows) and tagged "
        "with its original index, then insertion-sorts them ascending by value (ISO C11 6.5.8 ordered "
        "comparisons). It folds TWO quantities into one scalar: quantity A is the running sum of values "
        "at even sorted positions taken modulo %d (so the accumulator stays in [0, %d) and never "
        "overflows), and quantity B is the original index of the maximum-value item; the result is "
        "(A + B) mod %d, which is bounded since A < %d and B < %d. Per ISO C11 7.22.3.4 the malloc "
        "result is NULL-checked, and per SEI CERT MEM31-C the single allocation is freed before return "
        "on every path, so there is no leak. Distinct seeds yield distinct folded results, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): malloc an array of {value,index} records (value of record i = "
        "((seed%%%d)+i*%d+%d)%%%d), sort ascending by value, then return ((sum modulo %d of the values "
        "at even sorted positions) + (original index of the largest value)) modulo %d." %
        (fn, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two traversals + recursive accumulator.       #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_01(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Initialize one arena node holding value, linked before old head. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, struct Node_%d *node, int value) {\n" % (idx, idx, idx, idx) +
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        int v = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        head = push_%d(head, &nodes[i], v);\n" % idx +
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a heap singly-linked list in one malloc'd arena of %d `struct Node`s, each holding a value "
        "bounded in [0, %d) by a modular map (so per SEI CERT INT30-C/INT32-C no value, sum, or "
        "threshold overflows -- the total is at most %d*%d, well under INT_MAX), then makes two "
        "traversals: traversal 1 totals the values (ISO C11 6.5.6 additive ops) to derive the integer "
        "mean threshold, and a RECURSIVE traversal 2 sums every node whose value is at most that "
        "threshold. Per ISO C11 7.22.3.4 the arena malloc is NULL-checked, and per SEI CERT MEM31-C "
        "the arena is freed exactly once before return, "
        "so there is no leak. Distinct seeds yield distinct lists, thresholds, and thus distinct sums, "
        "so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a heap singly-linked list of %d nodes whose i-th value is "
        "((seed%%%d)+i*%d+%d)%%%d, compute the integer mean of the values, then return the sum of all "
        "node values that are at most that mean." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(set(exps)) < 2:
        raise ValueError("topic 01 oracle inputs do not discriminate")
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
        "topic": "Memory Management: Dynamic Allocation (malloc/free)",
    }


def gen_topic_01_tests(idx, complexity=0):
    """Spec-derived allocation seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_01(seed, idx, complexity),
            discriminates_because=f"allocation-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_01.gen_tests = gen_topic_01_tests


def gen_topic_01_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for dynamic-allocation summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_01(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_01(seed, idx, complexity),
            sample_inputs=_seeds_for_idx(idx),
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=_seeds_for_idx(idx),
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_01.gen_negatives = gen_topic_01_negatives
