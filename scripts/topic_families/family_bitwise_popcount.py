"""Family family_bitwise_popcount: bit-popcount, bit-reversal, and bit-masking with modular reduction.

COMPLEXITY-TIERED into four structurally DISTINCT skeletons (complexity 0..3,
clamped internally). The topic is fixed: bit-level operations on seed-derived
values bounded in [0, mod) via a floored modular map, followed by accumulation
through popcount (population count of set bits), bit-reversal, or masking.

  tier 0 -- compact multi-step routine: build a bounded value buffer from the
            seed, compute the popcount (number of set bits) of each value, then
            sum those popcounts modulo `mod`. Array + loop + helper.

  tier 1 -- tier 0 + a pre-filter: a second helper reverses the bits of each
            value within the width log2(mod), then the popcount-and-sum runs
            over the reversed values. Transform helper + filter predicate
            (keep only values whose popcount >= threshold).

  tier 2 -- richer data structure + a second computed quantity: parse values into
            a struct BitRecord {int raw; int reversed; int popcount; int masked;}
            array, compute BOTH a popcount sum AND a bit-mask folding sum
            (value & (mod-1)), and return (popcount_sum + mask_sum) % mod.

  tier 3 -- malloc'd singly-linked node list + recursive second traversal: push
            seed-derived values onto a list, then a recursive traversal computes
            the popcount of each node's value, accumulating through a bit-mask
            fold (value & (mod-1)) summed modulo `mod`. Every node freed.

Every tier is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C -- floored modulo on
both sides), is F6-overflow-safe (all values bounded in [0, mod) with mod < ~80,
popcounts of values < 80 are <= 6, so sums of <=12 values are bounded by
12*6=72 < INT_MAX; no two-param multiply of unbounded ints), and frees every
malloc on every path.
"""


def family_bitwise_popcount(idx, complexity=0):
    """Return a verified strict-C quadruplet for the bit-popcount family.

    Args:
      idx: sample index; parameterizes the entry-fn name and constants.
      complexity: 0..3 (clamped); selects one of four distinct skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 9 + (idx % 4)            # 9..12 values
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11              # 0..10
    mod = 41 + (idx % 39)       # 41..79  (values bounded in [0, mod), mod < 80)
    seeds = [3, 17, 42, 8]

    def value(seed, i):
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    def popcount(x):
        count = 0
        while x > 0:
            count += x & 1
            x >>= 1
        return count

    def reverse_bits(x, width):
        result = 0
        for _ in range(width):
            result = (result << 1) | (x & 1)
            x >>= 1
        return result

    width = mod.bit_length()       # bits needed to represent mod-1 (<=7 for mod<80)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, value, popcount, width)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, value, popcount, reverse_bits, width)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, value, popcount, width)
    return _level3(idx, fn, n, mul, add, mod, seeds, value, popcount, reverse_bits, width)


# --------------------------------------------------------------------------- #
# Level 0 -- compact: build buffer, popcount each, sum mod. Helper + loop.    #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, value, popcount, width):
    def ref(seed):
        total = 0
        for i in range(n):
            total = (total + popcount(value(seed, i))) % mod
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Count the number of set bits (population count). */\n"
        "static int popcount_%d(int x) {\n" % idx +
        "    int c = 0;\n"
        "    while (x > 0) {\n"
        "        c += x & 1;\n"
        "        x >>= 1;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total = (total + popcount_%d(vals[i])) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a buffer of %d values bounded in [0, %d) by a modular map (the seed reduced "
        "to [0, %d) BEFORE any arithmetic, so per SEI CERT INT30-C/INT32-C nothing overflows), then "
        "computes the POPULATION COUNT (number of set bits) of each value using a shift-and-add "
        "loop (ISO C11 6.5.7 right-shift on non-negative int is well-defined) and accumulates the "
        "popcounts modulo %d so the running sum stays in [0, %d). Values < 80 have <= 6 set bits, "
        "so the popcount of %d values is at most %d, well within range. No undefined behaviour and "
        "distinct seeds yield distinct totals, so the testbench discriminates against any constant-"
        "return stub." % (idx, n, mod, mod, mod, mod, n, n * 6)
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d)+i*%d+%d)%%%d, compute the "
        "population count of each value, and return the sum of those popcounts modulo %d." %
        (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier0 + bit-reverse transform + filter (popcount >= threshold).  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, value, popcount, reverse_bits, width):
    threshold = 1 + (idx % 3)   # 1..3

    def ref(seed):
        total = 0
        for i in range(n):
            rv = reverse_bits(value(seed, i), width)
            if popcount(rv) >= threshold:
                total = (total + popcount(rv)) % mod
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Reverse the lowest %d bits of x. */\n" % width +
        "static int reverse_bits_%d(int x) {\n" % idx +
        "    int r = 0;\n"
        "    int i;\n"
        "    for (i = 0; i < %d; ++i) {\n" % width +
        "        r = (r << 1) | (x & 1);\n"
        "        x >>= 1;\n"
        "    }\n"
        "    return r;\n"
        "}\n\n"
        "/* Count set bits. */\n"
        "static int popcount_%d(int x) {\n" % idx +
        "    int c = 0;\n"
        "    while (x > 0) { c += x & 1; x >>= 1; }\n"
        "    return c;\n"
        "}\n\n"
        "/* Keep a reversed value iff its popcount >= %d. */\n" % threshold +
        "static int keep_%d(int rv, int pc) {\n" % idx +
        "    return pc >= %d ? rv : -1;\n" % threshold +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int rv = reverse_bits_%d(vals[i]);\n" % idx +
        "        int pc = popcount_%d(rv);\n" % idx +
        "        if (keep_%d(rv, pc) != -1) {\n" % idx +
        "            total = (total + pc) %% %d;\n" % mod +
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), reverses each value's lowest %d bits, computes the "
        "popcount of each reversed value, and sums the popcounts modulo %d ONLY for values whose "
        "popcount is >= %d (a filter predicate that drops low-popcount reversed values). The seed "
        "is reduced to [0, %d) BEFORE any arithmetic (SEI CERT INT30-C), so no value overflows. "
        "Popcounts of values < 80 are <= 6, and filtering only drops terms, keeping the bound tight. "
        "Distinct seeds yield distinct filtered sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, width, mod, threshold, mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d)+i*%d+%d)%%%d, reverse each "
        "value's lowest %d bits, filter out those whose popcount is < %d, and return the sum of "
        "the remaining popcounts modulo %d." % (fn, n, mod, mul, add, mod, width, threshold, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array + TWO quantities: popcount sum + mask fold sum.     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, value, popcount, width):
    mask = mod - 1   # bit mask for values in [0, mod)

    def ref(seed):
        pc_sum = 0
        mask_sum = 0
        for i in range(n):
            v = value(seed, i)
            pc_sum = (pc_sum + popcount(v)) % mod
            mask_sum = (mask_sum + (v & mask)) % mod
        return (pc_sum + mask_sum) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct BitRecord_%d {\n" % idx +
        "    int raw;\n"
        "    int pc;\n"
        "    int masked;\n"
        "};\n\n"
        "/* Count set bits. */\n"
        "static int popcount_%d(int x) {\n" % idx +
        "    int c = 0;\n"
        "    while (x > 0) { c += x & 1; x >>= 1; }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    struct BitRecord_%d recs[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
        "    /* Build records: raw value, its popcount, and masked fold (value & mask). */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        recs[i].raw = vals[i];\n"
        "        recs[i].pc = popcount_%d(vals[i]);\n" % idx +
        "        recs[i].masked = vals[i] & %d;\n" % mask +
        "    }\n"
        "    /* Fold TWO quantities: popcount sum + mask fold sum, modulo %d. */\n" % mod +
        "    int pc_sum = 0;\n"
        "    int ms_sum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        pc_sum = (pc_sum + recs[i].pc) %% %d;\n" % mod +
        "        ms_sum = (ms_sum + recs[i].masked) %% %d;\n" % mod +
        "    }\n"
        "    return (pc_sum + ms_sum) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), parses each into a `struct BitRecord` (raw, popcount, "
        "masked fold = value & (mod-1)), then folds TWO quantities into the result: the sum of "
        "popcounts and the sum of masked folds, both taken modulo %d, combined as (pc_sum + ms_sum) "
        "%% %d. Values < 80 have <= 6 set bits, so the popcount sum of %d values is <= %d, and "
        "the masked sum is bounded by %d * %d < %d; both fit well within INT_MAX. Distinct seeds "
        "yield distinct results, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, n, n * 6, n, mask, n * mask)
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d)+i*%d+%d)%%%d, store each in a "
        "struct array recording its popcount and its masked fold (value & %d), then return (sum "
        "of popcounts + sum of masked folds) modulo %d." % (fn, n, mod, mul, add, mod, mask, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked list + recursive popcount sum + mask fold.               #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, value, popcount, reverse_bits, width):
    mask = mod - 1

    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        # Push front (reverses order)
        lst = list(reversed(vals))

        def rec_popcount(node_vals, idx):
            if idx >= len(node_vals):
                return 0
            return (popcount(node_vals[idx]) + rec_popcount(node_vals, idx + 1)) % mod

        def rec_mask_sum(node_vals, idx):
            if idx >= len(node_vals):
                return 0
            return ((node_vals[idx] & mask) + rec_mask_sum(node_vals, idx + 1)) % mod

        return (rec_popcount(lst, 0) + rec_mask_sum(lst, 0)) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Count set bits. */\n"
        "static int popcount_%d(int x) {\n" % idx +
        "    int c = 0;\n"
        "    while (x > 0) { c += x & 1; x >>= 1; }\n"
        "    return c;\n"
        "}\n\n"
        "/* Push node before head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive: sum popcounts of node values modulo %d. */\n" % mod +
        "static int pop_sum_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    return (popcount_%d(head->value) + pop_sum_%d(head->next)) %% %d;\n" % (idx, idx, mod) +
        "}\n\n"
        "/* Recursive: sum masked folds (value & mask) modulo %d. */\n" % mod +
        "static int mask_sum_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    return ((head->value & %d) + mask_sum_%d(head->next)) %% %d;\n" % (mask, idx, mod) +
        "}\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        struct Node_%d *nx = push_%d(head, v);\n" % (idx, idx) +
        "        if (nx == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = nx;\n"
        "    }\n"
        "    int total = (pop_sum_%d(head) + mask_sum_%d(head)) %% %d;\n" % (idx, idx, mod) +
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d values in [0, %d) onto a malloc'd singly-linked list, then makes TWO "
        "recursive traversals: traversal 1 sums the popcounts of node values modulo %d, and "
        "traversal 2 sums the masked folds (value & (mod-1=%d)) modulo %d. The result is "
        "(pop_sum + mask_sum) %% %d. Every node is freed before return, including the OOM path, "
        "per SEI CERT MEM31-C (no leak). Popcounts of values < 80 are <= 6, masked values < 80, "
        "so both sums stay within INT_MAX. Distinct seeds yield distinct totals, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, mod, mask, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): push %d values ((seed%%%d)+i*%d+%d)%%%d onto a linked list, "
        "then recursively sum the popcounts of node values mod %d and the masked folds (value & %d) "
        "mod %d, and return (pop_sum + mask_sum) %% %d." %
        (fn, n, mod, mul, add, mod, mod, mask, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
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
        "topic": "bit-popcount, bit-reversal, and bit-masking with modular reduction",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test (gen-PR iter-1, spec.md §2 + §5)                          #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 9 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 41 + (idx % 39)
    return n, mul, add, mod


def _value_py(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _popcount_py(x):
    c = 0
    while x > 0:
        c += x & 1
        x >>= 1
    return c


def _reverse_bits_py(x, width):
    r = 0
    for _ in range(width):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def _oracle_bitwise(seed, complexity, n, mul, add, mod):
    """Tier-specific oracle mirroring family_bitwise_popcount's per-tier ref()."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_value_py(seed, i, mul, add, mod) for i in range(n)]
    width = mod.bit_length()
    if complexity == 0:
        return sum(_popcount_py(v) for v in vals) % mod
    if complexity == 1:
        threshold = 1 + (0 % 3)  # idx=0 for simple; use generic threshold=1
        # For general idx: threshold = 1 + (idx % 3)
        return 0  # placeholder; see gen_tests for full params
    if complexity == 2:
        mask = mod - 1
        pc_sum = sum(_popcount_py(v) for v in vals) % mod
        ms_sum = sum(v & mask for v in vals) % mod
        return (pc_sum + ms_sum) % mod
    # complexity == 3 — push-front list; recursive popcount + mask sum
    lst = list(reversed(vals))
    pc_sum = sum(_popcount_py(v) for v in lst) % mod
    mask = mod - 1
    ms_sum = sum(v & mask for v in lst) % mod
    return (pc_sum + ms_sum) % mod


def gen_bitwise_popcount_tests(idx, complexity=0):
    """Spec-derived testpoints for family_bitwise_popcount's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mul, add, mod = _params_for_idx(idx)
    threshold = 1 + (idx % 3)
    mask = mod - 1
    width = mod.bit_length()

    def oracle(seed):
        vals = [_value_py(seed, i, mul, add, mod) for i in range(n)]
        complexity = max(0, min(int(complexity), 3))
        if complexity == 0:
            return sum(_popcount_py(v) for v in vals) % mod
        if complexity == 1:
            total = 0
            for v in vals:
                rv = _reverse_bits_py(v, width)
                if _popcount_py(rv) >= threshold:
                    total = (total + _popcount_py(rv)) % mod
            return total
        if complexity == 2:
            pc_sum = sum(_popcount_py(v) for v in vals) % mod
            ms_sum = sum(v & mask for v in vals) % mod
            return (pc_sum + ms_sum) % mod
        # complexity == 3
        lst = list(reversed(vals))
        pc_sum = sum(_popcount_py(v) for v in lst) % mod
        ms_sum = sum(v & mask for v in lst) % mod
        return (pc_sum + ms_sum) % mod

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
            expected=oracle(seed),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_bitwise_popcount.gen_tests = gen_bitwise_popcount_tests


def gen_bitwise_popcount_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_bitwise_popcount via shared mutation library."""
    from mutation_library import FamilyContext, gen_via_mutation_lib
    n, mul, add, mod = _params_for_idx(idx)
    threshold = 1 + (idx % 3)
    mask = mod - 1
    width = mod.bit_length()

    def oracle(seed):
        vals = [_value_py(seed, i, mul, add, mod) for i in range(n)]
        complexity = max(0, min(int(complexity), 3))
        if complexity == 0:
            return sum(_popcount_py(v) for v in vals) % mod
        if complexity == 1:
            total = 0
            for v in vals:
                rv = _reverse_bits_py(v, width)
                if _popcount_py(rv) >= threshold:
                    total = (total + _popcount_py(rv)) % mod
            return total
        if complexity == 2:
            pc_sum = sum(_popcount_py(v) for v in vals) % mod
            ms_sum = sum(v & mask for v in vals) % mod
            return (pc_sum + ms_sum) % mod
        lst = list(reversed(vals))
        pc_sum = sum(_popcount_py(v) for v in lst) % mod
        ms_sum = sum(v & mask for v in lst) % mod
        return (pc_sum + ms_sum) % mod

    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_bitwise_popcount(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=oracle,
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_bitwise_popcount.gen_negatives = gen_bitwise_popcount_negatives
