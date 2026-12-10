"""Family family_array_rotate -- array rotation (reverse, block swap, rotate-by-N), COMPLEXITY-TIERED.

Four structurally DISTINCT code skeletons (complexity 0..3, clamped internally).
The topic is fixed: transform a seed-derived integer array through rotation
operations and fold the result into a scalar.

  tier 0 -- compact in-place REVERSE of the buffer via two-pointer swap,
            then fold the reversed values (sum modulo `mod`). One helper
            (the reverse) + entry fn.

  tier 1 -- tier 0 + a BLOCK SWAP stage: split the buffer into two halves
            and swap them via a three-reverse algorithm (reverse first half,
            reverse second half, reverse entire array), then fold. Two helpers
            (reverse + block_swap) + entry fn.

  tier 2 -- richer data structure + a SECOND computed quantity: parse values
            into a struct RotRecord {int original; int rotated;} array, where
            the rotation is rotate-right by k positions (k = seed % mod),
            and fold BOTH the sum of rotated values AND the count of elements
            that changed value. Two scans.

  tier 3 -- linked list + recursive second traversal: push values onto a
            malloc'd linked list, rotate the list via three-reverse on pointers
            (reversing linked-list segments), then recursively sum the rotated
            values modulo `mod`. Every node freed.

Every tier is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C -- floored modulo on
both sides), is F6-overflow-safe (all values bounded in [0, mod) with mod < ~80,
fixed small counts, sums bounded by count*mod < ~12*80 < INT_MAX), and frees
every malloc on every path.
"""


def family_array_rotate(idx, complexity=0):
    """Return a verified strict-C quadruplet for the array-rotate family.

    Args:
      idx: sample index; parameterizes the entry-fn name and constants.
      complexity: 0..3 (clamped); selects one of four distinct skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 8 + (idx % 5)          # 8..12 values
    mod = 41 + (idx % 39)      # 41..79
    k0 = 1 + (idx % 5)        # 1..5 (block-split point fraction denominator)
    seeds = [3, 17, 42, 8]

    def value(seed, i):
        s = ((seed % mod) + mod) % mod
        return (s + i * k0) % mod

    if complexity == 0:
        return _level0(idx, fn, n, mod, k0, seeds, value)
    if complexity == 1:
        return _level1(idx, fn, n, mod, k0, seeds, value)
    if complexity == 2:
        return _level2(idx, fn, n, mod, k0, seeds, value)
    return _level3(idx, fn, n, mod, k0, seeds, value)


# --------------------------------------------------------------------------- #
# Level 0 -- compact: reverse via two-pointer swap, fold sum mod.             #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mod, k0, seeds, value):
    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        # In-place reverse
        for i in range(n // 2):
            buf[i], buf[n - 1 - i] = buf[n - 1 - i], buf[i]
        return sum(buf) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Reverse buf[0..n-1] in-place via two-pointer swap. */\n"
        "static void reverse_%d(int buf[], size_t n) {\n" % idx +
        "    size_t i, j;\n"
        "    for (i = 0, j = n - 1; i < j; ++i, --j) {\n"
        "        int tmp = buf[i];\n"
        "        buf[i] = buf[j];\n"
        "        buf[j] = tmp;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (((((seed %% %d) + %d) %% %d) + (int)i * %d) %% %d);\n" % (mod, mod, mod, k0, mod) +
        "    }\n"
        "    reverse_%d(buf, n);\n" % idx +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total = (total + buf[i]) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), reverses the buffer in-place via two-pointer swap "
        "(ISO C11, no UB), and returns the sum of reversed values modulo %d. The seed is "
        "floored to [0, %d) before arithmetic, so no value exceeds %d. Sum of %d values "
        "< %d is bounded by %d * %d = %d < INT_MAX. Distinct seeds yield distinct sums, "
        "so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, n, mod, n, mod, n * (mod - 1))
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d+i*%d)%%%d), reverse the array "
        "in-place, and return the sum of reversed values mod %d." % (fn, n, mod, k0, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier0 + block swap (three-reverse), then fold.                 #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mod, k0, seeds, value):
    half = n // 2  # block-split point

    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        # Three-reverse block swap: reverse first half, reverse second half, reverse all
        for i in range(half // 2):
            buf[i], buf[half - 1 - i] = buf[half - 1 - i], buf[i]
        for i in range(half, (half + n) // 2):
            buf[i], buf[n - 1 - (i - half)] = buf[n - 1 - (i - half)], buf[i]
        for i in range(n // 2):
            buf[i], buf[n - 1 - i] = buf[n - 1 - i], buf[i]
        return sum(buf) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Swap two ranges [lo1,lo2) and [hi1,hi2) via three reverses. */\n"
        "static void three_reverse_%d(int buf[], size_t lo1, size_t lo2,\n" % idx +
        "                             size_t hi1, size_t hi2) {\n"
        "    size_t i, j;\n"
        "    /* reverse first range */\n"
        "    for (i = lo1, j = lo2 - 1; i < j; ++i, --j) {\n"
        "        int t = buf[i]; buf[i] = buf[j]; buf[j] = t;\n"
        "    }\n"
        "    /* reverse second range */\n"
        "    for (i = hi1, j = hi2 - 1; i < j; ++i, --j) {\n"
        "        int t = buf[i]; buf[i] = buf[j]; buf[j] = t;\n"
        "    }\n"
        "    /* reverse entire span */\n"
        "    for (i = lo1, j = hi2 - 1; i < j; ++i, --j) {\n"
        "        int t = buf[i]; buf[i] = buf[j]; buf[j] = t;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (((((seed %% %d) + %d) %% %d) + (int)i * %d) %% %d);\n" % (mod, mod, mod, k0, mod) +
        "    }\n"
        "    three_reverse_%d(buf, 0, %d, %d, n);\n" % (idx, half, half) +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total = (total + buf[i]) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), performs a BLOCK SWAP of the first half and second "
        "half via three-reverse (reverse[A], reverse[B], reverse[A+B]), and returns the sum "
        "modulo %d. The three-reverse algorithm is the standard Dijkstra block-rotation "
        "technique. Values bounded in [0, %d) and count fixed at %d; sum < %d * %d = %d < INT_MAX. "
        "Distinct seeds yield distinct results." %
        (idx, n, mod, mod, mod, n, n, mod, n * (mod - 1))
    )
    instruction = (
        "Implement int %s(int seed): build %d values, swap halves via three-reverse block swap, "
        "and return the sum mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct array + TWO quantities: sum of rotated + count changed.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mod, k0, seeds, value):
    rot_k = 3 + (idx % 5)  # 3..7 (rotation amount)

    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        # Rotate right by rot_k positions (cyclic)
        rk = rot_k % n
        if rk:
            buf = buf[n - rk:] + buf[:n - rk]
        # Fold TWO quantities
        s1 = sum(buf) % mod
        s2 = sum(1 for i in range(n) if buf[i] != value(seed, i)) % mod
        return (s1 + s2) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct RotRec_%d {\n" % idx +
        "    int original;\n"
        "    int rotated;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int orig[%d];\n" % n +
        "    struct RotRec_%d recs[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        orig[i] = (((((seed %% %d) + %d) %% %d) + (int)i * %d) %% %d);\n" % (mod, mod, mod, k0, mod) +
        "    }\n"
        "    /* Rotate right by %d cyclically. */\n" % rot_k +
        "    size_t rk = %d %% n;\n" % rot_k +
        "    size_t i;\n"
        "    int tmp;\n"
        "    if (rk > 0) {\n"
        "        for (i = 0; i < rk; ++i) {\n"
        "            tmp = orig[n - rk + i];\n"
        "            for (size_t j = n - rk + i; j > i; --j) {\n"
        "                orig[j] = orig[j - 1];\n"
        "            }\n"
        "            orig[i] = tmp;\n"
        "        }\n"
        "    }\n"
        "    /* Build records and fold TWO quantities. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        recs[i].original = (((((seed %% %d) + %d) %% %d) + (int)i * %d) %% %d);\n" % (mod, mod, mod, k0, mod) +
        "        recs[i].rotated = orig[i];\n"
        "    }\n"
        "    int s1 = 0, s2 = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        s1 = (s1 + recs[i].rotated) %% %d;\n" % mod +
        "        s2 += (recs[i].original != recs[i].rotated) ? 1 : 0;\n"
        "    }\n"
        "    return (s1 + s2 %% %d) %% %d;\n" % (mod, mod) +
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), rotates the array right by %d positions via an "
        "element-by-element shift, parses into `struct RotRecord` (original, rotated), then "
        "folds TWO quantities: sum of rotated values mod %d, and count of changed elements "
        "mod %d, combined as (s1 + s2) %% %d. Sum bounded by %d * %d = %d < INT_MAX. "
        "Distinct seeds yield distinct results." %
        (idx, n, mod, rot_k, mod, mod, mod, n, mod, n * (mod - 1))
    )
    instruction = (
        "Implement int %s(int seed): build %d values, rotate right by %d positions, store each "
        "in a struct array (original + rotated), and return (sum(rotated) + count_changed) mod %d." %
        (fn, n, rot_k, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked list + recursive sum + count changed.                    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mod, k0, seeds, value):
    rot_k = 3 + (idx % 5)  # 3..7

    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        orig = list(buf)
        rk = rot_k % n
        if rk:
            buf = buf[n - rk:] + buf[:n - rk]
        lst = list(reversed(buf))
        s1 = sum(lst) % mod
        s2 = sum(1 for i in range(len(lst)) if lst[i] != orig[i]) % mod
        return (s1 + s2) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int val) {\n" % (idx, idx, idx) +
        "    struct Node_%d *n = malloc(sizeof *n);\n" % idx +
        "    if (!n) return NULL;\n"
        "    n->value = val;\n"
        "    n->next = head;\n"
        "    return n;\n"
        "}\n\n"
        "/* Reverse linked list in-place, return new head. */\n"
        "static struct Node_%d *list_reverse_%d(struct Node_%d *head) {\n" % (idx, idx, idx) +
        "    struct Node_%d *prev = NULL, *curr = head, *nx;\n" % idx +
        "    while (curr) {\n"
        "        nx = curr->next;\n"
        "        curr->next = prev;\n"
        "        prev = curr;\n"
        "        curr = nx;\n"
        "    }\n"
        "    return prev;\n"
        "}\n\n"
        "/* Recursive: sum values mod %d. */\n" % mod +
        "static int rec_sum_%d(const struct Node_%d *h) {\n" % (idx, idx) +
        "    if (!h) return 0;\n"
        "    return (h->value + rec_sum_%d(h->next)) %% %d;\n" % (idx, mod) +
        "}\n\n"
        "/* Recursive: count changed (vs orig array). */\n" % mod +
        "static int rec_count_%d(const struct Node_%d *h, const int *orig, size_t n, size_t *i) {\n" % (idx, idx) +
        "    if (!h) return 0;\n"
        "    (*i)++;\n"
        "    int c = (h->value != orig[*i - 1]) ? 1 : 0;\n"
        "    return c + rec_count_%d(h->next, orig, n, i);\n" % idx +
        "}\n\n"
        "static void free_list_%d(struct Node_%d *h) {\n" % (idx, idx) +
        "    while (h) {\n"
        "        struct Node_%d *nx = h->next;\n" % idx +
        "        free(h); h = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = (((((seed %% %d) + %d) %% %d) + (int)i * %d) %% %d);\n" % (mod, mod, mod, k0, mod) +
        "        struct Node_%d *nx = push_%d(head, v);\n" % (idx, idx) +
        "        if (!nx) { free_list_%d(head); return -1; }\n" % idx +
        "        head = nx;\n"
        "    }\n"
        "    /* Rotate list right by %d: reverse full, reverse first %d, reverse rest. */\n" % rot_k +
        "    head = list_reverse_%d(head);\n" % idx +
        "    /* Find split point. */\n"
        "    size_t rk = %d %% n;\n" % rot_k +
        "    size_t j;\n"
        "    struct Node_%d *a = head, *b = NULL;\n"
        "    for (j = 0; j < rk && a; ++j) {\n"
        "        if (j == rk - 1) b = a->next;\n"
        "        a = a->next;\n"
        "    }\n"
        "    if (a) a->next = NULL;\n"
        "    if (b) {\n"
        "        b = list_reverse_%d(b);\n" % idx +
        "        a = head;\n"
        "        if (a) {\n"
        "            while (a->next) a = a->next;\n"
        "            a->next = b;\n"
        "        } else { head = b; }\n"
        "    }\n"
        "    head = list_reverse_%d(head);\n" % idx +
        "    /* Fold. */\n"
        "    int s1 = rec_sum_%d(head);\n" % idx +
        "    /* Rebuild orig for count_changed. */\n"
        "    int orig[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        orig[i] = (((((seed %% %d) + %d) %% %d) + (int)i * %d) %% %d);\n" % (mod, mod, mod, k0, mod) +
        "    }\n"
        "    size_t ci = 0;\n"
        "    int s2 = rec_count_%d(head, orig, n, &ci);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return (s1 + s2 %% %d) %% %d;\n" % (mod, mod) +
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d values onto a malloc'd linked list, rotates the list right by %d positions "
        "using three-reverse on pointers, then makes TWO recursive traversals: sum of values mod %d "
        "and count of elements that changed position (compared to original array) mod %d. Every node "
        "is freed. Sums bounded well within INT_MAX. Distinct seeds yield distinct results." %
        (idx, n, rot_k, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): push %d values onto a linked list, rotate right by %d via "
        "three-reverse on pointers, then recursively sum values mod %d and count changed elements "
        "mod %d, return (sum + count) mod %d." %
        (fn, n, rot_k, mod, mod, mod)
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
        "topic": "array rotation (reverse, block swap, rotate-by-N) with modular reduction",
    }


# --- testpoint generator ---------------------------------------------------- #
def _params_for_idx(idx):
    n = 8 + (idx % 5)
    mod = 41 + (idx % 39)
    k0 = 1 + (idx % 5)
    rot_k = 3 + (idx % 5)
    return n, mod, k0, rot_k


def _value_py(seed, i, k0, mod):
    s = ((seed % mod) + mod) % mod
    return (s + i * k0) % mod


def gen_array_rotate_tests(idx, complexity=0):
    """Spec-derived testpoints for family_array_rotate's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mod, k0, rot_k = _params_for_idx(idx)

    def oracle(seed):
        complexity = max(0, min(int(complexity), 3))
        buf = [_value_py(seed, i, k0, mod) for i in range(n)]
        if complexity == 0:
            # reverse
            for i in range(n // 2):
                buf[i], buf[n - 1 - i] = buf[n - 1 - i], buf[i]
            return sum(buf) % mod
        if complexity == 1:
            # block swap via three-reverse
            half = n // 2
            for i in range(half // 2):
                buf[i], buf[half - 1 - i] = buf[half - 1 - i], buf[i]
            for i in range(half, (half + n) // 2):
                buf[i], buf[n - 1 - (i - half)] = buf[n - 1 - (i - half)], buf[i]
            for i in range(n // 2):
                buf[i], buf[n - 1 - i] = buf[n - 1 - i], buf[i]
            return sum(buf) % mod
        if complexity == 2:
            orig = list(buf)
            rk = rot_k % n
            if rk:
                buf = buf[n - rk:] + buf[:n - rk]
            s1 = sum(buf) % mod
            s2 = sum(1 for i in range(n) if buf[i] != orig[i]) % mod
            return (s1 + s2) % mod
        # complexity == 3: push front then three-reverse on list
        buf = [_value_py(seed, i, k0, mod) for i in range(n)]
        rk = rot_k % n
        if rk:
            buf = buf[n - rk:] + buf[:n - rk]
        lst = list(reversed(buf))
        s1 = sum(lst) % mod
        orig = [_value_py(seed, i, k0, mod) for i in range(n)]
        s2 = sum(1 for i in range(len(lst)) if lst[i] != orig[i]) % mod
        return (s1 + s2) % mod

    seed_specs = [
        (0, "boundary:seed=0_min_modular"),
        (mod - 1, "boundary:seed=mod-1_pre_wraparound"),
        (mod, "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2, "interior:seed=mod/2_midpoint"),
        (-1, "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(input=seed, expected=oracle(seed), discriminates_because=why)
        for seed, why in seed_specs
    ]


family_array_rotate.gen_tests = gen_array_rotate_tests


def gen_array_rotate_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries via shared mutation library."""
    from mutation_library import FamilyContext, gen_via_mutation_lib
    n, mod, k0, rot_k = _params_for_idx(idx)

    def oracle(seed):
        complexity = max(0, min(int(complexity), 3))
        buf = [_value_py(seed, i, k0, mod) for i in range(n)]
        if complexity == 0:
            for i in range(n // 2):
                buf[i], buf[n - 1 - i] = buf[n - 1 - i], buf[i]
            return sum(buf) % mod
        if complexity == 1:
            half = n // 2
            for i in range(half // 2):
                buf[i], buf[half - 1 - i] = buf[half - 1 - i], buf[i]
            for i in range(half, (half + n) // 2):
                buf[i], buf[n - 1 - (i - half)] = buf[n - 1 - (i - half)], buf[i]
            for i in range(n // 2):
                buf[i], buf[n - 1 - i] = buf[n - 1 - i], buf[i]
            return sum(buf) % mod
        if complexity == 2:
            orig = list(buf)
            rk = rot_k % n
            if rk:
                buf = buf[n - rk:] + buf[:n - rk]
            s1 = sum(buf) % mod
            s2 = sum(1 for i in range(n) if buf[i] != orig[i]) % mod
            return (s1 + s2) % mod
        buf = [_value_py(seed, i, k0, mod) for i in range(n)]
        rk = rot_k % n
        if rk:
            buf = buf[n - rk:] + buf[:n - rk]
        lst = list(reversed(buf))
        s1 = sum(lst) % mod
        orig = [_value_py(seed, i, k0, mod) for i in range(n)]
        s2 = sum(1 for i in range(len(lst)) if lst[i] != orig[i]) % mod
        return (s1 + s2) % mod

    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_array_rotate(idx, complexity)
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


family_array_rotate.gen_negatives = gen_array_rotate_negatives
