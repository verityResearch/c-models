"""Family family_rle_compress -- run-length encoding / decoding with bounded alphabet, COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (complexity 0..3, clamped internally).
The topic is fixed: generate a seed-derived sequence of integers in [0, alpha)
where alpha is a small bounded alphabet, then run-length encode (RLE) the
sequence and fold the encoded result into a scalar.

  tier 0 -- compact RLE encode + sum fold: scan the array, encode runs
            (value, count) into a compact run buffer, then return the sum
            of (value * count) for each run modulo `mod`. One helper
            (the encode) + entry fn.

  tier 1 -- tier 0 + RLE expand (decode) + verification fold: encode the
            array into runs, expand back into a reconstruction buffer, then
            verify equality element-by-element. Return the sum of (value *
            count) for runs that matched (all of them) modulo `mod`. Adds
            a decode helper + verification pass.

  tier 2 -- richer: alongside the RLE, compute a SECOND quantity -- the
            number of unique run lengths. Encode into a struct RunRecord
            {int value; int count;} array, fold BOTH (sum of value*count)
            mod `mod` AND (count of distinct run-lengths) mod `mod`,
            combined as (s1 + s2) % mod. Two scans.

  tier 3 -- linked list + recursive second traversal: push runs onto a
            malloc'd linked list, then recursively compute the RLE fold
            sum mod `mod` and the count of even-length runs mod `mod`.
            Every node freed.

Every tier is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C -- floored modulo on
both sides), is F6-overflow-safe (all values bounded in [0, mod) with mod < ~80,
alpha < 10, run count <= n, value*count <= 9*12=108 per run, sum of <=12 runs
bounded by ~12*108 < INT_MAX), and frees every malloc on every path.
"""


def family_rle_compress(idx, complexity=0):
    """Return a verified strict-C quadruplet for the RLE-compress family.

    Args:
      idx: sample index; parameterizes the entry-fn name and constants.
      complexity: 0..3 (clamped); selects one of four distinct skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 8 + (idx % 5)       # 8..12 values
    mod = 41 + (idx % 39)   # 41..79
    alpha = 2 + (idx % 8)   # 2..9 (bounded alphabet [0, alpha))
    seeds = [3, 17, 42, 8]

    def value(seed, i):
        s = ((seed % alpha) + alpha) % alpha
        return (s + i) % alpha

    if complexity == 0:
        return _level0(idx, fn, n, mod, alpha, seeds, value)
    if complexity == 1:
        return _level1(idx, fn, n, mod, alpha, seeds, value)
    if complexity == 2:
        return _level2(idx, fn, n, mod, alpha, seeds, value)
    return _level3(idx, fn, n, mod, alpha, seeds, value)


# --------------------------------------------------------------------------- #
# Level 0 -- compact: RLE encode + sum(value*count) mod.                      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mod, alpha, seeds, value):
    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        # RLE encode
        runs = []
        i = 0
        while i < n:
            val = buf[i]
            count = 1
            while i + count < n and buf[i + count] == val:
                count += 1
            runs.append((val, count))
            i += count
        return sum(v * c for v, c in runs) % mod

    exps = [ref(s) for s in seeds]
    max_runs = n  # worst case: every element is its own run

    code = (
        "#include <stddef.h>\n\n"
        "/* Run-length encode buf[0..n-1] into (value,count) pairs. Return run count. */\n"
        "static size_t rle_encode_%d(const int buf[], size_t n,\n" % idx +
        "                            int run_val[], int run_cnt[]) {\n"
        "    size_t r = 0;\n"
        "    size_t i = 0;\n"
        "    while (i < n) {\n"
        "        int val = buf[i];\n"
        "        int cnt = 1;\n"
        "        while (i + (size_t)cnt < n && buf[i + (size_t)cnt] == val) {\n"
        "            cnt++;\n"
        "        }\n"
        "        run_val[r] = val;\n"
        "        run_cnt[r] = cnt;\n"
        "        r++;\n"
        "        i += (size_t)cnt;\n"
        "    }\n"
        "    return r;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (((((seed %% %d) + %d) %% %d) + (int)i) %% %d);\n" % (alpha, alpha, alpha, alpha) +
        "    }\n"
        "    int rv[%d], rc[%d];\n" % (max_runs, max_runs) +
        "    size_t nr = rle_encode_%d(buf, n, rv, rc);\n" % idx +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < nr; ++i) {\n"
        "        total = (total + rv[i] * rc[i]) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), run-length encodes the array, and returns the sum "
        "of (value * count) for each run modulo %d. The bounded alphabet [0, %d) means each "
        "value <= 9, count <= 12, so value*count <= 108 per run. At most %d runs, total < 1296 < INT_MAX. "
        "Distinct seeds yield distinct sequences and run folds." %
        (idx, n, alpha, mod, alpha, n)
    )
    instruction = (
        "Implement int %s(int seed): build %d values in [0, %d), RLE-encode the array, and return "
        "the sum of (value * count) for each run mod %d." % (fn, n, alpha, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier0 + RLE expand (decode) + verify, then fold.              #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mod, alpha, seeds, value):
    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        # RLE encode
        runs = []
        i = 0
        while i < n:
            val = buf[i]
            count = 1
            while i + count < n and buf[i + count] == val:
                count += 1
            runs.append((val, count))
            i += count
        # RLE decode (expand)
        expanded = []
        for val, count in runs:
            expanded.extend([val] * count)
        # Verify
        ok = (expanded == buf)
        # Fold only if verified
        if ok:
            return sum(v * c for v, c in runs) % mod
        return -1 % mod

    exps = [ref(s) for s in seeds]
    max_runs = n

    code = (
        "#include <stddef.h>\n\n"
        "static size_t rle_encode_%d(const int buf[], size_t n,\n" % idx +
        "                            int run_val[], int run_cnt[]) {\n"
        "    size_t r = 0, i = 0;\n"
        "    while (i < n) {\n"
        "        int val = buf[i], cnt = 1;\n"
        "        while (i + (size_t)cnt < n && buf[i + (size_t)cnt] == val) cnt++;\n"
        "        run_val[r] = val; run_cnt[r] = cnt; r++;\n"
        "        i += (size_t)cnt;\n"
        "    }\n"
        "    return r;\n"
        "}\n\n"
        "/* Expand RLE runs back into buf. Return 1 if matches orig, 0 otherwise. */\n"
        "static int rle_verify_%d(int orig[], size_t n, const int run_val[],\n" % idx +
        "                         const int run_cnt[], size_t nr) {\n"
        "    size_t i = 0, r = 0;\n"
        "    while (r < nr && i < n) {\n"
        "        int val = run_val[r], cnt = run_cnt[r];\n"
        "        size_t j;\n"
        "        for (j = 0; j < (size_t)cnt && i < n; ++j, ++i) {\n"
        "            if (orig[i] != val) return 0;\n"
        "        }\n"
        "        r++;\n"
        "    }\n"
        "    return 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (((((seed %% %d) + %d) %% %d) + (int)i) %% %d);\n" % (alpha, alpha, alpha, alpha) +
        "    }\n"
        "    int rv[%d], rc[%d];\n" % (max_runs, max_runs) +
        "    size_t nr = rle_encode_%d(buf, n, rv, rc);\n" % idx +
        "    int ok = rle_verify_%d(buf, n, rv, rc, nr);\n" % idx +
        "    if (!ok) return (-1) %% %d;\n" % mod +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < nr; ++i) {\n"
        "        total = (total + rv[i] * rc[i]) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), RLE-encodes, then DECODES (expands) the runs back and "
        "verifies element-by-element equality with the original. Only if verified, it returns the "
        "sum of (value * count) per run mod %d. The verification pass adds a distinct second "
        "traversal not present in tier 0. Values bounded; sums safe from overflow." %
        (idx, n, alpha, mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values in [0, %d), RLE-encode then decode+verify, "
        "and return (value*count) sum mod %d only if verification passes." %
        (fn, n, alpha, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct array + TWO quantities: RLE sum + distinct run-lengths.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mod, alpha, seeds, value):
    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        runs = []
        i = 0
        while i < n:
            val = buf[i]
            count = 1
            while i + count < n and buf[i + count] == val:
                count += 1
            runs.append((val, count))
            i += count
        s1 = sum(v * c for v, c in runs) % mod
        # Count distinct run lengths
        lengths = set(c for _, c in runs)
        s2 = len(lengths) % mod
        return (s1 + s2) % mod

    exps = [ref(s) for s in seeds]
    max_runs = n

    code = (
        "#include <stddef.h>\n\n"
        "struct RunRec_%d {\n" % idx +
        "    int value;\n"
        "    int count;\n"
        "};\n\n"
        "static size_t rle_encode_%d(const int buf[], size_t n,\n" % idx +
        "                            struct RunRec_%d runs[]) {\n" % idx +
        "    size_t r = 0, i = 0;\n"
        "    while (i < n) {\n"
        "        int val = buf[i], cnt = 1;\n"
        "        while (i + (size_t)cnt < n && buf[i + (size_t)cnt] == val) cnt++;\n"
        "        runs[r].value = val; runs[r].count = cnt; r++;\n"
        "        i += (size_t)cnt;\n"
        "    }\n"
        "    return r;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (((((seed %% %d) + %d) %% %d) + (int)i) %% %d);\n" % (alpha, alpha, alpha, alpha) +
        "    }\n"
        "    struct RunRec_%d runs[%d];\n" % (idx, max_runs) +
        "    size_t nr = rle_encode_%d(buf, n, runs);\n" % idx +
        "    /* Fold TWO quantities. */\n"
        "    int s1 = 0;\n"
        "    for (size_t i = 0; i < nr; ++i) {\n"
        "        s1 = (s1 + runs[i].value * runs[i].count) %% %d;\n" % mod +
        "    }\n"
        "    /* Count distinct run-lengths via linear scan. */\n"
        "    int distinct[%d];\n" % max_runs +
        "    size_t nd = 0;\n"
        "    for (size_t i = 0; i < nr; ++i) {\n"
        "        int found = 0, j;\n"
        "        for (j = 0; j < (int)nd; ++j) {\n"
        "            if (distinct[j] == runs[i].count) { found = 1; break; }\n"
        "        }\n"
        "        if (!found) distinct[nd++] = runs[i].count;\n"
        "    }\n"
        "    int s2 = (int)(nd %% %d);\n" % mod +
        "    return (s1 + s2) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), RLE-encodes into `struct RunRecord` array, folds TWO "
        "quantities: (1) sum of value*count per run mod %d, and (2) number of distinct run-lengths "
        "mod %d, combined as (s1 + s2) % mod. The distinct-count is computed via a linear scan "
        "over runs. All values small; sums fit in int." %
        (idx, n, alpha, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values in [0, %d), RLE-encode into struct array, "
        "and return (sum(value*count) + distinct_run_lengths_count) mod %d." %
        (fn, n, alpha, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked list + recursive sum + even-length count.                 #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mod, alpha, seeds, value):
    def ref(seed):
        buf = [value(seed, i) for i in range(n)]
        runs = []
        i = 0
        while i < n:
            val = buf[i]
            count = 1
            while i + count < n and buf[i + count] == val:
                count += 1
            runs.append((val, count))
            i += count
        s1 = sum(v * c for v, c in runs) % mod
        s2 = sum(1 for _, c in runs if c % 2 == 0) % mod
        return (s1 + s2) % mod

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    int count;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int val, int cnt) {\n" % (idx, idx, idx) +
        "    struct Node_%d *n = malloc(sizeof *n);\n" % idx +
        "    if (!n) return NULL;\n"
        "    n->value = val; n->count = cnt;\n"
        "    n->next = head;\n"
        "    return n;\n"
        "}\n\n"
        "/* Recursive: sum value*count mod %d. */\n" % mod +
        "static int rec_fold_%d(const struct Node_%d *h) {\n" % (idx, idx) +
        "    if (!h) return 0;\n"
        "    return (h->value * h->count + rec_fold_%d(h->next)) %% %d;\n" % (idx, mod) +
        "}\n\n"
        "/* Recursive: count even-length runs mod %d. */\n" % mod +
        "static int rec_even_%d(const struct Node_%d *h) {\n" % (idx, idx) +
        "    if (!h) return 0;\n"
        "    int c = (h->count % 2 == 0) ? 1 : 0;\n"
        "    return c + rec_even_%d(h->next);\n" % idx +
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
        "    size_t i = 0;\n"
        "    while (i < n) {\n"
        "        int val = ((seed %% %d + %d) %% %d);\n" % (alpha, alpha, alpha) +
        "        val = (val + (int)i) %% %d;\n" % alpha +
        "        int cnt = 1;\n"
        "        while (i + (size_t)cnt < n) {\n"
        "            int nv = ((seed %% %d + %d) %% %d);\n" % (alpha, alpha, alpha) +
        "            nv = (nv + (int)(i + cnt)) %% %d;\n" % alpha +
        "            if (nv != val) break;\n"
        "            cnt++;\n"
        "        }\n"
        "        struct Node_%d *nx = push_%d(head, val, cnt);\n" % (idx, idx) +
        "        if (!nx) { free_list_%d(head); return -1; }\n" % idx +
        "        head = nx;\n"
        "        i += (size_t)cnt;\n"
        "    }\n"
        "    int total = (rec_fold_%d(head) + rec_even_%d(head)) %% %d;\n" % (idx, idx, mod) +
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d values in [0, %d), RLE-encodes runs onto a malloc'd linked list, then "
        "makes TWO recursive traversals: (1) sum of value*count per run mod %d, and (2) count "
        "of even-length runs mod %d. Every node freed. Sums bounded by small values * count < INT_MAX. "
        "Distinct seeds yield distinct results." %
        (idx, n, alpha, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values in [0, %d), RLE-encode onto linked list, "
        "recursively sum (value*count) mod %d and count even-length runs mod %d, return (s1+s2) mod %d." %
        (fn, n, alpha, mod, mod, mod)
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
        "topic": "run-length encoding / decoding with bounded alphabet and modular reduction",
    }


# --- testpoint generator ---------------------------------------------------- #
def _params_for_idx(idx):
    n = 8 + (idx % 5)
    mod = 41 + (idx % 39)
    alpha = 2 + (idx % 8)
    return n, mod, alpha


def _value_py(seed, i, alpha):
    s = ((seed % alpha) + alpha) % alpha
    return (s + i) % alpha


def _rle_runs_py(buf):
    runs = []
    i = 0
    n = len(buf)
    while i < n:
        val = buf[i]
        count = 1
        while i + count < n and buf[i + count] == val:
            count += 1
        runs.append((val, count))
        i += count
    return runs


def gen_rle_compress_tests(idx, complexity=0):
    """Spec-derived testpoints for family_rle_compress's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mod, alpha = _params_for_idx(idx)

    def oracle(seed):
        complexity = max(0, min(int(complexity), 3))
        buf = [_value_py(seed, i, alpha) for i in range(n)]
        runs = _rle_runs_py(buf)

        if complexity == 0:
            return sum(v * c for v, c in runs) % mod
        if complexity == 1:
            # Verify RLE round-trip
            expanded = []
            for val, count in runs:
                expanded.extend([val] * count)
            if expanded == buf:
                return sum(v * c for v, c in runs) % mod
            return (-1) % mod
        if complexity == 2:
            s1 = sum(v * c for v, c in runs) % mod
            lengths = set(c for _, c in runs)
            s2 = len(lengths) % mod
            return (s1 + s2) % mod
        # complexity == 3
        s1 = sum(v * c for v, c in runs) % mod
        s2 = sum(1 for _, c in runs if c % 2 == 0) % mod
        return (s1 + s2) % mod

    seed_specs = [
        (0, "boundary:seed=0_min_modular"),
        (alpha - 1, "boundary:seed=alpha-1_max_alphabet"),
        (alpha, "boundary:seed=alpha_wraparound"),
        (alpha // 2, "interior:seed=alpha/2_midpoint"),
        (-1, "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(input=seed, expected=oracle(seed), discriminates_because=why)
        for seed, why in seed_specs
    ]


family_rle_compress.gen_tests = gen_rle_compress_tests


def gen_rle_compress_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries via shared mutation library."""
    from mutation_library import FamilyContext, gen_via_mutation_lib
    n, mod, alpha = _params_for_idx(idx)

    def oracle(seed):
        complexity = max(0, min(int(complexity), 3))
        buf = [_value_py(seed, i, alpha) for i in range(n)]
        runs = _rle_runs_py(buf)
        if complexity == 0:
            return sum(v * c for v, c in runs) % mod
        if complexity == 1:
            expanded = []
            for val, count in runs:
                expanded.extend([val] * count)
            if expanded == buf:
                return sum(v * c for v, c in runs) % mod
            return (-1) % mod
        if complexity == 2:
            s1 = sum(v * c for v, c in runs) % mod
            lengths = set(c for _, c in runs)
            s2 = len(lengths) % mod
            return (s1 + s2) % mod
        s1 = sum(v * c for v, c in runs) % mod
        s2 = sum(1 for _, c in runs if c % 2 == 0) % mod
        return (s1 + s2) % mod

    sample_inputs = (0, alpha - 1, alpha, alpha // 2, -1)
    positive_quad = family_rle_compress(idx, complexity)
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


family_rle_compress.gen_negatives = gen_rle_compress_negatives
