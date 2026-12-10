def phase2_list_reverse_kth(idx, complexity=0):
    """Build/transform a sequence, reverse it, and return a scalar at index k.

    Complexity-tiered family. All four levels share the topic (reverse a
    sequence, return the value at a 0-based index k of the reversed result) but
    are STRUCTURALLY DISTINCT programs -- a different code skeleton at each
    level, not merely different constants:

      - level 0: singly linked list (struct Node, malloc/free) + in-place
        pointer-reversal helper, then a single walk to index k. (Original impl.)
      - level 1: a heap-allocated flat int array reversed by a two-pointer
        in-place swap helper (no nodes, no struct) -> return index k.
      - level 2: linked list + a FILTER pre-pass (keep only values satisfying a
        predicate, splicing into a second list), then reverse the filtered list,
        with k clamped into the (possibly shorter) survivor count.
      - level 3: a struct-array pipeline -- build pairs, SORT by key (selection
        sort helper), DEDUP adjacent equal keys (compaction helper), then
        reverse the compacted array (helper), then select index k clamped to the
        compacted length, returning a derived scalar.

    Every level still passes the real gate: self-complete warning-clean ISO C11
    (-std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer + ASan/UBSan), the
    entry fn named f_{idx}, a SCALAR int return, an int `seed` parameter so the
    testbench DISCRIMINATES (>=3 asserts, >=2 distinct expected values from a
    Python oracle that EXACTLY mirrors the C). F6-overflow-safe: every value is
    bounded in [0, mod) so no signed overflow at any input; no two-parameter
    multiply; no unbounded accumulation. Every malloc is freed (no ASan leak).
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 5 + (idx % 4)            # 5..8 elements
    k = idx % n                  # k-th index, always in range for the full-length cases
    mul = 1 + (idx % 9)          # 1..9
    add = idx % 13               # 0..12
    mod = 50 + (idx % 50)        # 50..99
    seeds = [3, 17, 42, 8]

    if complexity == 0:
        return _level0(idx, fn, n, k, mul, add, mod, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, k, mul, add, mod, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, k, mul, add, mod, seeds)
    return _level3(idx, fn, n, k, mul, add, mod, seeds)


# --------------------------------------------------------------------------
# Level 0 -- singly linked list, in-place pointer reversal, walk to index k.
# --------------------------------------------------------------------------
def _level0(idx, fn, n, k, mul, add, mod, seeds):
    def ref(seed):
        vals = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        vals.reverse()
        return vals[k]

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static struct Node_%d *reverse_%d(struct Node_%d *head) {\n" % (idx, idx, idx) +
        "    struct Node_%d *prev = NULL;\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nxt = head->next;\n" % idx +
        "        head->next = prev;\n"
        "        prev = head;\n"
        "        head = nxt;\n"
        "    }\n"
        "    return prev;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    struct Node_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *t = head->next; free(head); head = t; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        node->value = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "        node->next = NULL;\n"
        "        if (head == NULL) { head = node; tail = node; }\n"
        "        else { tail->next = node; tail = node; }\n"
        "    }\n"
        "    head = reverse_%d(head);\n" % idx +
        "    int result = -1;\n"
        "    size_t pos = 0;\n"
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (pos == %d) result = cur->value;\n" % k +
        "        ++pos;\n"
        "    }\n"
        "    while (head != NULL) { struct Node_%d *t = head->next; free(head); head = t; }\n" % idx +
        "    return result;\n"
        "}\n"
    )
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d heap-allocates a %d-node singly linked list (struct Node with malloc, "
        "ISO C11 6.7.2.1 structure types) whose values come from a bounded modular map "
        "(all in [0, %d), so per SEI CERT INT32-C no signed overflow can occur), reverses "
        "the list in place by pointer rewiring, then walks to index %d and returns that "
        "value; every malloc is freed before return per SEI CERT MEM31-C. Distinct seeds "
        "yield distinct k-th values, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, k)
    )
    return {
        "instruction": "Implement int %s(int seed): build a %d-node singly linked list with values ((seed%%%d)+i*%d+%d)%%%d in append order, reverse the list in place, and return the value at index %d (0-based) of the reversed list." % (fn, n, mod, mul, add, mod, k),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "list reverse kth (phase2 algorithmic)",
    }


# --------------------------------------------------------------------------
# Level 1 -- heap int array, two-pointer in-place swap reversal, index k.
# --------------------------------------------------------------------------
def _level1(idx, fn, n, k, mul, add, mod, seeds):
    def ref(seed):
        vals = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        # two-pointer in-place reversal
        lo, hi = 0, n - 1
        while lo < hi:
            vals[lo], vals[hi] = vals[hi], vals[lo]
            lo += 1
            hi -= 1
        return vals[k]

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "static void reverse_%d(int *a, size_t len) {\n" % idx +
        "    size_t lo = 0;\n"
        "    size_t hi = len;\n"
        "    while (lo + 1 < hi) {\n"
        "        size_t j = hi - 1;\n"
        "        int tmp = a[lo];\n"
        "        a[lo] = a[j];\n"
        "        a[j] = tmp;\n"
        "        ++lo;\n"
        "        --hi;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int *a = malloc((size_t)%d * sizeof *a);\n" % n +
        "    if (a == NULL) {\n"
        "        return -1;\n"
        "    }\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        a[i] = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "    }\n"
        "    reverse_%d(a, %d);\n" % (idx, n) +
        "    int result = a[%d];\n" % k +
        "    free(a);\n"
        "    return result;\n"
        "}\n"
    )
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d heap-allocates a flat int array of %d elements (one malloc, freed per SEI CERT "
        "MEM31-C) filled from a bounded modular map (values in [0, %d), so per SEI CERT INT32-C "
        "no signed overflow occurs), reverses it in place with a two-pointer swap helper "
        "(ISO C11 6.5.16 simple assignment, no extra storage), then returns the element at "
        "index %d. Distinct seeds yield distinct reversed elements, so the testbench discriminates."
        % (idx, n, mod, k)
    )
    return {
        "instruction": "Implement int %s(int seed): fill a %d-element int array with ((seed%%%d)+i*%d+%d)%%%d, reverse it in place with a two-pointer swap, and return the element at index %d (0-based)." % (fn, n, mod, mul, add, mod, k),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "list reverse kth (phase2 algorithmic)",
    }


# --------------------------------------------------------------------------
# Level 2 -- linked list + FILTER pre-pass into a second list, then reverse,
#            k clamped into the survivor count.
# --------------------------------------------------------------------------
def _level2(idx, fn, n, k, mul, add, mod, seeds):
    thresh = 10 + (idx % 30)     # keep values strictly greater than this

    def ref(seed):
        vals = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        kept = [v for v in vals if v > thresh]
        kept.reverse()
        if not kept:
            return -1
        kk = k % len(kept)
        return kept[kk]

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *t = head->next;\n" % idx +
        "        free(head);\n"
        "        head = t;\n"
        "    }\n"
        "}\n\n"
        "static struct Node_%d *reverse_%d(struct Node_%d *head) {\n" % (idx, idx, idx) +
        "    struct Node_%d *prev = NULL;\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nxt = head->next;\n" % idx +
        "        head->next = prev;\n"
        "        prev = head;\n"
        "        head = nxt;\n"
        "    }\n"
        "    return prev;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct Node_%d *src = NULL;\n" % idx +
        "    struct Node_%d *src_tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_list_%d(src); return -1; }\n" % idx +
        "        node->value = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "        node->next = NULL;\n"
        "        if (src == NULL) { src = node; src_tail = node; }\n"
        "        else { src_tail->next = node; src_tail = node; }\n"
        "    }\n"
        "    /* FILTER pre-pass: splice survivors into a second list. */\n"
        "    struct Node_%d *kept = NULL;\n" % idx +
        "    struct Node_%d *kept_tail = NULL;\n" % idx +
        "    size_t kept_n = 0;\n"
        "    for (struct Node_%d *cur = src; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->value > %d) {\n" % thresh +
        "            struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "            if (node == NULL) { free_list_%d(src); free_list_%d(kept); return -1; }\n" % (idx, idx) +
        "            node->value = cur->value;\n"
        "            node->next = NULL;\n"
        "            if (kept == NULL) { kept = node; kept_tail = node; }\n"
        "            else { kept_tail->next = node; kept_tail = node; }\n"
        "            ++kept_n;\n"
        "        }\n"
        "    }\n"
        "    free_list_%d(src);\n" % idx +
        "    if (kept_n == 0) { return -1; }\n"
        "    kept = reverse_%d(kept);\n" % idx +
        "    size_t target = %d %% kept_n;\n" % k +
        "    int result = -1;\n"
        "    size_t pos = 0;\n"
        "    for (struct Node_%d *cur = kept; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (pos == target) result = cur->value;\n"
        "        ++pos;\n"
        "    }\n"
        "    free_list_%d(kept);\n" % idx +
        "    return result;\n"
        "}\n"
    )
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d builds a %d-node singly linked list from a bounded modular map (values in [0, %d), "
        "so per SEI CERT INT32-C no signed overflow), then runs a FILTER pre-pass that splices "
        "every value strictly greater than %d into a SECOND heap-allocated list (a distinct "
        "algorithmic stage). It frees the source list, reverses the survivor list in place, "
        "clamps k=%d modulo the survivor count, walks to that index and returns the value (or -1 "
        "if no survivors). Both lists are fully freed per SEI CERT MEM31-C. The filter makes the "
        "result a non-trivial function of the seed, so the testbench discriminates."
        % (idx, n, mod, thresh, k)
    )
    return {
        "instruction": "Implement int %s(int seed): build a %d-node singly linked list with values ((seed%%%d)+i*%d+%d)%%%d, filter to keep only values > %d into a second list, reverse that list, and return the value at index (%d mod survivor_count); return -1 if no survivors." % (fn, n, mod, mul, add, mod, thresh, k),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "list reverse kth (phase2 algorithmic)",
    }


# --------------------------------------------------------------------------
# Level 3 -- struct-array pipeline: build pairs -> selection sort by key ->
#            dedup adjacent equal keys -> reverse -> select index k clamped.
# --------------------------------------------------------------------------
def _level3(idx, fn, n, k, mul, add, mod, seeds):
    bias = 1 + (idx % 7)        # small per-element bias added to the derived scalar

    def ref(seed):
        # Build pairs (key, payload).
        keys = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        pays = [((keys[i] + (i % 5)) % mod) for i in range(n)]
        pairs = list(zip(keys, pays))
        # selection sort by key (stable enough: pick min key, leftmost on ties)
        arr = pairs[:]
        for i in range(len(arr)):
            m = i
            for j in range(i + 1, len(arr)):
                if arr[j][0] < arr[m][0]:
                    m = j
            arr[i], arr[m] = arr[m], arr[i]
        # dedup adjacent equal KEYS (keep first occurrence)
        comp = []
        for p in arr:
            if not comp or comp[-1][0] != p[0]:
                comp.append(p)
        # reverse compacted array
        comp.reverse()
        cc = k % len(comp)
        key, pay = comp[cc]
        # derived scalar, kept bounded in [0, mod)
        return (pay + bias) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Pair_%d {\n" % idx +
        "    int key;\n"
        "    int pay;\n"
        "};\n\n"
        "static void sort_%d(struct Pair_%d *a, size_t len) {\n" % (idx, idx) +
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        size_t m = i;\n"
        "        for (size_t j = i + 1; j < len; ++j) {\n"
        "            if (a[j].key < a[m].key) { m = j; }\n"
        "        }\n"
        "        if (m != i) {\n"
        "            struct Pair_%d tmp = a[i];\n" % idx +
        "            a[i] = a[m];\n"
        "            a[m] = tmp;\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "static size_t dedup_%d(struct Pair_%d *a, size_t len) {\n" % (idx, idx) +
        "    if (len == 0) { return 0; }\n"
        "    size_t w = 1;\n"
        "    for (size_t i = 1; i < len; ++i) {\n"
        "        if (a[i].key != a[w - 1].key) {\n"
        "            a[w] = a[i];\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "static void reverse_%d(struct Pair_%d *a, size_t len) {\n" % (idx, idx) +
        "    size_t lo = 0;\n"
        "    size_t hi = len;\n"
        "    while (lo + 1 < hi) {\n"
        "        size_t j = hi - 1;\n"
        "        struct Pair_%d tmp = a[lo];\n" % idx +
        "        a[lo] = a[j];\n"
        "        a[j] = tmp;\n"
        "        ++lo;\n"
        "        --hi;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct Pair_%d *a = malloc((size_t)%d * sizeof *a);\n" % (idx, n) +
        "    if (a == NULL) {\n"
        "        return -1;\n"
        "    }\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int key = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "        a[i].key = key;\n"
        "        a[i].pay = ((key + (int)(i %% 5)) %% %d);\n" % mod +
        "    }\n"
        "    sort_%d(a, %d);\n" % (idx, n) +
        "    size_t m = dedup_%d(a, %d);\n" % (idx, n) +
        "    reverse_%d(a, m);\n" % idx +
        "    size_t target = %d %% m;\n" % k +
        "    int pay = a[target].pay;\n"
        "    free(a);\n"
        "    return ((pay + %d) %% %d);\n" % (bias, mod) +
        "}\n"
    )
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d heap-allocates a %d-element struct-Pair array (key, payload) from a bounded modular "
        "map (all values in [0, %d), so per SEI CERT INT32-C no signed overflow), then composes a "
        "four-stage pipeline: selection sort by key (sort helper), dedup of adjacent equal keys "
        "via in-place compaction returning a new length m (dedup helper), in-place reversal of the "
        "first m pairs (reverse helper), then selection of the payload at index (%d mod m). It "
        "returns a derived scalar (pay + %d) %% %d, kept in [0, %d). The single malloc is freed per "
        "SEI CERT MEM31-C. dedup makes m seed-dependent and the sort reorders payloads, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, n, mod, k, bias, mod, mod)
    )
    return {
        "instruction": "Implement int %s(int seed): build %d (key, payload) pairs with key=((seed%%%d)+i*%d+%d)%%%d and payload=(key+(i%%5))%%%d, selection-sort by key, dedup adjacent equal keys (compacting to length m), reverse the first m pairs, then return (payload_at_index(%d mod m) + %d) %% %d." % (fn, n, mod, mul, add, mod, mod, k, bias, mod),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "list reverse kth (phase2 algorithmic)",
    }
