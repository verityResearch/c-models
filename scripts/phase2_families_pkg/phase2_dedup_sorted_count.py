def phase2_dedup_sorted_count(idx, complexity=0):
    """Fill an array from a seed, sort it, count distinct values -- TIERED.

    Complexity tiers (clamped to 0..3) are STRUCTURALLY DISTINCT skeletons, not
    just re-parameterized constants:

      0  base: fill -> insertion-sort -> single-pass adjacent-distinct count
         (one static sort helper + the entry point).
      1  + pre-filter compaction stage: fill -> drop values failing a predicate
         (in-place compaction into a shorter run) -> sort the survivors ->
         distinct count of the survivors (an extra processing stage before the
         core; a second helper).
      2  struct array (value + origin index): fill structs -> sort structs by
         value -> single pass that BOTH counts distinct values and sums the
         origin indices of the distinct-group leaders, folding both into one
         scalar (richer data structure + a second accumulation dimension; a
         struct-typed sort helper).
      3  linked nodes: build a singly linked list -> selection-sort by repeated
         min-extraction into a fresh sorted list -> a second traversal counts
         distinct values and the LONGEST run of equal values, folding both into
         one scalar (linked data structure, three helper functions, malloc/free,
         two traversals).

    EVERY tier is self-complete warning-clean ISO C11, entry ``f_{idx}(int seed)``
    with a SCALAR return, F6-safe (all values reduced into a small bounded range,
    no two-parameter multiply, no unbounded accumulation), and frees every malloc.
    The Python ``ref`` in each tier EXACTLY mirrors its C so the testbench
    discriminates (>=3 asserts, >=2 distinct expected values).
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # ---- shared, F6-safe parameters (every value reduced into [0, mod)) ----
    n = 8 + (idx % 5)            # 8..12 elements
    mul = 1 + (idx % 4)         # 1..4
    add = idx % 7
    mod = 4 + (idx % 4)         # 4..7  (mod < n -> guaranteed collisions, varied count)
    sk = 3 + (idx % 4)          # 3..6  (seed reduced small -> pre-mod term stays tiny: F6)

    def _select_seeds(ref, want_distinct=2, want=5):
        """Pick the first ``want`` seeds from a fixed pool whose expecteds carry
        at least ``want_distinct`` distinct values (reproducible, discriminating)."""
        seeds, exps = [], []
        for s in range(0, 30):
            seeds.append(s)
            exps.append(ref(s))
            if len(seeds) >= want and len(set(exps)) >= want_distinct:
                break
        return seeds, exps

    def _emit(ref, code, instruction, reasoning):
        seeds, exps = _select_seeds(ref)
        asserts = "\n".join(
            "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
            "topic": "Standard Library & Numerics: sort + distinct-value count (phase2 composite)",
        }

    # =====================================================================
    # LEVEL 0 -- base: fill -> insertion-sort -> single-pass distinct count
    # =====================================================================
    if complexity == 0:
        def ref(seed):
            a = [((((seed % sk) * (i * i + 1)) + i * mul + add) % mod) for i in range(n)]
            a.sort()
            count = 1
            for i in range(1, n):
                if a[i] != a[i - 1]:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n\n"
            "static void sort_%d(int *a, size_t k) {\n" % idx +
            "    for (size_t i = 1; i < k; ++i) {\n"
            "        int key = a[i];\n"
            "        size_t j = i;\n"
            "        while (j > 0 && a[j - 1] > key) {\n"
            "            a[j] = a[j - 1];\n"
            "            --j;\n"
            "        }\n"
            "        a[j] = key;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int a[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int ii = (int)i;\n"
            "        a[i] = ((((seed %% %d) * (ii * ii + 1)) + ii * %d + %d) %% %d);\n" % (sk, mul, add, mod) +
            "    }\n"
            "    sort_%d(a, %d);\n" % (idx, n) +
            "    int count = 1;\n"
            "    for (size_t i = 1; i < %d; ++i)\n" % n +
            "        if (a[i] != a[i - 1]) ++count;\n"
            "    return count;\n"
            "}\n"
        )
        reasoning = (
            "f_%d fills a %d-element array via a bounded mixing map (((seed%%%d)*(i*i+1)+i*%d+%d)%%%d, "
            "every value in [0, %d) and the pre-reduction term tiny, so per SEI CERT INT32-C no signed "
            "overflow can occur on the int domain), insertion-sorts it using ISO C11 6.5.8 relational "
            "operators, then counts distinct values in a single pass by comparing each element to its "
            "predecessor in sorted order. Because the modulus is below the array length the seed changes "
            "the value multiset and thus the distinct count, so the testbench discriminates against any "
            "constant-return stub." % (idx, n, sk, mul, add, mod, mod)
        )
        instruction = (
            "Implement int %s(int seed): fill a %d-int array with "
            "a[i]=((seed%%%d)*(i*i+1)+i*%d+%d)%%%d, sort ascending, then return the number of "
            "distinct values (one plus the count of adjacent unequal pairs in the sorted array)."
            % (fn, n, sk, mul, add, mod)
        )
        return _emit(ref, code, instruction, reasoning)

    # =====================================================================
    # LEVEL 1 -- + pre-filter compaction stage before the sort/count core
    #   keep only values v with (v % 2 == idx % 2): an extra in-place
    #   compaction pass that shortens the working run.
    # =====================================================================
    if complexity == 1:
        par = idx % 2
        def ref(seed):
            a = [((((seed % sk) * (i * i + 1)) + i * mul + add) % mod) for i in range(n)]
            kept = [v for v in a if v % 2 == par]
            kept.sort()
            m = len(kept)
            if m == 0:
                return 0
            count = 1
            for i in range(1, m):
                if kept[i] != kept[i - 1]:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n\n"
            "static size_t keep_%d(const int *src, size_t k, int *dst) {\n" % idx +
            "    size_t m = 0;\n"
            "    for (size_t i = 0; i < k; ++i)\n"
            "        if ((src[i] %% 2) == %d) dst[m++] = src[i];\n" % par +
            "    return m;\n"
            "}\n\n"
            "static void sort_%d(int *a, size_t k) {\n" % idx +
            "    for (size_t i = 1; i < k; ++i) {\n"
            "        int key = a[i];\n"
            "        size_t j = i;\n"
            "        while (j > 0 && a[j - 1] > key) {\n"
            "            a[j] = a[j - 1];\n"
            "            --j;\n"
            "        }\n"
            "        a[j] = key;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int a[%d];\n" % n +
            "    int kept[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int ii = (int)i;\n"
            "        a[i] = ((((seed %% %d) * (ii * ii + 1)) + ii * %d + %d) %% %d);\n" % (sk, mul, add, mod) +
            "    }\n"
            "    size_t m = keep_%d(a, %d, kept);\n" % (idx, n) +
            "    sort_%d(kept, m);\n" % idx +
            "    if (m == 0) return 0;\n"
            "    int count = 1;\n"
            "    for (size_t i = 1; i < m; ++i)\n"
            "        if (kept[i] != kept[i - 1]) ++count;\n"
            "    return count;\n"
            "}\n"
        )
        reasoning = (
            "f_%d adds a FILTER stage ahead of the sort/count core: after the bounded mixing fill "
            "(((seed%%%d)*(i*i+1)+i*%d+%d)%%%d, all values in [0, %d), pre-reduction term tiny so per "
            "SEI CERT INT32-C no signed overflow occurs), it compacts in one pass the elements whose "
            "parity equals %d into a second buffer, insertion-sorts only the survivors (ISO C11 6.5.8), "
            "and counts distinct survivors in a single adjacent-comparison pass (empty survivor set "
            "returns 0). The compaction depends on the seed-driven value multiset, so the distinct "
            "count varies with the seed and the testbench discriminates against a constant stub."
            % (idx, sk, mul, add, mod, mod, par)
        )
        instruction = (
            "Implement int %s(int seed): fill a %d-int array with "
            "a[i]=((seed%%%d)*(i*i+1)+i*%d+%d)%%%d; keep only the values whose remainder mod 2 equals "
            "%d, sort the kept values ascending, then return the number of distinct kept values "
            "(0 if none are kept)." % (fn, n, sk, mul, add, mod, par)
        )
        return _emit(ref, code, instruction, reasoning)

    # =====================================================================
    # LEVEL 2 -- struct array (value + origin index), sort by value, then a
    #   single pass that BOTH counts distinct values and sums the origin
    #   indices of the distinct-group leaders; fold into one scalar:
    #   result = count * 100 + (leader_index_sum % 100)
    # =====================================================================
    if complexity == 2:
        def ref(seed):
            items = []
            for i in range(n):
                v = ((((seed % sk) * (i * i + 1)) + i * mul + add) % mod)
                items.append((v, i))
            # stable sort by value (key only) mirrors the C value-key sort;
            # leaders are the first element of each equal-value group.
            items.sort(key=lambda t: t[0])
            count = 1
            leader_sum = items[0][1]
            for i in range(1, n):
                if items[i][0] != items[i - 1][0]:
                    count += 1
                    leader_sum += items[i][1]
            return count * 100 + (leader_sum % 100)

        code = (
            "#include <stddef.h>\n\n"
            "typedef struct { int val; int origin; } item_%d;\n\n" % idx +
            "static void sort_%d(item_%d *a, size_t k) {\n" % (idx, idx) +
            "    for (size_t i = 1; i < k; ++i) {\n"
            "        item_%d key = a[i];\n" % idx +
            "        size_t j = i;\n"
            "        while (j > 0 && a[j - 1].val > key.val) {\n"
            "            a[j] = a[j - 1];\n"
            "            --j;\n"
            "        }\n"
            "        a[j] = key;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    item_%d a[%d];\n" % (idx, n) +
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int ii = (int)i;\n"
            "        a[i].val = ((((seed %% %d) * (ii * ii + 1)) + ii * %d + %d) %% %d);\n" % (sk, mul, add, mod) +
            "        a[i].origin = ii;\n"
            "    }\n"
            "    sort_%d(a, %d);\n" % (idx, n) +
            "    int count = 1;\n"
            "    int leader_sum = a[0].origin;\n"
            "    for (size_t i = 1; i < %d; ++i) {\n" % n +
            "        if (a[i].val != a[i - 1].val) {\n"
            "            ++count;\n"
            "            leader_sum += a[i].origin;\n"
            "        }\n"
            "    }\n"
            "    return count * 100 + (leader_sum % 100);\n"
            "}\n"
        )
        reasoning = (
            "f_%d upgrades the data structure to a struct array {val, origin}: it fills each element "
            "with the bounded mixing value (((seed%%%d)*(i*i+1)+i*%d+%d)%%%d, all in [0, %d), pre-"
            "reduction term tiny so per SEI CERT INT32-C no signed overflow occurs) tagged with its "
            "origin index, insertion-sorts the structs by val (a stable value-key sort, ISO C11 "
            "6.5.8), then runs a single pass that simultaneously counts distinct values and sums the "
            "origin indices of each distinct-group leader. Both dimensions fold into one scalar "
            "count*100 + (leader_sum%%100); leader_sum is bounded by the small index range so no "
            "overflow occurs. The seed-driven multiset and leader positions both vary with the seed, "
            "so the testbench discriminates." % (idx, sk, mul, add, mod, mod)
        )
        instruction = (
            "Implement int %s(int seed): build %d records {val,origin} where "
            "val=((seed%%%d)*(i*i+1)+i*%d+%d)%%%d and origin=i; sort the records ascending by val "
            "(stable), count the distinct vals, and sum the origin indices of each distinct-group's "
            "first record (its leader). Return count*100 + (leader_sum mod 100)."
            % (fn, n, sk, mul, add, mod)
        )
        return _emit(ref, code, instruction, reasoning)

    # =====================================================================
    # LEVEL 3 -- linked nodes: build list -> selection sort by min-extraction
    #   into a fresh sorted list -> second traversal counts distinct values
    #   AND the longest equal-value run; fold: count * 100 + longest_run.
    # =====================================================================
    def ref(seed):
        vals = [((((seed % sk) * (i * i + 1)) + i * mul + add) % mod) for i in range(n)]
        vals.sort()
        count = 1
        cur_run = 1
        longest = 1
        for i in range(1, n):
            if vals[i] != vals[i - 1]:
                count += 1
                cur_run = 1
            else:
                cur_run += 1
                if cur_run > longest:
                    longest = cur_run
        return count * 100 + longest

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct node_%d { int val; struct node_%d *next; } node_%d;\n\n" % (idx, idx, idx) +
        "static node_%d *push_%d(node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    node_%d *p = malloc(sizeof *p);\n" % idx +
        "    if (p == NULL) return head;\n"
        "    p->val = v;\n"
        "    p->next = head;\n"
        "    return p;\n"
        "}\n\n"
        "static void free_list_%d(node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        # Extract the minimum-value node from *src (by relinking) and return it.
        "static node_%d *extract_min_%d(node_%d **src) {\n" % (idx, idx, idx) +
        "    node_%d *prev_best = NULL, *best = *src, *prev = *src, *cur = (*src)->next;\n" % idx +
        "    while (cur != NULL) {\n"
        "        if (cur->val < best->val) { best = cur; prev_best = prev; }\n"
        "        prev = cur;\n"
        "        cur = cur->next;\n"
        "    }\n"
        "    if (prev_best == NULL) *src = best->next;\n"
        "    else prev_best->next = best->next;\n"
        "    best->next = NULL;\n"
        "    return best;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    node_%d *list = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int ii = (int)i;\n"
        "        int v = ((((seed %% %d) * (ii * ii + 1)) + ii * %d + %d) %% %d);\n" % (sk, mul, add, mod) +
        "        list = push_%d(list, v);\n" % idx +
        "    }\n"
        "    node_%d *sorted = NULL, *tail = NULL;\n" % idx +
        "    while (list != NULL) {\n"
        "        node_%d *m = extract_min_%d(&list);\n" % (idx, idx) +
        "        if (sorted == NULL) sorted = m;\n"
        "        else tail->next = m;\n"
        "        tail = m;\n"
        "    }\n"
        "    if (sorted == NULL) return 0;\n"
        "    int count = 1;\n"
        "    int cur_run = 1;\n"
        "    int longest = 1;\n"
        "    for (node_%d *p = sorted->next, *q = sorted; p != NULL; q = p, p = p->next) {\n" % idx +
        "        if (p->val != q->val) { ++count; cur_run = 1; }\n"
        "        else { ++cur_run; if (cur_run > longest) longest = cur_run; }\n"
        "    }\n"
        "    free_list_%d(sorted);\n" % idx +
        "    return count * 100 + longest;\n"
        "}\n"
    )
    reasoning = (
        "f_%d uses a LINKED structure and three helpers: push_%d prepends nodes carrying the bounded "
        "mixing value (((seed%%%d)*(i*i+1)+i*%d+%d)%%%d, all in [0, %d), pre-reduction term tiny so "
        "per SEI CERT INT32-C no signed overflow occurs); the list is selection-sorted by repeatedly "
        "relinking the minimum node (extract_min_%d) into a fresh ascending list; then a second "
        "traversal over consecutive node pairs counts distinct values and tracks the longest run of "
        "equal values. Both fold into one scalar count*100 + longest (longest <= %d, count <= %d, no "
        "overflow). Every malloc is released via free_list_%d before return. The seed drives the "
        "multiset so the distinct count and longest run vary, and the testbench discriminates."
        % (idx, idx, sk, mul, add, mod, mod, idx, n, n, idx)
    )
    instruction = (
        "Implement int %s(int seed): build a singly linked list of %d nodes with "
        "val=((seed%%%d)*(i*i+1)+i*%d+%d)%%%d; sort it ascending by repeated minimum-node extraction "
        "into a new list; then traverse the sorted list counting the number of distinct values and "
        "the length of the longest run of equal values. Free all nodes and return "
        "count*100 + longest_run." % (fn, n, sk, mul, add, mod)
    )
    return _emit(ref, code, instruction, reasoning)
