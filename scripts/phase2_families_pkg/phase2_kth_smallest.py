def phase2_kth_smallest(idx, complexity=0):
    """Fill a seed-derived array and return a k-th-order statistic of it.

    COMPLEXITY-TIERED: ``complexity`` in 0..3 (clamped) selects one of four
    STRUCTURALLY DISTINCT programs that all answer a "k-th smallest" flavoured
    question, each a genuinely different code skeleton (not just different
    constants):

      0  array + selection-sort + select k-th smallest (the original).
      1  PRE-FILTER stage: keep only the even values into a second array,
         selection-sort the filtered subset, select k-th smallest among them
         (with a guarded k reduced into the filtered count).
      2  STRUCT array {value, weight}: insertion-sort by value, a DEDUP pass
         collapses equal-valued runs (summing weights), then select the k-th
         distinct value -- a sort THEN dedup THEN select composition over a
         richer data structure with helper functions.
      3  LINKED LIST: build singly-linked nodes on the heap, insertion-sort
         them into a sorted list, traverse to the k-th node, free every node.

    Every level keeps the gate-critical invariants: self-complete warning-clean
    ISO C11, entry fn ``f_{idx}(int seed)`` with a SCALAR int return, an int
    ``seed`` parameter so distinct seeds select distinct order statistics of
    distinct data (the testbench pins >=2 distinct expected values from a Python
    oracle that EXACTLY mirrors the C), F6-overflow-safe (every value lives in a
    bounded modular range, indices reduced mod the live count, no two-param
    multiply, no unbounded accumulation), and frees every malloc.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # --------------------------------------------------------------------- #
    # Shared seed-set selection: pick 4 seeds that PROVABLY yield >=2 distinct
    # expected values for the given oracle, so the testbench discriminates for
    # every idx. Pure function of idx -> reproducible.
    # --------------------------------------------------------------------- #
    def _pick_seeds(ref):
        pool, seen = [], set()
        for t in range(60):
            s = (3 + 7 * t + idx) % 89 + 1
            if s not in seen:
                seen.add(s)
                pool.append(s)
        base = pool[0]
        v0 = ref(base)
        alt = next((s for s in pool[1:] if ref(s) != v0), None)
        if alt is None:
            raise ValueError(
                "phase2_kth_smallest(complexity=%d): non-discriminating params at idx=%d"
                % (complexity, idx))
        third = next((s for s in pool if s not in (base, alt)), base)
        fourth = next((s for s in pool if s not in (base, alt, third)), alt)
        seeds = [base, alt, third, fourth]
        return seeds, [ref(s) for s in seeds]

    def _testbench(asserts):
        return (
            "#include <assert.h>\n"
            "int %s(int seed);\n" % fn +
            "int main(void) {\n%s\n    return 0;\n}\n" % asserts
        )

    def _asserts(seeds, exps):
        return "\n".join(
            "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))

    def _floor_mod_helper():
        """Render exact floor-mod without signed variable division.

        Converting the negative input to ``unsigned`` and subtracting it from
        zero recovers its magnitude with defined modulo arithmetic, including
        at ``INT_MIN``. The remainder stays exact even when ``size_t`` is
        narrower.
        """
        return (
            "static size_t floor_mod_%d(int value, size_t modulus) {\n" % idx
            + "    if (modulus == 0) return 0;\n"
            + "    if (value >= 0) return (unsigned)value % modulus;\n"
            + "    unsigned magnitude = 0U - (unsigned)value;\n"
            + "    size_t rem = magnitude % modulus;\n"
            + "    return rem == 0 ? 0 : modulus - rem;\n"
            + "}\n\n"
        )

    # ===================================================================== #
    # LEVEL 0 -- array + selection sort + select k-th smallest (original).
    # ===================================================================== #
    if complexity == 0:
        n = 6 + (idx % 4)            # 6..9 elements
        mul = 1 + (idx % 9)         # 1..9
        add = idx % 13
        mod = 50 + (idx % 50)       # 50..99

        def ref(seed):
            a = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
            a.sort()
            k = (seed % n + n) % n   # mirror C: ((seed % n) + n) % n, k in [0, n)
            return a[k]

        seeds, exps = _pick_seeds(ref)
        code = (
            "#include <stddef.h>\n\n"
            + _floor_mod_helper()
            + "static void selsort_%d(int *a, size_t k) {\n" % idx +
            "    for (size_t i = 0; i + 1 < k; ++i) {\n"
            "        size_t m = i;\n"
            "        for (size_t j = i + 1; j < k; ++j)\n"
            "            if (a[j] < a[m]) m = j;\n"
            "        if (m != i) { int t = a[i]; a[i] = a[m]; a[m] = t; }\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    size_t base;\n"
            "    base = floor_mod_%d(seed, %dU);\n" % (idx, mod) +
            "    int a[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) a[i] = (int)((base + i * %dU + %dU) %% %dU);\n" % (n, mul, add, mod) +
            "    selsort_%d(a, %d);\n" % (idx, n) +
            "    size_t k = floor_mod_%d(seed, %dU);\n" % (idx, n) +
            "    return a[k];\n"
            "}\n"
        )
        reasoning = (
            "f_%d fills a %d-element array from the seed with a bounded modular map (all values in "
            "[0, %d), so per SEI CERT INT32-C no signed overflow can occur), selection-sorts it using "
            "ISO C11 6.5.8 relational comparisons, then returns the k-th smallest where k is the floor remainder "
            "of seed modulo %d and therefore lies in [0, %d), so the array index is always in bounds. "
            "Distinct seeds choose distinct "
            "order statistics of distinct arrays, so the testbench discriminates against any constant-return stub."
            % (idx, n, mod, n, n)
        )
        instruction = (
            "Implement int %s(int seed): fill a %d-int array with "
            "(floor_mod(seed,%d)+i*%d+%d)%%%d, sort ascending, and return the k-th smallest "
            "element where k=floor_mod(seed,%d)."
            % (fn, n, mod, mul, add, mod, n)
        )
        return {
            "instruction": instruction,
            "reasoning": reasoning,
            "code": code,
            "testbench": _testbench(_asserts(seeds, exps)),
            "topic": "kth smallest (phase2 algorithmic)",
        }

    # ===================================================================== #
    # LEVEL 1 -- PRE-FILTER stage: keep even values, sort the subset, select.
    #   Skeleton change: a filtering first pass into a second array + a live
    #   count + k reduced into that count.
    # ===================================================================== #
    if complexity == 1:
        n = 8 + (idx % 5)            # 8..12 elements
        mul = 1 + (idx % 9)         # 1..9
        add = idx % 13
        mod = 50 + (idx % 50)       # 50..99

        def ref(seed):
            raw = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
            kept = [x for x in raw if x % 2 == 0]
            if not kept:                  # mirror C fallback: keep everything
                kept = list(raw)
            kept.sort()
            m = len(kept)
            k = (seed % m + m) % m        # k in [0, m)
            return kept[k]

        seeds, exps = _pick_seeds(ref)
        code = (
            "#include <stddef.h>\n\n"
            + _floor_mod_helper()
            + "static void selsort_%d(int *a, size_t k) {\n" % idx +
            "    for (size_t i = 0; i + 1 < k; ++i) {\n"
            "        size_t mi = i;\n"
            "        for (size_t j = i + 1; j < k; ++j)\n"
            "            if (a[j] < a[mi]) mi = j;\n"
            "        if (mi != i) { int t = a[i]; a[i] = a[mi]; a[mi] = t; }\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    size_t base;\n"
            "    base = floor_mod_%d(seed, %dU);\n" % (idx, mod) +
            "    int raw[%d];\n" % n +
            "    int kept[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) raw[i] = (int)((base + i * %dU + %dU) %% %dU);\n" % (n, mul, add, mod) +
            "    size_t m = 0;\n"
            "    for (size_t i = 0; i < %d; ++i)\n" % n +
            "        if ((raw[i] & 1) == 0) kept[m++] = raw[i];\n"
            "    if (m == 0) {\n"
            "        for (size_t i = 0; i < %d; ++i) kept[i] = raw[i];\n" % n +
            "        m = %d;\n" % n +
            "    }\n"
            "    selsort_%d(kept, m);\n" % idx +
            "    size_t k = floor_mod_%d(seed, m);\n" % idx +
            "    return kept[k];\n"
            "}\n"
        )
        reasoning = (
            "f_%d fills a %d-element array from the seed with a bounded modular map (all values in [0, %d), "
            "so per SEI CERT INT32-C no signed overflow can occur), then runs a FILTER pass that copies only "
            "the even values into a second array (falling back to the full array if none are even, so the live "
            "count m is always >= 1). It selection-sorts that filtered subset using ISO C11 6.5.8 comparisons "
            "and returns the k-th smallest of it, where k = floor_mod(seed, m) is reduced into [0, m) so the index "
            "is in bounds. Distinct seeds yield distinct filtered subsets and distinct order statistics, so the "
            "testbench discriminates against any constant-return stub."
            % (idx, n, mod)
        )
        instruction = (
            "Implement int %s(int seed): fill a %d-int array with (floor_mod(seed,%d)+i*%d+%d)%%%d, keep only the even "
            "values (or all values if none are even) into a subarray of size m, sort that subarray ascending, "
            "and return its k-th smallest element where k=floor_mod(seed,m)."
            % (fn, n, mod, mul, add, mod)
        )
        return {
            "instruction": instruction,
            "reasoning": reasoning,
            "code": code,
            "testbench": _testbench(_asserts(seeds, exps)),
            "topic": "kth smallest after filter (phase2 algorithmic)",
        }

    # ===================================================================== #
    # LEVEL 2 -- STRUCT array {value, weight}: insertion-sort by value, DEDUP
    #   equal-valued runs (sum weights), then select the k-th DISTINCT value.
    #   Skeleton change: a struct type, an insertion sort, a dedup compaction
    #   pass, helper functions, selection among the distinct values.
    # ===================================================================== #
    if complexity == 2:
        n = 9 + (idx % 5)            # 9..13 elements
        mul = 1 + (idx % 7)         # 1..7
        add = idx % 11
        mod = 12 + (idx % 9)        # 12..20 -> small range guarantees collisions
        wmod = 5 + (idx % 4)        # 5..8   weight range (bounded, no big accum)

        def ref(seed):
            items = []
            for i in range(n):
                val = (((seed % mod) + i * mul + add) % mod)
                wt = (((seed % wmod) + i) % wmod) + 1   # 1..wmod
                items.append((val, wt))
            # insertion sort by value (stable, mirrors C)
            for i in range(1, len(items)):
                cur = items[i]
                j = i - 1
                while j >= 0 and items[j][0] > cur[0]:
                    items[j + 1] = items[j]
                    j -= 1
                items[j + 1] = cur
            # dedup: collapse equal-valued runs, summing weights
            dval, dwt = [], []
            for val, wt in items:
                if dval and dval[-1] == val:
                    dwt[-1] += wt
                else:
                    dval.append(val)
                    dwt.append(wt)
            d = len(dval)
            k = (seed % d + d) % d      # k in [0, d)
            # return value*1 + weight contribution kept SMALL & bounded
            return dval[k] + dwt[k]

        seeds, exps = _pick_seeds(ref)
        code = (
            "#include <stddef.h>\n\n"
            + _floor_mod_helper()
            + "typedef struct { int value; int weight; } item_%d;\n\n" % idx +
            "static void isort_%d(item_%d *a, size_t k) {\n" % (idx, idx) +
            "    for (size_t i = 1; i < k; ++i) {\n"
            "        item_%d cur = a[i];\n" % idx +
            "        size_t j = i;\n"
            "        while (j > 0 && a[j - 1].value > cur.value) {\n"
            "            a[j] = a[j - 1];\n"
            "            --j;\n"
            "        }\n"
            "        a[j] = cur;\n"
            "    }\n"
            "}\n\n"
            "static size_t dedup_%d(const item_%d *a, size_t k, int *vals, int *wts) {\n" % (idx, idx) +
            "    size_t d = 0;\n"
            "    for (size_t i = 0; i < k; ++i) {\n"
            "        if (d > 0 && vals[d - 1] == a[i].value) {\n"
            "            wts[d - 1] += a[i].weight;\n"
            "        } else {\n"
            "            vals[d] = a[i].value;\n"
            "            wts[d] = a[i].weight;\n"
            "            ++d;\n"
            "        }\n"
            "    }\n"
            "    return d;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    size_t value_base;\n"
            "    value_base = floor_mod_%d(seed, %dU);\n" % (idx, mod) +
            "    size_t weight_base;\n"
            "    weight_base = floor_mod_%d(seed, %dU);\n" % (idx, wmod) +
            "    item_%d items[%d];\n" % (idx, n) +
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        items[i].value = (int)((value_base + i * %dU + %dU) %% %dU);\n" % (mul, add, mod) +
            "        items[i].weight = (int)((weight_base + i) %% %dU) + 1;\n" % wmod +
            "    }\n"
            "    isort_%d(items, %d);\n" % (idx, n) +
            "    int vals[%d];\n" % n +
            "    int wts[%d];\n" % n +
            "    size_t d = dedup_%d(items, %d, vals, wts);\n" % (idx, n) +
            "    size_t k = floor_mod_%d(seed, d);\n" % idx +
            "    return vals[k] + wts[k];\n"
            "}\n"
        )
        reasoning = (
            "f_%d builds a %d-element array of {value, weight} structs from the seed, every value in [0, %d) and "
            "every weight in [1, %d] (bounded, so per SEI CERT INT32-C no signed overflow can occur), insertion-"
            "sorts the structs by value using ISO C11 6.5.8 comparisons, then runs a DEDUP compaction that "
            "collapses equal-valued runs into distinct (value, summed-weight) pairs. It returns value+weight at "
            "the k-th distinct entry where k = floor_mod(seed, d) is reduced into [0, d) so the index is in bounds; "
            "the returned sum stays small because at most %d bounded weights are accumulated. Distinct seeds yield "
            "distinct sorted/deduped tables and distinct k-th entries, so the testbench discriminates against any "
            "constant-return stub."
            % (idx, n, mod, wmod, n)
        )
        instruction = (
            "Implement int %s(int seed): build a %d-element array of {value, weight} structs with "
            "value=(floor_mod(seed,%d)+i*%d+%d)%%%d and weight=(floor_mod(seed,%d)+i)%%%d+1, insertion-sort by value, dedup "
            "equal-valued runs (summing weights) into d distinct entries, and return value+weight at the k-th "
            "distinct entry where k=floor_mod(seed,d)."
            % (fn, n, mod, mul, add, mod, wmod, wmod)
        )
        return {
            "instruction": instruction,
            "reasoning": reasoning,
            "code": code,
            "testbench": _testbench(_asserts(seeds, exps)),
            "topic": "kth distinct weighted value (phase2 algorithmic)",
        }

    # ===================================================================== #
    # LEVEL 3 -- LINKED LIST: heap-allocated nodes inserted into a SORTED list,
    #   then traverse to the k-th node. Skeleton change: node struct, malloc,
    #   sorted insertion via pointer surgery, list traversal, free every node.
    # ===================================================================== #
    n = 7 + (idx % 5)            # 7..11 nodes
    mul = 1 + (idx % 9)         # 1..9
    add = idx % 13
    mod = 40 + (idx % 40)       # 40..79

    def ref(seed):
        vals = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        # sorted insertion (stable: equal keys go after existing -> mirrors C
        # "insert before first strictly-greater node")
        sorted_list = []
        for v in vals:
            pos = 0
            while pos < len(sorted_list) and sorted_list[pos] <= v:
                pos += 1
            sorted_list.insert(pos, v)
        k = (seed % n + n) % n      # k in [0, n)
        return sorted_list[k]

    seeds, exps = _pick_seeds(ref)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _floor_mod_helper()
        + "typedef struct node_%d { int value; struct node_%d *next; } node_%d;\n\n" % (idx, idx, idx) +
        "static node_%d *insert_sorted_%d(node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    node_%d *nn = malloc(sizeof *nn);\n" % idx +
        "    if (nn == NULL) return head;\n"
        "    nn->value = v;\n"
        "    nn->next = NULL;\n"
        "    if (head == NULL || head->value > v) {\n"
        "        nn->next = head;\n"
        "        return nn;\n"
        "    }\n"
        "    node_%d *cur = head;\n" % idx +
        "    while (cur->next != NULL && cur->next->value <= v)\n"
        "        cur = cur->next;\n"
        "    nn->next = cur->next;\n"
        "    cur->next = nn;\n"
        "    return head;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t base;\n"
        "    base = floor_mod_%d(seed, %dU);\n" % (idx, mod) +
        "    node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int v = (int)((base + i * %dU + %dU) %% %dU);\n" % (mul, add, mod) +
        "        head = insert_sorted_%d(head, v);\n" % idx +
        "    }\n"
        "    size_t k = floor_mod_%d(seed, %dU);\n" % (idx, n) +
        "    node_%d *cur = head;\n" % idx +
        "    for (size_t i = 0; i < k && cur != NULL; ++i)\n"
        "        cur = cur->next;\n"
        "    int result = (cur != NULL) ? cur->value : 0;\n"
        "    while (head != NULL) {\n"
        "        node_%d *nxt = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nxt;\n"
        "    }\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d heap-allocated nodes whose values come from the seed via a "
        "bounded modular map (all values in [0, %d), so per SEI CERT INT32-C no signed overflow can occur). "
        "Each value is placed by SORTED INSERTION -- the node is spliced in before the first strictly-greater "
        "node via ISO C11 6.5.8 pointer comparisons, yielding an ascending list. It then traverses to the k-th "
        "node where k is the floor remainder of seed modulo %d and therefore lies in [0, %d), returns that node's "
        "value, and FREES every "
        "node before returning so no memory leaks. Distinct seeds build distinct sorted lists and distinct k-th "
        "values, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, n, n)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes with value "
        "(floor_mod(seed,%d)+i*%d+%d)%%%d, inserting each in sorted (ascending) order, then return the value of the "
        "k-th node where k=floor_mod(seed,%d), freeing every node before returning."
        % (fn, n, mod, mul, add, mod, n)
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": _testbench(_asserts(seeds, exps)),
        "topic": "kth smallest via sorted linked list (phase2 algorithmic)",
    }
