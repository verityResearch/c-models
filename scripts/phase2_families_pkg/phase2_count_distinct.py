def phase2_count_distinct(idx, complexity=0):
    """Count-distinct family, complexity-tiered (levels 0..3, structurally distinct).

    Every level computes a "number of distinct things" from a seed-derived bounded
    array, but each level is a genuinely different program (different data structure
    and different distinct-counting algorithm), not the same skeleton with different
    constants:

      L0  open-addressing (linear-probe) hash set over a bounded value array.
      L1  filter (keep even values) -> insertion-sort -> adjacent-compare dedup count.
      L2  struct array {value, tag}; count distinct (value,tag) PAIRS by an O(n^2)
          "have I seen this pair before?" back-scan (no auxiliary table).
      L3  malloc'd singly-linked list; count distinct values by traversing and
          probing a malloc'd dynamic "seen" array (every allocation is freed).

    F6-safe at every level: all derived values are first reduced into [0, mod) with
    mod small, so every product is < mod*mod (well under INT_MAX); the running count
    is bounded by the array length. No two-parameter multiply, no unbounded
    accumulation. Every malloc is freed.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Shared, fully-bounded parameters (same value map across levels for consistency).
    n = 9 + (idx % 3)               # 9..11 elements
    mod = 17 + (idx % 4)            # 17..20 value alphabet
    cap = 16                        # fixed open-addressing capacity (cap > n)
    seeds = [3, 17, 42, 8, 100]

    def value_at(s, i):
        # The bounded value map shared by all levels: both factors reduced below mod.
        a = (s + i) % mod
        b = (s + 2 * i + 1) % mod
        return (a * b) % mod

    # ---- common testbench/quad assembly ------------------------------------
    def assemble(code, ref, reasoning, instruction):
        exps = [ref(s) for s in seeds]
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
            "topic": "count distinct (phase2 algorithmic)",
        }

    # ======================================================================
    # Level 0 -- open-addressing hash set (the original skeleton).
    # ======================================================================
    if complexity == 0:
        EMPTY = -1

        def ref(seed):
            s = ((seed % mod) + mod) % mod
            table = [EMPTY] * cap
            count = 0
            for i in range(n):
                v = value_at(s, i)
                h = (v * 2654435761) % cap
                for probe in range(cap):
                    slot = (h + probe) % cap
                    if table[slot] == EMPTY:
                        table[slot] = v
                        count += 1
                        break
                    if table[slot] == v:
                        break
            return count

        code = (
            "#include <stddef.h>\n\n"
            "/* Insert v into an open-addressing (linear-probe) hash set of capacity\n"
            "   cap; -1 marks an empty slot. Returns 1 if v was newly inserted, 0 if\n"
            "   it was already present. */\n"
            "static int set_insert_%d(int *table, size_t cap, int v) {\n" % idx +
            "    size_t h = ((size_t)((unsigned)v * 2654435761u)) %% cap;\n"
            "    for (size_t probe = 0; probe < cap; ++probe) {\n"
            "        size_t slot = (h + probe) %% cap;\n"
            "        if (table[slot] == -1) { table[slot] = v; return 1; }\n"
            "        if (table[slot] == v) { return 0; }\n"
            "    }\n"
            "    return 0;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
            "    int table[%d];\n" % cap +
            "    for (size_t i = 0; i < %d; ++i) table[i] = -1;\n" % cap +
            "    int count = 0;\n"
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int a = (s + (int)i) %% %d;\n" % mod +
            "        int b = (s + 2 * (int)i + 1) %% %d;\n" % mod +
            "        int v = (a * b) %% %d;\n" % mod +
            "        count += set_insert_%d(table, %d, v);\n" % (idx, cap) +
            "    }\n"
            "    return count;\n"
            "}\n"
        )
        reasoning = (
            "f_%d normalizes the seed to a residue s in [0, %d) then derives a %d-element array "
            "where element i is (a*b)%%%d with a=(s+i)%%%d and b=(s+2i+1)%%%d; both factors are "
            "first reduced below %d so the product stays well under INT_MAX (SEI CERT INT32-C: no "
            "signed overflow), and the count is capped by the array length. Each value is inserted "
            "into a fixed-capacity open-addressing hash set using linear probing with a -1 empty "
            "sentinel, counting only newly-inserted distinct values; the unsigned multiplicative "
            "hash wraps modulo 2^N per ISO C11 6.2.5p9 and slot equality uses 6.5.9 comparison. "
            "Distinct seeds map to distinct value-multisets, so the returned distinct-count "
            "discriminates against any constant-return stub."
            % (idx, mod, n, mod, mod, mod, mod)
        )
        instruction = (
            "Implement int %s(int seed): normalize s=((seed%%%d)+%d)%%%d, build a %d-int array "
            "where element i is ((s+i)%%%d * (s+2*i+1)%%%d)%%%d, insert each value into an "
            "open-addressing hash set (capacity %d, linear probing, -1 = empty), and return the "
            "number of distinct values."
            % (fn, mod, mod, mod, n, mod, mod, mod, cap)
        )
        return assemble(code, ref, reasoning, instruction)

    # ======================================================================
    # Level 1 -- filter (keep even) -> insertion sort -> adjacent-compare dedup.
    # Structurally distinct: a multi-STAGE pipeline (extra filter pass + a sort
    # pass + a linear dedup scan) instead of a single hash-set insert loop.
    # ======================================================================
    if complexity == 1:

        def ref(seed):
            s = ((seed % mod) + mod) % mod
            # Stage 1: derive then filter (keep even values only).
            kept = [value_at(s, i) for i in range(n) if value_at(s, i) % 2 == 0]
            # Stage 2: insertion sort the kept values ascending.
            buf = list(kept)
            for i in range(1, len(buf)):
                key = buf[i]
                j = i - 1
                while j >= 0 and buf[j] > key:
                    buf[j + 1] = buf[j]
                    j -= 1
                buf[j + 1] = key
            # Stage 3: adjacent-compare dedup count over the sorted buffer.
            count = 0
            for i in range(len(buf)):
                if i == 0 or buf[i] != buf[i - 1]:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n\n"
            "/* In-place ascending insertion sort of the first len ints of buf. */\n"
            "static void isort_%d(int *buf, size_t len) {\n" % idx +
            "    for (size_t i = 1; i < len; ++i) {\n"
            "        int key = buf[i];\n"
            "        size_t j = i;\n"
            "        while (j > 0 && buf[j - 1] > key) { buf[j] = buf[j - 1]; --j; }\n"
            "        buf[j] = key;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
            "    int kept[%d];\n" % n +
            "    size_t len = 0;\n"
            "    /* Stage 1: derive bounded values, keep only the even ones. */\n"
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int a = (s + (int)i) %% %d;\n" % mod +
            "        int b = (s + 2 * (int)i + 1) %% %d;\n" % mod +
            "        int v = (a * b) %% %d;\n" % mod +
            "        if (v %% 2 == 0) { kept[len++] = v; }\n"
            "    }\n"
            "    /* Stage 2: sort the kept values ascending. */\n"
            "    isort_%d(kept, len);\n" % idx +
            "    /* Stage 3: count distinct via adjacent comparison on the sorted run. */\n"
            "    int count = 0;\n"
            "    for (size_t i = 0; i < len; ++i) {\n"
            "        if (i == 0 || kept[i] != kept[i - 1]) { ++count; }\n"
            "    }\n"
            "    return count;\n"
            "}\n"
        )
        reasoning = (
            "f_%d normalizes the seed to s in [0, %d) and derives the same %d bounded values "
            "element i = ((s+i)%%%d * (s+2i+1)%%%d)%%%d (both factors reduced below %d, so the "
            "product is well under INT_MAX -- SEI CERT INT32-C, no signed overflow). It then runs a "
            "three-stage pipeline: stage 1 filters the derived values keeping only the even ones; "
            "stage 2 insertion-sorts the kept buffer ascending (ISO C11 6.5.8 ordered comparison); "
            "stage 3 counts distinct values by an adjacent-difference scan over the now-sorted run, "
            "which is exact because equal values are contiguous after sorting. The running count is "
            "bounded by the array length. Distinct seeds yield distinct kept-multisets, so the "
            "returned count discriminates against any constant-return stub."
            % (idx, mod, n, mod, mod, mod, mod)
        )
        instruction = (
            "Implement int %s(int seed): normalize s=((seed%%%d)+%d)%%%d, derive %d values "
            "v_i=((s+i)%%%d * (s+2*i+1)%%%d)%%%d, KEEP only the even ones, insertion-sort the kept "
            "buffer ascending, then return the number of distinct values via an adjacent-compare "
            "scan over the sorted run."
            % (fn, mod, mod, mod, n, mod, mod, mod)
        )
        return assemble(code, ref, reasoning, instruction)

    # ======================================================================
    # Level 2 -- struct array {value, tag}; count distinct (value,tag) PAIRS by an
    # O(n^2) "seen before?" back-scan. Structurally distinct: a richer data
    # structure (struct), a helper computing a second field, and a different
    # distinct algorithm (pairwise back-scan, no table, two dimensions).
    # ======================================================================
    if complexity == 2:

        def tag_of(v):
            # Second dimension: a small bounded category derived from the value.
            return (v % 3) + (1 if v % 2 == 0 else 0)

        def ref(seed):
            s = ((seed % mod) + mod) % mod
            items = []  # list of (value, tag)
            for i in range(n):
                v = value_at(s, i)
                items.append((v, tag_of(v)))
            count = 0
            for i in range(n):
                seen = False
                for j in range(i):
                    if items[j][0] == items[i][0] and items[j][1] == items[i][1]:
                        seen = True
                        break
                if not seen:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n\n"
            "/* A derived item: its bounded value and a small category tag. */\n"
            "struct item_%d { int value; int tag; };\n\n" % idx +
            "/* Category tag derived from a bounded value (0..3). */\n"
            "static int tag_of_%d(int v) {\n" % idx +
            "    return (v %% 3) + (v %% 2 == 0 ? 1 : 0);\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
            "    struct item_%d items[%d];\n" % (idx, n) +
            "    /* Build the struct array: value plus its derived tag. */\n"
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int a = (s + (int)i) %% %d;\n" % mod +
            "        int b = (s + 2 * (int)i + 1) %% %d;\n" % mod +
            "        int v = (a * b) %% %d;\n" % mod +
            "        items[i].value = v;\n"
            "        items[i].tag = tag_of_%d(v);\n" % idx +
            "    }\n"
            "    /* Count distinct (value,tag) PAIRS via an O(n^2) back-scan. */\n"
            "    int count = 0;\n"
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int seen = 0;\n"
            "        for (size_t j = 0; j < i; ++j) {\n"
            "            if (items[j].value == items[i].value &&\n"
            "                items[j].tag == items[i].tag) { seen = 1; break; }\n"
            "        }\n"
            "        if (!seen) { ++count; }\n"
            "    }\n"
            "    return count;\n"
            "}\n"
        )
        reasoning = (
            "f_%d normalizes the seed to s in [0, %d) and builds a %d-element array of structs, each "
            "holding a bounded value ((s+i)%%%d * (s+2i+1)%%%d)%%%d (both factors reduced below %d, "
            "so the product is far under INT_MAX -- SEI CERT INT32-C) and a derived category tag "
            "(v%%3)+(v even ? 1 : 0) in 0..3. It then counts the number of distinct (value,tag) PAIRS "
            "over two dimensions using an O(n^2) back-scan: an element is counted only if no earlier "
            "element shares both fields (ISO C11 6.5.9 field equality), so no auxiliary table is "
            "needed and the count is bounded by the array length. Distinct seeds produce distinct "
            "pair-multisets, so the count discriminates against any constant-return stub."
            % (idx, mod, n, mod, mod, mod, mod)
        )
        instruction = (
            "Implement int %s(int seed): normalize s=((seed%%%d)+%d)%%%d, build a %d-element array of "
            "structs each with value v=((s+i)%%%d * (s+2*i+1)%%%d)%%%d and tag (v%%3)+(v even?1:0), "
            "then return the number of distinct (value,tag) pairs counted by an O(n^2) back-scan "
            "(an element is new iff no earlier element shares both fields)."
            % (fn, mod, mod, mod, n, mod, mod, mod)
        )
        return assemble(code, ref, reasoning, instruction)

    # ======================================================================
    # Level 3 -- malloc'd singly-linked list; count distinct values by traversing
    # and probing a malloc'd dynamic "seen" array. Structurally distinct: heap
    # allocation, linked nodes, multiple helpers (push/free), a dynamic auxiliary
    # buffer, and every allocation is freed.
    # ======================================================================
    if complexity == 3:

        def ref(seed):
            s = ((seed % mod) + mod) % mod
            # Build the list (head-insert), then count distinct over a linear scan.
            values = [value_at(s, i) for i in range(n)]  # in build order
            # Head-insertion reverses order; distinct count is order-independent,
            # but mirror the C exactly anyway by walking the reversed sequence.
            chain = list(reversed(values))
            seen = []
            count = 0
            for v in chain:
                if v not in seen:
                    seen.append(v)
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "/* Singly-linked list node holding one bounded value. */\n"
            "struct node_%d { int value; struct node_%d *next; };\n\n" % (idx, idx) +
            "/* Head-insert v onto the list; returns the new head, or the old head\n"
            "   unchanged on allocation failure. */\n"
            "static struct node_%d *push_%d(struct node_%d *head, int v) {\n" % (idx, idx, idx) +
            "    struct node_%d *node = malloc(sizeof *node);\n" % idx +
            "    if (node == NULL) { return head; }\n"
            "    node->value = v;\n"
            "    node->next = head;\n"
            "    return node;\n"
            "}\n\n"
            "/* Free the whole chain. */\n"
            "static void free_list_%d(struct node_%d *head) {\n" % (idx, idx) +
            "    while (head != NULL) {\n"
            "        struct node_%d *next = head->next;\n" % idx +
            "        free(head);\n"
            "        head = next;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
            "    /* Build a linked list of the derived bounded values. */\n"
            "    struct node_%d *head = NULL;\n" % idx +
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int a = (s + (int)i) %% %d;\n" % mod +
            "        int b = (s + 2 * (int)i + 1) %% %d;\n" % mod +
            "        int v = (a * b) %% %d;\n" % mod +
            "        head = push_%d(head, v);\n" % idx +
            "    }\n"
            "    /* Dynamic 'seen' array; count distinct values over a list traversal. */\n"
            "    int *seen = malloc(%d * sizeof *seen);\n" % n +
            "    if (seen == NULL) { free_list_%d(head); return -1; }\n" % idx +
            "    size_t seen_len = 0;\n"
            "    int count = 0;\n"
            "    for (struct node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
            "        int found = 0;\n"
            "        for (size_t k = 0; k < seen_len; ++k) {\n"
            "            if (seen[k] == cur->value) { found = 1; break; }\n"
            "        }\n"
            "        if (!found) { seen[seen_len++] = cur->value; ++count; }\n"
            "    }\n"
            "    free(seen);\n"
            "    free_list_%d(head);\n" % idx +
            "    return count;\n"
            "}\n"
        )
        reasoning = (
            "f_%d normalizes the seed to s in [0, %d), then builds a malloc'd singly-linked list by "
            "head-inserting %d bounded values v=((s+i)%%%d * (s+2i+1)%%%d)%%%d (both factors reduced "
            "below %d, so the product is far under INT_MAX -- SEI CERT INT32-C, no signed overflow). "
            "It counts distinct values by traversing the list and probing a malloc'd dynamic 'seen' "
            "array of capacity %d (exactly the node count, so it never overflows): a value is counted "
            "only if it is not already present (ISO C11 6.5.9 equality). Allocation failures fail "
            "closed (push leaves the head unchanged; the seen-array path frees the list and returns "
            "-1, per SEI CERT MEM52-C), and BOTH the seen array and the entire list are freed before "
            "return (no leak -- SEI CERT MEM31-C). Head-insertion only reverses traversal order, "
            "which does not change the distinct count. Distinct seeds give distinct value-multisets, "
            "so the count discriminates against any constant-return stub."
            % (idx, mod, n, mod, mod, mod, mod, n)
        )
        instruction = (
            "Implement int %s(int seed): normalize s=((seed%%%d)+%d)%%%d, head-insert %d derived "
            "values v=((s+i)%%%d * (s+2*i+1)%%%d)%%%d into a malloc'd singly-linked list, then count "
            "distinct values by traversing the list against a malloc'd dynamic 'seen' array. Free "
            "every allocation before returning the distinct count."
            % (fn, mod, mod, mod, n, mod, mod, mod)
        )
        return assemble(code, ref, reasoning, instruction)
