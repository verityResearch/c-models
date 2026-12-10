def phase2_bst_height(idx, complexity=0):
    """Insert seed-derived key(s) into binary search tree(s); return a bounded scalar.

    COMPLEXITY-TIERED. Four STRUCTURALLY DISTINCT skeletons share the topic
    "BST height" but are genuinely different programs (not just different
    constants):

      * complexity 0 -- the baseline: insert N bounded keys into one BST and
        return height*100 + normalized_seed (insert / height / free helpers).
      * complexity 1 -- adds a PRE-PROCESSING FILTER STAGE: keys are first
        sieved into a stack array (only those passing a parity predicate are
        kept), then the survivors are inserted; the return composes the height
        with the kept-count and normalized seed. New array + filter loop ->
        different shape.
      * complexity 2 -- adds a SECOND TRAVERSAL with a RICHER DATA STRUCTURE: a
        ring-buffer queue drives a breadth-first (level-order) walk that finds
        the maximum level width; the scalar return composes height and width.
      * complexity 3 -- COMPOSES TWO BSTs: two interleaved key streams build two
        trees; both heights are taken, then an in-order membership cross-check
        counts shared keys. More helpers, two roots, a search step.

    Every level is self-complete warning-clean ISO C11, returns a scalar from
    ``f_{idx}(int seed)``, discriminates via >=3 asserts with >=2 distinct
    expected values from a Python oracle that mirrors the C exactly, is
    F6-overflow-safe (all keys bounded in [0, mod), no two-param multiply, no
    unbounded accumulation), and frees every malloc'd node.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


def _pick_discriminating_seeds(ref, preferred):
    """Keep five deterministic assertions while guaranteeing two outputs."""
    expected = [ref(seed) for seed in preferred]
    if len(set(expected)) >= 2:
        return preferred, expected

    base = preferred[0]
    base_expected = expected[0]
    candidates = list(preferred[1:]) + list(range(-64, 129))
    alternate = next(
        (
            seed
            for seed in candidates
            if seed != base and ref(seed) != base_expected
        ),
        None,
    )
    if alternate is None:
        raise ValueError("BST-height parameters produce a constant function")

    seeds = [base, alternate]
    for seed in candidates:
        if seed not in seeds:
            seeds.append(seed)
        if len(seeds) == 5:
            break
    return seeds, [ref(seed) for seed in seeds]


def _emit_insert(idx):
    """Emit a duplicate-aware, ownership-preserving BST insertion helper."""
    return (
        "static int insert_%d(struct node_%d **link, int k) {\n" % (idx, idx) +
        "    if (*link == NULL) {\n"
        "        struct node_%d *t = malloc(sizeof *t);\n" % idx +
        "        if (t == NULL) return 0;\n"
        "        t->key = k;\n"
        "        t->left = NULL;\n"
        "        t->right = NULL;\n"
        "        *link = t;\n"
        "        return 1;\n"
        "    }\n"
        "    if (k < (*link)->key) {\n"
        "        return insert_%d(&(*link)->left, k);\n" % idx +
        "    }\n"
        "    if (k > (*link)->key) {\n"
        "        return insert_%d(&(*link)->right, k);\n" % idx +
        "    }\n"
        "    return 1;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: one BST, encode height plus normalized seed.
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n = 8 + (idx % 5)            # 8..12 insertions
    mul = 1 + (idx % 7)          # 1..7
    add = idx % 11               # 0..10
    mod = 13 + (idx % 7)         # 13..19 distinct-key ceiling (bounds height)

    def ref(seed):
        keys, left, right = [], [], []

        def insert(r, k):
            if r == -1:
                keys.append(k)
                left.append(-1)
                right.append(-1)
                return len(keys) - 1
            if k < keys[r]:
                left[r] = insert(left[r], k)
            elif k > keys[r]:
                right[r] = insert(right[r], k)
            return r

        root = -1
        for i in range(n):
            k = ((seed % mod) + i * mul + add) % mod
            root = insert(root, k)

        def height(r):
            if r == -1:
                return 0
            lh = height(left[r])
            rh = height(right[r])
            return 1 + (lh if lh > rh else rh)

        return height(root) * 100 + seed % mod

    seeds, exps = _pick_discriminating_seeds(ref, [3, 17, 42, 8, 1])

    code = (
        "#include <stdlib.h>\n"
        "#include <stddef.h>\n\n"
        "struct node_%d {\n" % idx +
        "    int key;\n"
        "    struct node_%d *left;\n" % idx +
        "    struct node_%d *right;\n" % idx +
        "};\n\n" +
        _emit_insert(idx) +
        "static int height_%d(const struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return 0;\n"
        "    int lh = height_%d(r->left);\n" % idx +
        "    int rh = height_%d(r->right);\n" % idx +
        "    return 1 + (lh > rh ? lh : rh);\n"
        "}\n\n"
        "static void free_%d(struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return;\n"
        "    free_%d(r->left);\n" % idx +
        "    free_%d(r->right);\n" % idx +
        "    free(r);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = seed %% %d;\n" % mod +
        "    if (base < 0) base += %d;\n" % mod +
        "    struct node_%d *root = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int k = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if (!insert_%d(&root, k)) {\n" % idx +
        "            free_%d(root);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    int h = height_%d(root);\n" % idx +
        "    free_%d(root);\n" % idx +
        "    return (int)((unsigned int)h * 100U + (unsigned int)base);\n"
        "}\n"
    )

    reasoning = (
        "f_%d floor-normalizes the seed once into [0, %d), then builds a binary search tree by "
        "inserting %d derived keys, each bounded in [0, %d) by a modular map so per SEI CERT "
        "INT32-C no signed-integer overflow can occur "
        "(the height is likewise bounded by the count of distinct keys). Insertion compares keys "
        "with ISO C11 6.5.8 relational operators, duplicates are ignored, the height is the longest "
        "root-to-leaf path, and the return height*100 + normalized_seed preserves both the structural "
        "result and a bounded seed witness. Every malloc'd node is released in a post-order free traversal per "
        "SEI CERT MEM31-C. Allocation failure returns -1 after freeing the still-owned partial tree. "
        "The selected normalized seeds differ in the low-order witness field, while the height stays "
        "load-bearing in the high-order field, so the testbench discriminates against a constant stub."
        % (idx, mod, n, mod)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): floor-normalize seed into [0,%d), then insert %d keys "
            "(base+i*%d+%d)%%%d (i=0..%d) "
            "into a binary search tree (ignoring duplicates), compute its height (longest "
            "root-to-leaf path, empty tree = 0), return height*100 + normalized_seed, and free every node."
            % (fn, mod, n, mul, add, mod, n - 1)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _make_testbench(fn, seeds, exps),
        "topic": "bst height (phase2 algorithmic, complexity 0)",
    }


# --------------------------------------------------------------------------- #
# Level 1 -- add a pre-processing FILTER STAGE before insertion.
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n = 10 + (idx % 5)           # 10..14 candidate keys
    mul = 2 + (idx % 6)          # 2..7
    add = idx % 13               # 0..12
    mod = 17 + (idx % 6)         # 17..22 distinct-key ceiling
    par = idx % 2               # parity to keep: 0 -> even keys, 1 -> odd keys

    def ref(seed):
        # Stage 1: generate candidates, keep only those with (k % 2) == par.
        kept = []
        for i in range(n):
            k = ((seed % mod) + i * mul + add) % mod
            if (k % 2) == par:
                kept.append(k)

        # Stage 2: insert survivors into a BST.
        keys, left, right = [], [], []

        def insert(r, k):
            if r == -1:
                keys.append(k)
                left.append(-1)
                right.append(-1)
                return len(keys) - 1
            if k < keys[r]:
                left[r] = insert(left[r], k)
            elif k > keys[r]:
                right[r] = insert(right[r], k)
            return r

        root = -1
        for k in kept:
            root = insert(root, k)

        def height(r):
            if r == -1:
                return 0
            lh = height(left[r])
            rh = height(right[r])
            return 1 + (lh if lh > rh else rh)

        # Compose height with kept-count; both bounded -> no overflow.
        return height(root) * 10000 + len(kept) * 100 + seed % mod

    seeds, exps = _pick_discriminating_seeds(ref, [5, 19, 44, 6, 2])

    keep_word = "even" if par == 0 else "odd"

    code = (
        "#include <stdlib.h>\n"
        "#include <stddef.h>\n\n"
        "struct node_%d {\n" % idx +
        "    int key;\n"
        "    struct node_%d *left;\n" % idx +
        "    struct node_%d *right;\n" % idx +
        "};\n\n" +
        _emit_insert(idx) +
        "static int height_%d(const struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return 0;\n"
        "    int lh = height_%d(r->left);\n" % idx +
        "    int rh = height_%d(r->right);\n" % idx +
        "    return 1 + (lh > rh ? lh : rh);\n"
        "}\n\n"
        "static void free_%d(struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return;\n"
        "    free_%d(r->left);\n" % idx +
        "    free_%d(r->right);\n" % idx +
        "    free(r);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = seed %% %d;\n" % mod +
        "    if (base < 0) base += %d;\n" % mod +
        "    int kept[%d];\n" % n +
        "    int nkept = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int k = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if ((k %% 2) == %d) {\n" % par +
        "            kept[nkept] = k;\n"
        "            ++nkept;\n"
        "        }\n"
        "    }\n"
        "    struct node_%d *root = NULL;\n" % idx +
        "    for (int j = 0; j < nkept; ++j) {\n"
        "        if (!insert_%d(&root, kept[j])) {\n" % idx +
        "            free_%d(root);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    int h = height_%d(root);\n" % idx +
        "    free_%d(root);\n" % idx +
        "    return (int)((unsigned int)h * 10000U +\n"
        "                 (unsigned int)nkept * 100U + (unsigned int)base);\n"
        "}\n"
    )

    reasoning = (
        "f_%d floor-normalizes the seed once into [0, %d), then runs a two-stage pipeline. Stage "
        "one generates %d derived candidate keys, each bounded in [0, %d) by a modular map (SEI "
        "CERT INT32-C), and FILTERS them, keeping only the "
        "%s keys in a fixed-size stack array. Stage two inserts the survivors into a binary search "
        "tree, ignoring duplicates via ISO C11 6.5.8 relational comparisons. The scalar return "
        "composes the tree height, kept-count, and normalized seed as height*10000 + count*100 + "
        "normalized_seed; every field is small and bounded so no signed overflow is possible. Every malloc'd "
        "node is freed in a post-order traversal per SEI CERT MEM31-C; allocation failure returns -1 "
        "after freeing the still-owned partial tree. The normalized-seed witness guarantees selected "
        "test inputs differ while height and kept-count remain load-bearing, so the testbench discriminates."
        % (idx, mod, n, mod, keep_word)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): floor-normalize seed into [0,%d), generate %d keys "
            "(base+i*%d+%d)%%%d (i=0..%d), keep "
            "only the %s ones, insert the survivors into a binary search tree (ignoring duplicates), "
            "and return height*10000 + kept_count*100 + normalized_seed; free every node."
            % (fn, mod, n, mul, add, mod, n - 1, keep_word)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _make_testbench(fn, seeds, exps),
        "topic": "bst height (phase2 algorithmic, complexity 1)",
    }


# --------------------------------------------------------------------------- #
# Level 2 -- add a SECOND (breadth-first) traversal via a ring-buffer queue.
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n = 9 + (idx % 5)            # 9..13 insertions
    mul = 1 + (idx % 6)          # 1..6
    add = idx % 9               # 0..8
    mod = 15 + (idx % 6)         # 15..20 distinct-key ceiling

    def ref(seed):
        keys, left, right = [], [], []

        def insert(r, k):
            if r == -1:
                keys.append(k)
                left.append(-1)
                right.append(-1)
                return len(keys) - 1
            if k < keys[r]:
                left[r] = insert(left[r], k)
            elif k > keys[r]:
                right[r] = insert(right[r], k)
            return r

        root = -1
        for i in range(n):
            k = ((seed % mod) + i * mul + add) % mod
            root = insert(root, k)

        def height(r):
            if r == -1:
                return 0
            lh = height(left[r])
            rh = height(right[r])
            return 1 + (lh if lh > rh else rh)

        h = height(root)

        # Second traversal: level-order BFS, track the maximum level width.
        max_width = 0
        if root != -1:
            level = [root]
            while level:
                w = len(level)
                if w > max_width:
                    max_width = w
                nxt = []
                for r in level:
                    if left[r] != -1:
                        nxt.append(left[r])
                    if right[r] != -1:
                        nxt.append(right[r])
                level = nxt

        # Compose; both small + bounded -> no overflow.
        return h * 100 + max_width

    seeds, exps = _pick_discriminating_seeds(ref, [4, 21, 40, 7, 3])

    cap = n + 1  # ring-buffer capacity: at most n nodes ever enqueued.

    code = (
        "#include <stdlib.h>\n"
        "#include <stddef.h>\n\n"
        "struct node_%d {\n" % idx +
        "    int key;\n"
        "    struct node_%d *left;\n" % idx +
        "    struct node_%d *right;\n" % idx +
        "};\n\n" +
        _emit_insert(idx) +
        "static int height_%d(const struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return 0;\n"
        "    int lh = height_%d(r->left);\n" % idx +
        "    int rh = height_%d(r->right);\n" % idx +
        "    return 1 + (lh > rh ? lh : rh);\n"
        "}\n\n"
        "static int max_width_%d(struct node_%d *root) {\n" % (idx, idx) +
        "    if (root == NULL) return 0;\n"
        "    struct node_%d *q[%d];\n" % (idx, cap) +
        "    int head = 0, tail = 0, count = 0;\n"
        "    q[tail] = root;\n"
        "    tail = (tail + 1) %% %d;\n" % cap +
        "    ++count;\n"
        "    int best = 0;\n"
        "    while (count > 0) {\n"
        "        int level = count;\n"
        "        if (level > best) best = level;\n"
        "        for (int s = 0; s < level; ++s) {\n"
        "            struct node_%d *cur = q[head];\n" % idx +
        "            head = (head + 1) %% %d;\n" % cap +
        "            --count;\n"
        "            if (cur->left != NULL) {\n"
        "                q[tail] = cur->left;\n"
        "                tail = (tail + 1) %% %d;\n" % cap +
        "                ++count;\n"
        "            }\n"
        "            if (cur->right != NULL) {\n"
        "                q[tail] = cur->right;\n"
        "                tail = (tail + 1) %% %d;\n" % cap +
        "                ++count;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "static void free_%d(struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return;\n"
        "    free_%d(r->left);\n" % idx +
        "    free_%d(r->right);\n" % idx +
        "    free(r);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = seed %% %d;\n" % mod +
        "    if (base < 0) base += %d;\n" % mod +
        "    struct node_%d *root = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int k = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if (!insert_%d(&root, k)) {\n" % idx +
        "            free_%d(root);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    int h = height_%d(root);\n" % idx +
        "    int w = max_width_%d(root);\n" % idx +
        "    free_%d(root);\n" % idx +
        "    return (int)((unsigned int)h * 100U + (unsigned int)w);\n"
        "}\n"
    )

    reasoning = (
        "f_%d floor-normalizes the seed once into [0, %d), then builds a binary search tree from "
        "%d derived keys, each bounded in [0, %d) by a modular map (SEI CERT INT32-C), then "
        "performs TWO traversals. The first is a recursive "
        "depth computation yielding the height (longest root-to-leaf path). The second is a "
        "breadth-first (level-order) walk driven by a fixed-capacity ring-buffer queue that records "
        "the maximum number of nodes on any single level (the tree's width). The scalar return "
        "composes them as height*100 + width; both are small and bounded by the node count, so no "
        "signed overflow can occur. Every malloc'd node is released post-order per SEI CERT MEM31-C; "
        "allocation failure returns -1 after freeing the still-owned partial tree. Distinct seeds "
        "yield distinct tree shapes, hence distinct (height, width) pairs, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, mod, n, mod)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): floor-normalize seed into [0,%d), then insert %d keys "
            "(base+i*%d+%d)%%%d (i=0..%d) into a "
            "binary search tree (ignoring duplicates), compute its height and -- via a level-order "
            "BFS -- the maximum level width, and return height*100 + width; free every node."
            % (fn, mod, n, mul, add, mod, n - 1)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _make_testbench(fn, seeds, exps),
        "topic": "bst height (phase2 algorithmic, complexity 2)",
    }


# --------------------------------------------------------------------------- #
# Level 3 -- COMPOSE TWO BSTs + a cross-tree membership search.
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 8 + (idx % 4)           # 8..11 keys per stream
    mulA = 1 + (idx % 5)        # 1..5
    addA = idx % 7             # 0..6
    mulB = 2 + (idx % 5)        # 2..6
    addB = idx % 11            # 0..10
    mod = 15 + (idx % 6)        # 15..20 distinct-key ceiling

    def ref(seed):
        def build():
            return [], [], []

        def insert(state, r, k):
            keys, left, right = state
            if r == -1:
                keys.append(k)
                left.append(-1)
                right.append(-1)
                return len(keys) - 1
            if k < keys[r]:
                left[r] = insert(state, left[r], k)
            elif k > keys[r]:
                right[r] = insert(state, right[r], k)
            return r

        def height(state, r):
            keys, left, right = state
            if r == -1:
                return 0
            lh = height(state, left[r])
            rh = height(state, right[r])
            return 1 + (lh if lh > rh else rh)

        def contains(state, r, k):
            keys, left, right = state
            while r != -1:
                if k < keys[r]:
                    r = left[r]
                elif k > keys[r]:
                    r = right[r]
                else:
                    return True
            return False

        # Build tree A.
        sa = build()
        rootA = -1
        for i in range(n):
            k = ((seed % mod) + i * mulA + addA) % mod
            rootA = insert(sa, rootA, k)

        # Build tree B.
        sb = build()
        rootB = -1
        for i in range(n):
            k = ((seed % mod) + i * mulB + addB) % mod
            rootB = insert(sb, rootB, k)

        hA = height(sa, rootA)
        hB = height(sb, rootB)

        # Cross-check: count A's distinct keys that also appear in B.
        shared = 0
        for k in sa[0]:  # sa[0] holds A's distinct keys
            if contains(sb, rootB, k):
                shared += 1

        # Compose; all factors small + bounded -> no overflow.
        return hA * 100 + hB * 10 + shared

    seeds, exps = _pick_discriminating_seeds(ref, [6, 23, 41, 9, 2])

    code = (
        "#include <stdlib.h>\n"
        "#include <stddef.h>\n\n"
        "struct node_%d {\n" % idx +
        "    int key;\n"
        "    struct node_%d *left;\n" % idx +
        "    struct node_%d *right;\n" % idx +
        "};\n\n" +
        _emit_insert(idx) +
        "static int height_%d(const struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return 0;\n"
        "    int lh = height_%d(r->left);\n" % idx +
        "    int rh = height_%d(r->right);\n" % idx +
        "    return 1 + (lh > rh ? lh : rh);\n"
        "}\n\n"
        "static int contains_%d(const struct node_%d *r, int k) {\n" % (idx, idx) +
        "    while (r != NULL) {\n"
        "        if (k < r->key) {\n"
        "            r = r->left;\n"
        "        } else if (k > r->key) {\n"
        "            r = r->right;\n"
        "        } else {\n"
        "            return 1;\n"
        "        }\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
        "static int shared_%d(const struct node_%d *a, const struct node_%d *b) {\n" % (idx, idx, idx) +
        "    if (a == NULL) return 0;\n"
        "    int s = contains_%d(b, a->key) ? 1 : 0;\n" % idx +
        "    s += shared_%d(a->left, b);\n" % idx +
        "    s += shared_%d(a->right, b);\n" % idx +
        "    return s;\n"
        "}\n\n"
        "static void free_%d(struct node_%d *r) {\n" % (idx, idx) +
        "    if (r == NULL) return;\n"
        "    free_%d(r->left);\n" % idx +
        "    free_%d(r->right);\n" % idx +
        "    free(r);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = seed %% %d;\n" % mod +
        "    if (base < 0) base += %d;\n" % mod +
        "    struct node_%d *rootA = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int k = (base + (int)i * %d + %d) %% %d;\n" % (mulA, addA, mod) +
        "        if (!insert_%d(&rootA, k)) {\n" % idx +
        "            free_%d(rootA);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    struct node_%d *rootB = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int k = (base + (int)i * %d + %d) %% %d;\n" % (mulB, addB, mod) +
        "        if (!insert_%d(&rootB, k)) {\n" % idx +
        "            free_%d(rootA);\n" % idx +
        "            free_%d(rootB);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    int hA = height_%d(rootA);\n" % idx +
        "    int hB = height_%d(rootB);\n" % idx +
        "    int sh = shared_%d(rootA, rootB);\n" % idx +
        "    free_%d(rootA);\n" % idx +
        "    free_%d(rootB);\n" % idx +
        "    return (int)((unsigned int)hA * 100U +\n"
        "                 (unsigned int)hB * 10U + (unsigned int)sh);\n"
        "}\n"
    )

    reasoning = (
        "f_%d floor-normalizes the seed once into [0, %d), then composes TWO binary search trees. "
        "Tree A is built from %d keys (base+i*%d+%d)%%%d and tree B from %d keys "
        "(base+i*%d+%d)%%%d, every key bounded in [0, %d) by a modular "
        "map (SEI CERT INT32-C). Both heights are computed recursively (longest root-to-leaf path), "
        "then a cross-tree pass walks A and, for each of A's keys, performs an iterative BST search "
        "(ISO C11 6.5.8 comparisons) in B to count shared keys. The scalar return composes the three "
        "small bounded quantities as hA*100 + hB*10 + shared, so no signed overflow can occur. Every "
        "malloc'd node in both trees is released post-order per SEI CERT MEM31-C; allocation failure "
        "returns -1 after freeing both still-owned partial trees. Distinct seeds shift "
        "both streams, so heights and the shared-count vary -- the testbench discriminates against any "
        "constant-return stub."
        % (idx, mod, n, mulA, addA, mod, n, mulB, addB, mod, mod)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): floor-normalize seed into [0,%d), build BST A from %d keys "
            "(base+i*%d+%d)%%%d and BST B from %d keys (base+i*%d+%d)%%%d (ignoring duplicates), "
            "then return hA*100 + hB*10 "
            "+ (count of A's keys also present in B); free every node in both trees."
            % (fn, mod, n, mulA, addA, mod, n, mulB, addB, mod)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _make_testbench(fn, seeds, exps),
        "topic": "bst height (phase2 algorithmic, complexity 3)",
    }


# --------------------------------------------------------------------------- #
# Shared testbench builder.
# --------------------------------------------------------------------------- #
def _make_testbench(fn, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    return (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
