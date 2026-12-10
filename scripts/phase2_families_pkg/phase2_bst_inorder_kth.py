"""Complexity-tiered phase2 family: BST inorder k-th and structurally distinct variants.

`phase2_bst_inorder_kth(idx, complexity=0)` returns a strict-C quadruplet. Four
complexity levels share the *topic* (a seed-derived integer sequence reduced to a
scalar) but are deliberately DIFFERENT PROGRAM SKELETONS so a single topic yields
four genuinely distinct training programs (defeats "1 skeleton per topic"):

  level 0  malloc'd struct-node BST: insert -> recursive inorder fill -> return k-th
           (the original implementation, unchanged in shape).
  level 1  BST as in L0, PLUS a post-traversal FILTER stage: inorder into an array,
           keep only keys with even parity, return the k-th of the *filtered* run.
  level 2  NO tree at all -- array pipeline: fill -> insertion sort -> dedup-in-place
           -> select k-th of the deduped prefix (sort THEN dedup THEN select).
  level 3  malloc'd singly-LINKED list built in sorted order (ordered insert), then a
           SECOND traversal that folds a bounded running value, returning that fold.

Every level passes the real gate: self-complete warning-clean ISO C11
(-std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer + ASan/UBSan), entry fn
`f_{idx}` with int `seed`, SCALAR return, >=3 asserts with >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C, F6-overflow-safe (every
value bounded in a small modular domain, no two-parameter multiply, no unbounded
accumulation), and frees every malloc.
"""


def phase2_bst_inorder_kth(idx, complexity=0):
    """Seed-derived integer sequence -> scalar, in one of four distinct skeletons.

    Args:
      idx: family index; selects the entry-fn name `f_{idx}` and the per-instance
        constants (sequence length, modular step/offset, key domain, rank).
      complexity: 0..3 (clamped). Higher = a more elaborate, structurally distinct
        program (extra stages / different data structure / second traversal).

    Returns:
      A strict-C quadruplet dict {instruction, reasoning, code, testbench, topic}.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 7 + (idx % 5)            # 7..11 values
    mul = 3 + (idx % 7)         # 3..9 step
    add = idx % 11              # 0..10 offset
    mod = 40 + (idx % 30)       # 40..69 value domain (values in [0, mod))
    k = idx % n                 # 0-based rank (always < n)

    seeds = [4, 19, 53, 6]

    if complexity == 0:
        return _level0(fn, idx, n, mul, add, mod, k, seeds)
    if complexity == 1:
        return _level1(fn, idx, n, mul, add, mod, k, seeds)
    if complexity == 2:
        return _level2(fn, idx, n, mul, add, mod, k, seeds)
    return _level3(fn, idx, n, mul, add, mod, k, seeds)


def _testbench(fn, seeds, exps):
    """Build the discriminating testbench (>=3 asserts, >=2 distinct expecteds)."""
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    return (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )


def _emit_bst_insert(idx):
    """Emit an ownership-preserving BST insert that reports allocation failure."""
    return (
        "static int bst_insert_%d(struct node **link, int key) {\n" % idx +
        "    if (*link == NULL) {\n"
        "        struct node *fresh = malloc(sizeof *fresh);\n"
        "        if (fresh == NULL) return 0;\n"
        "        fresh->key = key;\n"
        "        fresh->left = NULL;\n"
        "        fresh->right = NULL;\n"
        "        *link = fresh;\n"
        "        return 1;\n"
        "    }\n"
        "    if (key < (*link)->key) {\n"
        "        return bst_insert_%d(&(*link)->left, key);\n" % idx +
        "    }\n"
        "    return bst_insert_%d(&(*link)->right, key);\n" % idx +
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0: malloc'd struct-node BST, recursive inorder, return k-th.          #
# --------------------------------------------------------------------------- #
def _level0(fn, idx, n, mul, add, mod, k, seeds):
    def ref(seed):
        base = ((seed % mod) + mod) % mod
        keys = [(base + i * mul + add) % mod for i in range(n)]
        keys.sort()  # BST inorder == sorted, duplicates kept
        return keys[k]

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct node {\n"
        "    int key;\n"
        "    struct node *left;\n"
        "    struct node *right;\n"
        "};\n\n" +
        _emit_bst_insert(idx) +
        "static void bst_inorder_%d(const struct node *root, int *out, size_t *pos) {\n" % idx +
        "    if (root == NULL) return;\n"
        "    bst_inorder_%d(root->left, out, pos);\n" % idx +
        "    out[*pos] = root->key;\n"
        "    *pos += 1;\n"
        "    bst_inorder_%d(root->right, out, pos);\n" % idx +
        "}\n\n"
        "static void bst_free_%d(struct node *root) {\n" % idx +
        "    if (root == NULL) return;\n"
        "    bst_free_%d(root->left);\n" % idx +
        "    bst_free_%d(root->right);\n" % idx +
        "    free(root);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    struct node *root = NULL;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int key = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if (!bst_insert_%d(&root, key)) {\n" % idx +
        "            bst_free_%d(root);\n" % idx +
        "            return -2;\n"
        "        }\n"
        "    }\n"
        "    int sorted[%d];\n" % n +
        "    size_t pos = 0;\n"
        "    bst_inorder_%d(root, sorted, &pos);\n" % idx +
        "    int result = sorted[%d];\n" % k +
        "    bst_free_%d(root);\n" % idx +
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d normalizes the seed into [0, %d) and derives %d keys via a bounded modular "
        "map (every key in [0, %d), so per SEI CERT INT32-C no signed overflow can occur), "
        "inserts each into a malloc'd struct-node BST, then per ISO C11 6.5.2.3 traverses "
        "the tree members left/key/right (inorder) to fill a sorted array and returns the "
        "k-th element (k=%d); a post-order walk frees every node. Allocation failure returns "
        "the distinct sentinel -2 after freeing the still-owned partial tree. Distinct seeds yield "
        "distinct sorted sequences, so the testbench discriminates against any constant stub."
        % (idx, mod, n, mod, k)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): normalize seed into [0,%d), generate %d keys "
            "key_i=((seed%%%d)+%d+i*%d+%d)%%%d, insert them into a binary search tree of "
            "malloc'd nodes, inorder-traverse into a sorted array, free every node, and "
            "return the element at 0-based rank %d; return -2 on allocation failure."
            % (fn, mod, n, mod, mod, mul, add, mod, k)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _testbench(fn, seeds, exps),
        "topic": "bst inorder kth (phase2 algorithmic)",
    }


# --------------------------------------------------------------------------- #
# Level 1: BST + inorder, THEN a parity FILTER stage, return k-th of filtered.#
# --------------------------------------------------------------------------- #
def _level1(fn, idx, n, mul, add, mod, k, seeds):
    def ref(seed):
        base = ((seed % mod) + mod) % mod
        keys = [(base + i * mul + add) % mod for i in range(n)]
        keys.sort()
        filtered = [v for v in keys if v % 2 == 0]  # keep even-valued keys
        if not filtered:
            return -1
        return filtered[k % len(filtered)]

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct node {\n"
        "    int key;\n"
        "    struct node *left;\n"
        "    struct node *right;\n"
        "};\n\n" +
        _emit_bst_insert(idx) +
        "static void bst_inorder_%d(const struct node *root, int *out, size_t *pos) {\n" % idx +
        "    if (root == NULL) return;\n"
        "    bst_inorder_%d(root->left, out, pos);\n" % idx +
        "    out[*pos] = root->key;\n"
        "    *pos += 1;\n"
        "    bst_inorder_%d(root->right, out, pos);\n" % idx +
        "}\n\n"
        "static void bst_free_%d(struct node *root) {\n" % idx +
        "    if (root == NULL) return;\n"
        "    bst_free_%d(root->left);\n" % idx +
        "    bst_free_%d(root->right);\n" % idx +
        "    free(root);\n"
        "}\n\n"
        "static size_t keep_even_%d(const int *in, size_t len, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        if (in[i] %% 2 == 0) {\n"
        "            out[w] = in[i];\n"
        "            w += 1;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    struct node *root = NULL;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int key = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if (!bst_insert_%d(&root, key)) {\n" % idx +
        "            bst_free_%d(root);\n" % idx +
        "            return -2;\n"
        "        }\n"
        "    }\n"
        "    int sorted[%d];\n" % n +
        "    size_t pos = 0;\n"
        "    bst_inorder_%d(root, sorted, &pos);\n" % idx +
        "    bst_free_%d(root);\n" % idx +
        "    int filtered[%d];\n" % n +
        "    size_t fcount = keep_even_%d(sorted, pos, filtered);\n" % idx +
        "    if (fcount == 0) {\n"
        "        return -1;\n"
        "    }\n"
        "    size_t rank = (size_t)%d %% fcount;\n" % k +
        "    return filtered[rank];\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds the same malloc'd struct-node BST as the base variant (keys in [0, %d), "
        "so per SEI CERT INT32-C no signed overflow), inorder-traverses it (ISO C11 6.5.2.3) "
        "into a sorted array and frees the tree, then runs a SECOND STAGE: a filter pass keeps "
        "only even-valued keys, and the function returns the (k mod count)-th even key, or -1 "
        "if none are even (k=%d). Allocation failure returns the distinct sentinel -2 after freeing "
        "the still-owned "
        "partial tree. The extra filter stage changes the result relative to the "
        "unfiltered k-th, and distinct seeds yield distinct filtered sequences, so the testbench "
        "discriminates against any constant stub."
        % (idx, mod, k)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): normalize seed into [0,%d), generate %d keys "
            "key_i=((seed%%%d)+%d+i*%d+%d)%%%d, insert them into a BST of malloc'd nodes, "
            "inorder-traverse into a sorted array and free the tree, then keep only the "
            "even-valued keys and return the element at rank (%d mod count) of that filtered "
            "run (-1 if no key is even, or -2 on allocation failure)."
            % (fn, mod, n, mod, mod, mul, add, mod, k)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _testbench(fn, seeds, exps),
        "topic": "bst inorder kth (phase2 algorithmic)",
    }


# --------------------------------------------------------------------------- #
# Level 2: array pipeline -- fill -> insertion sort -> dedup -> select k-th.  #
# --------------------------------------------------------------------------- #
def _level2(fn, idx, n, mul, add, mod, k, seeds):
    def ref(seed):
        base = ((seed % mod) + mod) % mod
        vals = [(base + i * mul + add) % mod for i in range(n)]
        vals.sort()
        # dedup adjacent (in-place compaction of a sorted run)
        uniq = []
        for v in vals:
            if not uniq or uniq[-1] != v:
                uniq.append(v)
        return uniq[k % len(uniq)]

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static void insertion_sort_%d(int *a, size_t len) {\n" % idx +
        "    for (size_t i = 1; i < len; ++i) {\n"
        "        int key = a[i];\n"
        "        size_t j = i;\n"
        "        while (j > 0 && a[j - 1] > key) {\n"
        "            a[j] = a[j - 1];\n"
        "            j -= 1;\n"
        "        }\n"
        "        a[j] = key;\n"
        "    }\n"
        "}\n\n"
        "static size_t dedup_sorted_%d(int *a, size_t len) {\n" % idx +
        "    if (len == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    size_t w = 1;\n"
        "    for (size_t i = 1; i < len; ++i) {\n"
        "        if (a[i] != a[w - 1]) {\n"
        "            a[w] = a[i];\n"
        "            w += 1;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        vals[i] = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
        "    insertion_sort_%d(vals, %d);\n" % (idx, n) +
        "    size_t ucount = dedup_sorted_%d(vals, %d);\n" % (idx, n) +
        "    size_t rank = (size_t)%d %% ucount;\n" % k +
        "    return vals[rank];\n"
        "}\n"
    )

    reasoning = (
        "f_%d takes a pure-array pipeline (no tree, no malloc): it normalizes the seed into "
        "[0, %d), fills a fixed array with %d bounded modular values (each in [0, %d), so per "
        "SEI CERT INT32-C no signed overflow), sorts it in place with insertion sort, then "
        "compacts adjacent duplicates (dedup of a sorted run) and returns the value at rank "
        "(k mod unique-count) of the deduped prefix (k=%d). Three composed stages -- sort, "
        "dedup, select -- distinguish this from the tree variant, and distinct seeds yield "
        "distinct deduped sequences so the testbench discriminates against any constant stub."
        % (idx, mod, n, mod, k)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): normalize seed into [0,%d), fill an array of %d "
            "values val_i=((seed%%%d)+%d+i*%d+%d)%%%d, sort it with insertion sort, remove "
            "adjacent duplicates in place, and return the element at rank (%d mod unique-count) "
            "of the deduped prefix."
            % (fn, mod, n, mod, mod, mul, add, mod, k)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _testbench(fn, seeds, exps),
        "topic": "bst inorder kth (phase2 algorithmic)",
    }


# --------------------------------------------------------------------------- #
# Level 3: malloc'd sorted singly-LINKED list, SECOND traversal folds value.  #
# --------------------------------------------------------------------------- #
def _level3(fn, idx, n, mul, add, mod, k, seeds):
    def ref(seed):
        base = ((seed % mod) + mod) % mod
        vals = [(base + i * mul + add) % mod for i in range(n)]
        # ordered insert into a list == sorted ascending (duplicates kept,
        # new equal element goes AFTER existing equals to match C insert).
        ordered = sorted(vals)
        # second traversal: fold a bounded running value over the first (k+1) nodes,
        # acc stays in [0, mod) by reduction each step (no unbounded accumulation).
        acc = 0
        for i in range(k + 1):
            acc = (acc + ordered[i]) % mod
        return acc

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct lnode {\n"
        "    int val;\n"
        "    struct lnode *next;\n"
        "};\n\n"
        "static int ordered_insert_%d(struct lnode **head, int val) {\n" % idx +
        "    struct lnode *fresh = malloc(sizeof *fresh);\n"
        "    if (fresh == NULL) return 0;\n"
        "    fresh->val = val;\n"
        "    fresh->next = NULL;\n"
        "    if (*head == NULL || val < (*head)->val) {\n"
        "        fresh->next = *head;\n"
        "        *head = fresh;\n"
        "        return 1;\n"
        "    }\n"
        "    struct lnode *cur = *head;\n"
        "    while (cur->next != NULL && cur->next->val <= val) {\n"
        "        cur = cur->next;\n"
        "    }\n"
        "    fresh->next = cur->next;\n"
        "    cur->next = fresh;\n"
        "    return 1;\n"
        "}\n\n"
        "static int fold_prefix_%d(const struct lnode *head, size_t count, int m) {\n" % idx +
        "    int acc = 0;\n"
        "    const struct lnode *cur = head;\n"
        "    for (size_t i = 0; i < count && cur != NULL; ++i) {\n"
        "        acc = (acc + cur->val) %% m;\n"
        "        cur = cur->next;\n"
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "static void list_free_%d(struct lnode *head) {\n" % idx +
        "    while (head != NULL) {\n"
        "        struct lnode *next = head->next;\n"
        "        free(head);\n"
        "        head = next;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    struct lnode *head = NULL;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int val = (base + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if (!ordered_insert_%d(&head, val)) {\n" % idx +
        "            list_free_%d(head);\n" % idx +
        "            return -2;\n"
        "        }\n"
        "    }\n"
        "    int result = fold_prefix_%d(head, %d, %d);\n" % (idx, k + 1, mod) +
        "    list_free_%d(head);\n" % idx +
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a malloc'd singly-LINKED list by ORDERED insertion (each new value spliced "
        "into its sorted position, duplicates kept), so the list is sorted ascending; values are "
        "bounded in [0, %d) (per SEI CERT INT32-C no signed overflow). A SECOND traversal then "
        "folds a running sum over the first (k+1) nodes, reducing modulo %d at every step so the "
        "accumulator never grows unbounded, and returns that fold (k=%d). Every node is freed by "
        "a linear walk; allocation failure returns the distinct sentinel -2 after freeing the "
        "still-owned partial list. "
        "The linked structure, ordered insert, and modular fold make this a "
        "distinct program, and distinct seeds yield distinct folds so the testbench discriminates."
        % (idx, mod, mod, k)
    )

    return {
        "instruction": (
            "Implement int %s(int seed): normalize seed into [0,%d), generate %d values "
            "val_i=((seed%%%d)+%d+i*%d+%d)%%%d, insert each into a singly-linked list of "
            "malloc'd nodes kept in ascending order, then traverse the list a second time "
            "folding acc=(acc+val)%%%d over the first %d nodes, free every node, and return acc; "
            "return -2 on allocation failure."
            % (fn, mod, n, mod, mod, mul, add, mod, mod, k + 1)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": _testbench(fn, seeds, exps),
        "topic": "bst inorder kth (phase2 algorithmic)",
    }
