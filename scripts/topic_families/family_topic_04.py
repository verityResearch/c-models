"""Topic family: Data Structures: Binary Search Trees (AVL, Red-Black).

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier builds a binary search tree by inserting a
deterministic, bounded key sequence derived from a single `int seed`, then
returns a scalar int summary of the resulting tree. Self-balancing variants
(AVL, Red-Black) maintain exactly the same BST ordering invariant these tiers
exercise; the tiers add the balance-related machinery (subtree-size
augmentation, height/balance-factor computation, in-order linearization) that
those variants build upon.

  tier 0 -- baseline: insert n keys into an unbalanced BST stored in one
            heap-allocated node arena
            (duplicates ignored), then return the tree HEIGHT in edges via a
            recursive post-order walk. One node struct + iterative insert +
            recursive height + one arena free.

  tier 1 -- + a SECOND traversal stage: build the same BST, then run a recursive
            height walk AND a separate recursive node-count walk, and return
            (height * 100 + count) folded together. Two distinct post-order
            metrics composed into the scalar result.

  tier 2 -- size-AUGMENTED nodes + balance-factor aggregate: each node carries a
            cached subtree `size`, maintained on insert; after building, a single
            recursive pass sums the absolute height-difference (balance factor) of
            every node -- the quantity an AVL tree keeps at most 1 -- and the
            result folds the root size with that imbalance total. A richer node
            record and a second computed quantity.

  tier 3 -- in-order linearization into a heap array + second pass: build the BST,
            recursively flatten it into a malloc'd sorted array (in-order walk),
            then make a strided second pass summing every other element modulo a
            small modulus. The most elaborate: an auxiliary heap buffer, an
            index-threading flatten helper, and a modular fold over the sorted
            sequence.

Every level is self-complete warning-clean ISO C11 under
gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer and clean under
ASan/UBSan, defines its own helpers with idx-suffixed names, has an entry
function named exactly f_{idx}(int seed) returning a scalar int, discriminates
on seed (>=4 asserts, >=2 distinct expected values from a Python oracle that
EXACTLY mirrors the C), is F6-overflow-safe (every key bounded in [0, mod) by a
floored modular map with mod < 1000 and every fold either modular or bounded by
the small fixed node count -- no unguarded two-operand multiply of unbounded
values, no array-sum that can overflow), and pairs every malloc with free on
every path (no leak).
"""


def family_topic_04(idx, complexity=0):
    """Return a verified strict-C BST quadruplet, complexity-tiered.

    Args:
      idx: sample index; parameterizes the entry-fn name f_{idx} and the
        deterministic key constants so every body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct BST
        skeletons, progressively more elaborate.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Number of keys to insert and the per-key modular map parameters. All keys
    # land in [0, mod) with mod < 1000, so no key arithmetic can overflow and the
    # tree shape (and every derived scalar) is bounded by the small fixed count.
    n, add, mod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, add, mod)
    return _level3(idx, fn, n, add, mod)


# --------------------------------------------------------------------------- #
# Shared Python BST oracle building blocks (mirror the C insertion semantics). #
# --------------------------------------------------------------------------- #
class _Node:
    __slots__ = ("key", "left", "right")

    def __init__(self, key):
        self.key = key
        self.left = None
        self.right = None


def _insert(root, key):
    """Standard iterative BST insert; duplicate keys are ignored (C mirrors)."""
    if root is None:
        return _Node(key)
    cur = root
    while True:
        if key < cur.key:
            if cur.left is None:
                cur.left = _Node(key)
                return root
            cur = cur.left
        elif key > cur.key:
            if cur.right is None:
                cur.right = _Node(key)
                return root
            cur = cur.right
        else:
            return root  # duplicate: not inserted


def _build(seed, n, key_val):
    root = None
    for i in range(n):
        root = _insert(root, key_val(seed, i))
    return root


def _inorder(node, out):
    if node is None:
        return
    _inorder(node.left, out)
    out.append(node.key)
    _inorder(node.right, out)


SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647)


def _params(idx):
    """Return live key-map parameters; removed legacy unused multiplier."""
    return 7 + idx % 5, idx % 13, 97 + idx % 60


def _key_value(seed, idx, i):
    _n, add, mod = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return (reduced * (i + 1) + i + add) % mod


def _tree_stats(node):
    """Return (height, size, imbalance) in one post-order traversal."""
    if node is None:
        return -1, 0, 0
    lh, ls, li = _tree_stats(node.left)
    rh, rs, ri = _tree_stats(node.right)
    return 1 + max(lh, rh), 1 + ls + rs, abs(lh - rh) + li + ri


def _oracle_topic_04(seed, idx, complexity=0):
    """Mirror every BST tier over the full signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    n, _add, mod = _params(idx)
    root = _build(seed, n, lambda raw, i: _key_value(raw, idx, i))
    height, count, imbalance = _tree_stats(root)
    if complexity == 0:
        return height
    if complexity == 1:
        return height * 100 + count
    if complexity == 2:
        return count * 50 + imbalance
    ascending = []
    _inorder(root, ascending)
    return sum(ascending[::2]) % mod


# Shared C snippet: node struct + iterative arena insert, all
# idx-suffixed so multiple samples co-compile. Used by tiers 0, 1 and 3 (tier 2
# augments the node, so it carries its own struct/insert).
def _c_bst_core(idx):
    return (
        "struct node_%d {\n" % idx +
        "    int key;\n"
        "    struct node_%d *left;\n" % idx +
        "    struct node_%d *right;\n" % idx +
        "};\n\n"
        "/* Iterative BST insert; duplicate keys are ignored. Returns the\n"
        "   possibly new root; fresh nodes come from the bounded arena. */\n"
        "static struct node_%d *insert_%d(struct node_%d *root, int key, struct node_%d *nodes, size_t *used) {\n" % (idx, idx, idx, idx) +
        "    if (root == NULL) {\n"
        "        struct node_%d *fresh = &nodes[(*used)++];\n" % idx +
        "        fresh->key = key; fresh->left = NULL; fresh->right = NULL;\n"
        "        return fresh;\n"
        "    }\n"
        "    struct node_%d *cur = root;\n" % idx +
        "    for (;;) {\n"
        "        if (key < cur->key) {\n"
        "            if (cur->left == NULL) {\n"
        "                struct node_%d *fresh = &nodes[(*used)++];\n" % idx +
        "                fresh->key = key; fresh->left = NULL; fresh->right = NULL;\n"
        "                cur->left = fresh;\n"
        "                return root;\n"
        "            }\n"
        "            cur = cur->left;\n"
        "        } else if (key > cur->key) {\n"
        "            if (cur->right == NULL) {\n"
        "                struct node_%d *fresh = &nodes[(*used)++];\n" % idx +
        "                fresh->key = key; fresh->left = NULL; fresh->right = NULL;\n"
        "                cur->right = fresh;\n"
        "                return root;\n"
        "            }\n"
        "            cur = cur->right;\n"
        "        } else {\n"
        "            return root;  /* duplicate: ignored */\n"
        "        }\n"
        "    }\n"
        "}\n\n"
    )


def _c_build_block(idx, n, add, mod):
    """Shared C snippet inside f_*: build the BST from the seed, OOM-safe."""
    return (
        "    size_t n = %d;\n" % n +
        "    struct node_%d *nodes = malloc(n * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    struct node_%d *root = NULL;\n" % idx +
        "    size_t used = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = (((seed %% %d) + %d) %% %d);\n" % (mod, mod, mod) +
        "        int key = ((s * ((int)i + 1) + (int)i + %d) %% %d);\n" % (add, mod) +
        "        root = insert_%d(root, key, nodes, &used);\n" % idx +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: build BST, return height in edges.                      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, add, mod):
    exps = [_oracle_topic_04(seed, idx, 0) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_bst_core(idx) +
        "/* Tree height in edges: an empty tree is -1, a single node 0. */\n"
        "static int height_%d(const struct node_%d *node) {\n" % (idx, idx) +
        "    if (node == NULL) return -1;\n"
        "    int lh = height_%d(node->left);\n" % idx +
        "    int rh = height_%d(node->right);\n" % idx +
        "    int sub = lh > rh ? lh : rh;\n"
        "    return sub + 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _c_build_block(idx, n, add, mod) +
        "    int result = height_%d(root);\n" % idx +
        "    free(nodes);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a binary search tree by inserting %d keys, each bounded in [0, %d) by a floored "
        "modular map (so per SEI CERT INT30-C/INT32-C no key value can overflow), descending the tree "
        "and comparing keys with ISO C11 6.5.8 relational operators (the ordering invariant AVL and "
        "Red-Black trees specialize), with duplicate keys ignored. It then returns the tree height in "
        "edges via a recursive post-order walk; the height is bounded by the fixed key count so the "
        "+1 accumulation cannot overflow. All nodes occupy one bounded arena released before "
        "return per SEI CERT MEM31-C (no leak), and distinct seeds yield distinct tree shapes and thus "
        "distinct heights, so the testbench discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): insert %d keys (((seed%%%d)*(i+1))+i+%d)%%%d in order into a "
        "binary search tree (duplicates ignored), then return the tree height in edges (an empty tree "
        "is -1, a single node 0). Free every node before returning." % (fn, n, mod, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, SEEDS, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + second traversal: fold height and node count together.         #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, add, mod):
    exps = [_oracle_topic_04(seed, idx, 1) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_bst_core(idx) +
        "/* Tree height in edges: an empty tree is -1, a single node 0. */\n"
        "static int height_%d(const struct node_%d *node) {\n" % (idx, idx) +
        "    if (node == NULL) return -1;\n"
        "    int lh = height_%d(node->left);\n" % idx +
        "    int rh = height_%d(node->right);\n" % idx +
        "    int sub = lh > rh ? lh : rh;\n"
        "    return sub + 1;\n"
        "}\n\n"
        "/* Distinct live nodes via a recursive post-order count. */\n"
        "static int count_%d(const struct node_%d *node) {\n" % (idx, idx) +
        "    if (node == NULL) return 0;\n"
        "    return 1 + count_%d(node->left) + count_%d(node->right);\n" % (idx, idx) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _c_build_block(idx, n, add, mod) +
        "    int h = height_%d(root);\n" % idx +
        "    int c = count_%d(root);\n" % idx +
        "    free(nodes);\n"
        "    return h * 100 + c;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a binary search tree from %d keys, each bounded in [0, %d) by a floored modular "
        "map (so per SEI CERT INT30-C/INT32-C no key can overflow), using the ISO C11 6.5.8 ordered "
        "comparisons that define the BST invariant shared by AVL and Red-Black trees, then runs TWO "
        "separate recursive post-order traversals: one computing the height in edges and one counting "
        "the distinct live nodes. The two metrics are folded as h*100 + c; with at most %d nodes the "
        "height is < %d and the count <= %d, so h*100 stays far below INT_MAX and the fold cannot "
        "overflow. The single node arena is freed before return per SEI CERT MEM31-C, and "
        "distinct seeds yield distinct (height, count) pairs and thus distinct folded values, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, n, n + 1, n)
    )
    instruction = (
        "Implement int %s(int seed): insert %d keys (((seed%%%d)*(i+1))+i+%d)%%%d in order into a "
        "binary search tree (duplicates ignored), compute both the tree height in edges and the count "
        "of distinct nodes, and return height*100 + count. Free every node before returning." %
        (fn, n, mod, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, SEEDS, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- size-augmented nodes + balance-factor (imbalance) aggregate.      #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, add, mod):
    # This level uses an augmented node carrying a cached subtree size, so it
    # ships its OWN struct/insert/free rather than the shared core.
    exps = [_oracle_topic_04(seed, idx, 2) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct anode_%d {\n" % idx +
        "    int key;\n"
        "    int size;\n"
        "    struct anode_%d *left;\n" % idx +
        "    struct anode_%d *right;\n" % idx +
        "};\n\n"
        "static struct anode_%d *ainsert_%d(struct anode_%d *root, int key, struct anode_%d *nodes, size_t *used) {\n" % (idx, idx, idx, idx) +
        "    if (root == NULL) {\n"
        "        struct anode_%d *fresh = &nodes[(*used)++];\n" % idx +
        "        fresh->key = key; fresh->size = 1; fresh->left = NULL; fresh->right = NULL;\n"
        "        return fresh;\n"
        "    }\n"
        "    struct anode_%d *cur = root;\n" % idx +
        "    for (;;) {\n"
        "        if (key < cur->key) {\n"
        "            if (cur->left == NULL) {\n"
        "                struct anode_%d *fresh = &nodes[(*used)++];\n" % idx +
        "                fresh->key = key; fresh->size = 1; fresh->left = NULL; fresh->right = NULL;\n"
        "                cur->left = fresh;\n"
        "                return root;\n"
        "            }\n"
        "            cur = cur->left;\n"
        "        } else if (key > cur->key) {\n"
        "            if (cur->right == NULL) {\n"
        "                struct anode_%d *fresh = &nodes[(*used)++];\n" % idx +
        "                fresh->key = key; fresh->size = 1; fresh->left = NULL; fresh->right = NULL;\n"
        "                cur->right = fresh;\n"
        "                return root;\n"
        "            }\n"
        "            cur = cur->right;\n"
        "        } else {\n"
        "            return root;  /* duplicate: ignored */\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "struct stats_%d { int height; int size; int imbalance; };\n\n" % idx +
        "/* One post-order pass computes height, cached size, and imbalance. */\n"
        "static struct stats_%d stats_%d(struct anode_%d *node) {\n" % (idx, idx, idx) +
        "    if (node == NULL) { struct stats_%d empty = {-1, 0, 0}; return empty; }\n" % idx +
        "    struct stats_%d left = stats_%d(node->left);\n" % (idx, idx) +
        "    struct stats_%d right = stats_%d(node->right);\n" % (idx, idx) +
        "    int bf = left.height - right.height;\n"
        "    if (bf < 0) bf = -bf;\n"
        "    node->size = 1 + left.size + right.size;\n"
        "    struct stats_%d result = {1 + (left.height > right.height ? left.height : right.height), node->size, bf + left.imbalance + right.imbalance};\n" % idx +
        "    return result;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct anode_%d *nodes = malloc(n * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    struct anode_%d *root = NULL;\n" % idx +
        "    size_t used = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = (((seed %% %d) + %d) %% %d);\n" % (mod, mod, mod) +
        "        int key = ((s * ((int)i + 1) + (int)i + %d) %% %d);\n" % (add, mod) +
        "        root = ainsert_%d(root, key, nodes, &used);\n" % idx +
        "    }\n"
        "    struct stats_%d result = stats_%d(root);\n" % (idx, idx) +
        "    free(nodes);\n"
        "    return result.size * 50 + result.imbalance;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a SIZE-AUGMENTED binary search tree from %d keys, each bounded in [0, %d) by a "
        "floored modular map (so per SEI CERT INT30-C/INT32-C no key can overflow); each node caches "
        "its subtree size. Insertion uses the ISO C11 6.5.8 ordered comparisons of the BST invariant "
        "that AVL and Red-Black trees augment. One post-order stats pass computes height and size while "
        "summing every node's balance factor |height(left)-height(right)| -- the quantity "
        "an AVL tree keeps at most 1 -- and the result folds the root subtree size with that imbalance "
        "total as root_size*50 + imbalance. With at most %d nodes the root size is <= %d and each of "
        "the <= %d balance factors is < %d, so both root_size*50 and the imbalance sum stay far below "
        "INT_MAX and cannot overflow. All nodes occupy one arena freed once per SEI CERT MEM31-C, "
        "and distinct seeds yield distinct shapes and thus distinct folded values, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, n, n, n, n + 1)
    )
    instruction = (
        "Implement int %s(int seed): insert %d keys (((seed%%%d)*(i+1))+i+%d)%%%d into a binary "
        "search tree whose nodes cache their subtree size; recompute the sizes, then sum every node's "
        "balance factor |height(left)-height(right)| and return root_size*50 + that imbalance sum. "
        "Free every node before returning." % (fn, n, mod, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, SEEDS, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- in-order flatten into a heap array + strided modular second pass. #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, add, mod):
    exps = [_oracle_topic_04(seed, idx, 3) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_bst_core(idx) +
        "/* In-order linearization: write keys ascending into out[], threading\n"
        "   the write index through *pos. */\n"
        "static void flatten_%d(const struct node_%d *node, int *out, size_t *pos) {\n" % (idx, idx) +
        "    if (node == NULL) return;\n"
        "    flatten_%d(node->left, out, pos);\n" % idx +
        "    out[*pos] = node->key;\n"
        "    ++(*pos);\n"
        "    flatten_%d(node->right, out, pos);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _c_build_block(idx, n, add, mod) +
        "    int *sorted = malloc(n * sizeof *sorted);\n"
        "    if (sorted == NULL) { free(nodes); return -1; }\n"
        "    size_t pos = 0;\n"
        "    flatten_%d(root, sorted, &pos);\n" % idx +
        "    free(nodes);\n"
        "    /* Strided modular fold over the sorted keys (indices 0,2,4,...). */\n"
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < pos; i += 2) {\n"
        "        acc = (acc + sorted[i]) %% %d;\n" % mod +
        "    }\n"
        "    free(sorted);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a binary search tree from %d keys, each bounded in [0, %d) by a floored modular "
        "map (so per SEI CERT INT30-C/INT32-C no key can overflow), inserting with the ISO C11 6.5.8 "
        "ordered comparisons of the BST invariant that AVL and Red-Black trees specialize. It then "
        "recursively flattens the tree in order into a malloc'd array (the ascending key sequence a "
        "balanced-tree in-order walk also produces), threading the write index through a pointer, and "
        "in a strided second pass sums every other element (indices 0,2,4,...) modulo %d so the "
        "accumulator stays in [0, %d) and can never overflow despite repeated addition. The tree "
        "node arena and auxiliary array are freed before return -- every "
        "malloc paired with free on every path per SEI CERT MEM31-C (including the OOM paths). "
        "Distinct seeds yield distinct sorted sequences and thus distinct folds, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): insert %d keys (((seed%%%d)*(i+1))+i+%d)%%%d into a binary "
        "search tree (duplicates ignored), flatten it in order into a heap array of ascending keys, "
        "then return the sum modulo %d of the keys at even positions (0,2,4,...). Free every node and "
        "the array before returning." % (fn, n, mod, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, SEEDS, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(set(exps)) < 2:
        raise ValueError("topic 04 oracle inputs do not discriminate")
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
        "topic": "Data Structures: Binary Search Trees (AVL, Red-Black)",
    }


def gen_topic_04_tests(idx, complexity=0):
    """Spec-derived BST seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_04(seed, idx, complexity),
            discriminates_because=f"bst-seed:{seed}",
        )
        for seed in SEEDS
    ]


family_topic_04.gen_tests = gen_topic_04_tests


def gen_topic_04_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for BST summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_04(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_04(seed, idx, complexity),
            sample_inputs=SEEDS,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=SEEDS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_04.gen_negatives = gen_topic_04_negatives
