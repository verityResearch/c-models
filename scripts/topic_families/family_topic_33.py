"""Behavior-Preserving Refactoring: Replacing recursion with an output-equivalent
iteration -- COMPLEXITY-TIERED into four structurally distinct skeletons.

The topic is the recursion->iteration refactor: every tier takes an algorithm that
is naturally expressed recursively and instead computes the *identical* result with
an explicit loop (and, where a recursive walk would use the call stack, an explicit
fixed-capacity stack array). All work is value-bounded by a small modular map so the
refactor is also F6-overflow-safe.

  complexity 0 -- baseline: a naturally recursive left-fold (modular running
    product over a bounded value array) rewritten as a single `for` loop. One
    helper builds the bounded array; the entry point folds it iteratively.

  complexity 1 -- + a pre-processing FILTER stage: a second helper compacts the
    bounded array keeping only values satisfying a predicate, THEN the iterative
    fold (the recursion->iteration core) runs over the filtered array. Two
    composed passes instead of one.

  complexity 2 -- richer data structure + a SECOND computed quantity: build a
    small binary tree in a flat array, then walk it with an EXPLICIT STACK (the
    behavior-preserving refactor of the recursive pre-order walk) computing BOTH
    a modular value-sum and a node count, and fold the two into one scalar.

  complexity 3 -- heap + linked list, most elaborate: malloc a singly-linked
    list of bounded values, then refactor a recursive list-reduce into an
    explicit-stack iteration (push every node pointer onto a malloc'd stack,
    pop-and-accumulate) producing the same modular reduction the recursion would.
    Every malloc is paired with free on every path.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed) with
a scalar int return, discriminates on seed (>=3 asserts, >=2 distinct expected from
a Python oracle that EXACTLY mirrors the C, floored modulo on both sides), is
F6-overflow-safe (values in [0, mod) with mod < ~1000, modular accumulation keeps
every intermediate bounded), and frees every malloc (no ASan leak).
"""


def family_topic_33(idx, complexity=0):
    """Return a verified strict-C quadruplet for the recursion->iteration family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every emitted body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        skeletons, progressively more elaborate.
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


def _fmod(x, m):
    """Floored (non-negative) modulo -- matches the C ((x % m) + m) % m on both sides."""
    return ((x % m) + m) % m


def _params(idx):
    """Shared deterministic constants; all chosen so values stay in [0, mod), mod small."""
    n = 5 + (idx % 4)          # 5..8 elements
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 11             # 0..10
    mod = 40 + (idx % 30)      # 40..69
    return n, mul, add, mod


def _val(seed, i, mul, add, mod):
    """Bounded element generator (floored modulo); mirrored bit-for-bit in C."""
    s = _fmod(seed, mod)
    return _fmod(s + i * mul + add, mod)


_SEEDS = [3, 17, 42, 8]


def _oracle_topic_33(seed, idx, complexity=0):
    """Tier-specific recursion-refactor oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _params(idx)
    values = [_val(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        acc = 0
        for i, value in enumerate(values):
            acc = _fmod(acc + (i + 1) * value, mod)
        return acc
    if complexity == 1:
        kept = [value for value in values if value % 3 != 0]
        acc = 0
        for i, value in enumerate(kept):
            acc = _fmod(acc + (i + 1) * value, mod)
        return acc
    if complexity == 2:
        return _fmod(sum(values) + len(values), mod)
    return _fmod(sum(1 + value for value in values), mod)


# C snippet emitting element i into a local `int v` (floored modulo, matches _val).
def _emit_val(mul, add, mod):
    return (
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        int v = (((s + (int)i * %d + %d) %% %d) + %d) %% %d;\n" % (mul, add, mod, mod, mod)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- recursive modular left-fold rewritten as one iterative loop.      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n, mul, add, mod = _params(idx)

    seeds = _SEEDS
    exps = [_oracle_topic_33(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Fill `out` with n bounded values in [0, %d); no overflow possible. */\n" % mod +
        "static void fill_%d(int seed, int *out, size_t n) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_val(mul, add, mod) +
        "        out[i] = v;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    fill_%d(seed, buf, n);\n" % idx +
        "    /* Behavior-preserving refactor: the recursive position-weighted modular\n"
        "       sum fold(i) = (fold(i-1) + (i+1)*buf[i]) %% %d, fold(-1) = 0, rewritten\n" % mod +
        "       as an output-equivalent left-to-right iteration. Each weight (i+1) is\n"
        "       <= %d and each buf[i] is in [0, %d), so the term (i+1)*buf[i] is at most\n" % (n, mod) +
        "       %d * %d = %d, and acc stays in [0, %d) -- no overflow (INT32-C). */\n" % (n, mod - 1, n * (mod - 1), mod) +
        "    long acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = (acc + (long)(i + 1) * buf[i]) %% %d;\n" % mod +
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d implements a behavior-preserving recursion->iteration refactor. The natural "
        "specification is the recursive position-weighted modular left-fold fold(i) = (fold(i-1) + "
        "(i+1)*buf[i]) mod %d with fold(-1) = 0; a recursive definition and the left-to-right "
        "`while`/`for` iteration that replaces it are output-equivalent because both apply the same "
        "associative step in the same order (ISO C11 6.8.5 governs the iteration statement that "
        "replaces the recursive calls). Each element is mapped into [0, %d) by a floored modular "
        "map, each weight (i+1) is at most %d, so every term (i+1)*buf[i] is at most %d*%d = %d and "
        "the running accumulator stays in [0, %d); per SEI CERT INT30-C/INT32-C no signed overflow "
        "can occur (the multiply is widened to long out of caution). The buffer is a fixed-size "
        "automatic array (no malloc), and distinct seeds yield distinct folds, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, mod, mod, n, n, mod - 1, n * (mod - 1), mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values v_i = (((seed%%%d)+i*%d+%d)%%%d) and return "
        "the position-weighted modular running sum sum_i (i+1)*v_i mod %d, computing it with an "
        "iterative loop that is a behavior-preserving refactor of the naturally recursive fold." %
        (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- + a pre-processing FILTER stage, then the iterative fold.         #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n, mul, add, mod = _params(idx)

    seeds = _SEEDS
    exps = [_oracle_topic_33(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static void fill_%d(int seed, int *out, size_t n) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_val(mul, add, mod) +
        "        out[i] = v;\n"
        "    }\n"
        "}\n\n"
        "/* Pre-processing pass: compact values not divisible by 3 into `out`. */\n"
        "static size_t filter_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% 3 != 0) {\n"
        "            out[w++] = src[i];\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    int kept[%d];\n" % n +
        "    fill_%d(seed, buf, n);\n" % idx +
        "    /* Stage 1: filter (pre-processing) before the fold. */\n"
        "    size_t m = filter_%d(buf, n, kept);\n" % idx +
        "    /* Stage 2: the recursion->iteration position-weighted modular sum fold\n"
        "       over the filtered array. Each weight (j+1) is <= %d and each kept[j]\n" % n +
        "       is in [0, %d), so the term is at most %d*%d = %d and acc stays in\n" % (mod, n, mod - 1, n * (mod - 1)) +
        "       [0, %d) -- no overflow (INT32-C). */\n" % mod +
        "    long acc = 0;\n"
        "    for (size_t j = 0; j < m; ++j) {\n"
        "        acc = (acc + (long)(j + 1) * kept[j]) %% %d;\n" % mod +
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d adds a pre-processing filter stage before the recursion->iteration fold. Stage 1 "
        "compacts the %d bounded values keeping only those not divisible by 3 (ISO C11 6.5.5 "
        "multiplicative/modulo arithmetic). Stage 2 then computes the position-weighted modular "
        "sum sum (j+1)*kept[j] mod %d over the COMPACTED filtered array; this fold is naturally "
        "recursive but is written as an output-equivalent `for` iteration (ISO C11 6.8.5), the "
        "behavior-preserving refactor. Each element is in [0, %d) by a floored modular map and each "
        "weight (j+1) is at most %d, so every term is at most %d*%d = %d and the accumulator stays "
        "in [0, %d); per SEI CERT INT30-C/INT32-C no signed overflow occurs (the multiply is "
        "widened to long out of caution). Both arrays are fixed-size automatic storage (no malloc). "
        "Distinct seeds yield distinct filtered folds, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, n, n, mod - 1, n * (mod - 1), mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values v_i = (((seed%%%d)+i*%d+%d)%%%d), drop those "
        "divisible by 3, then return the position-weighted modular sum sum (j+1)*kept[j] mod %d "
        "over the survivors, computing the sum with an iterative fold (a behavior-preserving "
        "refactor of the recursive fold)." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- flat-array binary tree, explicit-stack walk, two folded outputs.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n, mul, add, mod = _params(idx)

    seeds = _SEEDS
    exps = [_oracle_topic_33(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static void fill_%d(int seed, int *out, size_t n) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_val(mul, add, mod) +
        "        out[i] = v;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int tree[%d];\n" % n +
        "    fill_%d(seed, tree, n);\n" % idx +
        "    /* `tree` is a complete binary tree in heap order: children of node i\n"
        "       are 2i+1 and 2i+2. A recursive pre-order walk visits every node once;\n"
        "       here we use an EXPLICIT fixed-capacity stack of node indices -- the\n"
        "       behavior-preserving refactor of that recursion -- and compute TWO\n"
        "       quantities: a modular value-sum and a node count. */\n"
        "    size_t stack[%d];\n" % n +
        "    size_t top = 0;\n"
        "    if (n > 0) {\n"
        "        stack[top++] = 0;\n"
        "    }\n"
        "    long vsum = 0;\n"
        "    int count = 0;\n"
        "    while (top > 0) {\n"
        "        size_t node = stack[--top];\n"
        "        vsum = (vsum + tree[node]) %% %d;\n" % mod +
        "        count += 1;\n"
        "        size_t right = 2 * node + 2;\n"
        "        size_t left = 2 * node + 1;\n"
        "        if (right < n && top < n) {\n"
        "            stack[top++] = right;\n"
        "        }\n"
        "        if (left < n && top < n) {\n"
        "            stack[top++] = left;\n"
        "        }\n"
        "    }\n"
        "    /* Fold the two outputs into one scalar; both are bounded so the sum\n"
        "       stays in [0, %d) -- no overflow (INT32-C). */\n" % mod +
        "    long result = (vsum + count) %% %d;\n" % mod +
        "    return (int)result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d stores %d bounded values as a complete binary tree in heap order (children of node "
        "i are 2i+1 and 2i+2) and walks it with an EXPLICIT fixed-capacity index stack -- the "
        "behavior-preserving refactor of the naturally recursive pre-order walk (ISO C11 6.8.5 "
        "iteration replaces the recursive calls). Because every reachable node index is pushed at "
        "most once and the stack capacity equals the node count, no push exceeds the bound and no "
        "array subscript is out of range (SEI CERT ARR30-C). The walk computes two quantities -- a "
        "modular value-sum kept in [0, %d) and a node count bounded by %d -- and folds them into one "
        "scalar mod %d; every value is in [0, %d) via a floored modular map and each running sum "
        "stays bounded, so per SEI CERT INT30-C/INT32-C no signed overflow can occur. All storage "
        "is fixed-size automatic (no malloc). Distinct seeds yield distinct folded results, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d values v_i = (((seed%%%d)+i*%d+%d)%%%d) into a flat "
        "complete-binary-tree array (children of i at 2i+1, 2i+2), walk it with an explicit-stack "
        "iteration (a behavior-preserving refactor of the recursive pre-order walk) computing both "
        "the modular value-sum and the node count, and return (sum + count) mod %d." %
        (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-allocated linked list + explicit-stack iterative reduce.     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n, mul, add, mod = _params(idx)

    seeds = _SEEDS
    exps = [_oracle_topic_33(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) {\n"
        "        return NULL;\n"
        "    }\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Free the whole list (iterative teardown). */\n"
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
        + _emit_val(mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Behavior-preserving refactor: the recursive list-reduce\n"
        "       reduce(node) = (1 + node->value) + reduce(node->next), folded mod %d,\n" % mod +
        "       rewritten as an EXPLICIT-STACK iteration -- push every node pointer\n"
        "       onto a malloc'd stack, then pop-and-accumulate. Both visit the same\n"
        "       nodes and modular add is associative, so the scalar is identical. */\n"
        "    struct Node_%d **stack = malloc(n * sizeof *stack);\n" % idx +
        "    if (stack == NULL) {\n"
        "        free_list_%d(head);\n" % idx +
        "        return -1;\n"
        "    }\n"
        "    size_t top = 0;\n"
        "    for (struct Node_%d *p = head; p != NULL && top < n; p = p->next) {\n" % idx +
        "        stack[top++] = p;\n"
        "    }\n"
        "    long acc = 0;\n"
        "    while (top > 0) {\n"
        "        struct Node_%d *node = stack[--top];\n" % idx +
        "        acc = (acc + (1 + node->value)) %% %d;\n" % mod +
        "    }\n"
        "    free(stack);\n"
        "    free_list_%d(head);\n" % idx +
        "    return (int)acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a heap-allocated singly-linked list of %d bounded values, then performs the "
        "behavior-preserving refactor of a recursive list-reduce into an explicit-stack iteration: "
        "the recursive form reduce(node) = (1 + node->value) + reduce(node->next) folded mod %d is "
        "rewritten by pushing every node pointer onto a malloc'd stack and popping to accumulate "
        "(ISO C11 6.8.5 iteration replaces the recursive calls). Both forms visit the identical node "
        "set and the fold step (modular addition) is associative and commutative, so the produced "
        "scalar is output-equivalent. Every value is in [0, %d) via a floored modular map, each "
        "term (1 + value) is in [1, %d], and the accumulator is reduced mod %d after each step so it "
        "stays in [0, %d); per SEI CERT INT30-C/INT32-C no signed overflow can occur. The stack "
        "holds at most n pointers (one push per node) so no subscript is out of range (SEI CERT "
        "ARR30-C), and every malloc -- the nodes (freed on the OOM path too) and the stack -- is "
        "paired with free on every return path per SEI CERT MEM31-C (no leak). Distinct seeds yield "
        "distinct reductions, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d values v_i = "
        "(((seed%%%d)+i*%d+%d)%%%d), then return the modular reduction sum (1 + v) mod %d computed "
        "by an explicit-stack iteration that is a behavior-preserving refactor of the recursive "
        "list-reduce; free every allocation." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, seeds, exps, code, reasoning, instruction):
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
        "topic": ("Behavior-Preserving Refactoring: Replacing recursion with an "
                  "output-equivalent iteration"),
    }


def gen_topic_33_tests(idx, complexity=0):
    """Spec-derived seeds spanning recursion-to-iteration behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_33(seed, idx, complexity),
            discriminates_because=f"recursion-iteration-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_33.gen_tests = gen_topic_33_tests


def gen_topic_33_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for recursion-refactor outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_33(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_33(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_33.gen_negatives = gen_topic_33_negatives
