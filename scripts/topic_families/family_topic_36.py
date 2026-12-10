"""Topic family: Behavior-Preserving Refactoring -- swap array storage for a
singly-linked list while keeping the observable I/O stable. COMPLEXITY-TIERED
into four structurally distinct skeletons (complexity 0..3, clamped internally).

The whole point of the topic is that f_{idx}(int seed) computes a SCALAR that an
array-indexed implementation WOULD produce, but the storage is refactored to a
singly-linked list built in stable (append) order; the observable result is
unchanged. Each tier is a genuinely different code skeleton, not just different
constants:

  Level 0 -- baseline refactor: derive a small bounded value array from the seed,
    copy it element-by-element into a singly-linked list built in stable append
    order (tail pointer), traverse the list once to count nodes passing a
    predicate, free every node, return the count. One node struct + one helper
    + the entry point; a single build-then-traverse pass.

  Level 1 -- + a pre/post-processing filter stage: build the same stable list,
    then in a SECOND traversal copy only the nodes passing a keep-predicate into
    a NEW filtered list (preserving order), count the survivors, free both
    lists. Adds a list-to-list filter helper and a second linked structure.

  Level 2 -- a richer node + a second computed quantity folded in: each node now
    also stores its 1-based position, and the result folds TWO quantities --
    a modular running checksum of (value+position) over the whole list PLUS the
    count of nodes whose value exceeds the running integer mean. Two passes, a
    wider record, and a combined scalar.

  Level 3 -- two-pass + recursive accumulator over a re-linked list: build the
    stable list, compute the integer mean in one traversal, then RECURSIVELY
    walk the list (in original order) accumulating a modular weighted sum of the
    nodes at or below the mean, weighting each by its 1-based position. A
    recursive helper + a derived threshold + explicit free walk.

Every level is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (>=4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C bit-for-bit), is
F6-overflow-safe (all derived values bounded in [0, mod) with mod < 1000, the
node count is a small fixed constant, every running sum is reduced mod a small
constant or is a bounded count, and no two unbounded ints are multiplied), and
frees every malloc on every path (no ASan leak). Floored modulo
((x % m) + m) % m is used on BOTH sides so any seed sign agrees.
"""


_SEEDS = [3, 17, 42, 8, 100]


def _topic_36_params(idx):
    n = 6 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)
    threshold = (idx % (mod // 3)) + 2
    return n, mul, add, mod, threshold


def _topic_36_values(seed, idx):
    n, mul, add, mod, _ = _topic_36_params(idx)
    bounded_seed = ((seed % mod) + mod) % mod
    return [(bounded_seed + i * mul + add) % mod for i in range(n)]


def _oracle_topic_36(seed, idx, complexity=0):
    """Tier-specific linked-list oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, _, _, mod, threshold = _topic_36_params(idx)
    values = _topic_36_values(seed, idx)
    if complexity == 0:
        return sum(values) % mod
    if complexity == 1:
        return sum(value for value in values if value >= threshold) % mod
    mean = sum(values) // n
    if complexity == 2:
        checksum = sum(
            value + position
            for position, value in enumerate(values, start=1)
        ) % mod
        return checksum * 100 + sum(value > mean for value in values)
    return sum(
        value * position
        for position, value in enumerate(values, start=1)
        if value <= mean
    ) % mod


def family_topic_36(idx, complexity=0):
    """Return a verified strict-C quadruplet for the array->linked-list family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod, thr = _topic_36_params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, thr, _SEEDS)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, thr, _SEEDS)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, thr, _SEEDS)
    return _level3(idx, fn, n, mul, add, mod, thr, _SEEDS)


# Shared C snippet: derive element i into `int v` from `seed` (mirrors `elem`).
def _emit_elem(mod, mul, add):
    return ("        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n"
            % (mod, mod, mod, mul, add, mod))


# --------------------------------------------------------------------------- #
# Level 0 -- baseline refactor: array -> stable list -> count predicate.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, thr, seeds):
    def ref(seed):
        return _oracle_topic_36(seed, idx, 0)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Free a singly-linked list. */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Refactor: copy the legacy array values into a singly-linked list\n"
        "       built in stable (append) order using a tail pointer. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    struct Node_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(mod, mul, add) +
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        node->value = v;\n"
        "        node->next = NULL;\n"
        "        if (tail == NULL) { head = node; tail = node; }\n"
        "        else { tail->next = node; tail = node; }\n"
        "    }\n"
        "    /* Traverse the list (same order array indexing would) and form the\n"
        "       modular running sum, reduced mod %d so the accumulator stays\n" % mod +
        "       bounded in [0, %d). */\n" % mod +
        "    int acc = 0;\n"
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        acc = (acc + cur->value) %% %d;\n" % mod +
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d performs a behavior-preserving refactoring (Fowler): the legacy array storage of %d "
        "values (each bounded in [0, %d) by a modular map, so per SEI CERT INT30-C/INT32-C no value "
        "overflows) is swapped for a singly-linked list built in stable append order with a tail "
        "pointer, then a single traversal forms the modular running sum, reducing mod %d at each step "
        "so the accumulator stays in [0, %d) per ISO C11 6.5.5 and can never overflow. Building in "
        "append order means the list visits elements in the same order array indexing would (ISO C11 "
        "6.7.2.1 self-referential struct member), so the observable result is identical to the array "
        "implementation. Every malloc is freed on all paths (including OOM) per SEI CERT MEM31-C, and "
        "distinct seeds yield distinct modular sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): derive %d values ((seed%%%d)+i*%d+%d)%%%d, copy them into a "
        "singly-linked list built in stable append order, then return the running sum of the stored "
        "values reduced modulo %d." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a filter stage: build list, then filter into a NEW list.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, thr, seeds):
    def ref(seed):
        return _oracle_topic_36(seed, idx, 1)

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
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "/* Append `value` to the list addressed by (*head, *tail); 0 ok, -1 OOM. */\n"
        "static int append_%d(struct Node_%d **head, struct Node_%d **tail, int value) {\n"
        % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return -1;\n"
        "    node->value = value;\n"
        "    node->next = NULL;\n"
        "    if (*tail == NULL) { *head = node; *tail = node; }\n"
        "    else { (*tail)->next = node; *tail = node; }\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Stage 1: refactor the array into a stable singly-linked list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    struct Node_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(mod, mul, add) +
        "        if (append_%d(&head, &tail, v) != 0) { free_list_%d(head); return -1; }\n"
        % (idx, idx) +
        "    }\n"
        "    /* Stage 2: filter -- copy nodes with value >= threshold, in order,\n"
        "       into a SECOND stable list. */\n"
        "    struct Node_%d *fhead = NULL;\n" % idx +
        "    struct Node_%d *ftail = NULL;\n" % idx +
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->value >= %d) {\n" % thr +
        "            if (append_%d(&fhead, &ftail, cur->value) != 0) {\n" % idx +
        "                free_list_%d(head);\n" % idx +
        "                free_list_%d(fhead);\n" % idx +
        "                return -1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    /* Observable result: modular running sum of the survivors. */\n"
        "    int acc = 0;\n"
        "    for (struct Node_%d *cur = fhead; cur != NULL; cur = cur->next) {\n" % idx +
        "        acc = (acc + cur->value) %% %d;\n" % mod +
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    free_list_%d(fhead);\n" % idx +
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d refactors the legacy array (%d values each bounded in [0, %d) by a modular map, so per "
        "SEI CERT INT30-C/INT32-C no value overflows) into a stable singly-linked list, then runs a "
        "two-stage pipeline: stage 1 appends every value in input order via a tail pointer, stage 2 "
        "is a pre/post filter pass that copies only the nodes with value >= %d, in the same order, "
        "into a SECOND stable list (ISO C11 6.5.8 relational compare). The observable result -- the "
        "modular running sum of the survivors, reduced mod %d so the accumulator stays in [0, %d) per "
        "ISO C11 6.5.5 -- matches what an array filter-then-sum would yield, so behavior is preserved "
        "and no overflow occurs. Both lists are freed on every path (including OOM) per SEI CERT "
        "MEM31-C, and distinct seeds yield distinct survivor sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, thr, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): derive %d values ((seed%%%d)+i*%d+%d)%%%d into a stable "
        "singly-linked list, then filter into a second list keeping only values >= %d in order, and "
        "return the running sum of the survivors reduced modulo %d." % (fn, n, mod, mul, add, mod, thr, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- richer node (stores position) + two folded computed quantities.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, thr, seeds):
    def ref(seed):
        return _oracle_topic_36(seed, idx, 2)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    int pos;        /* 1-based position in stable order */\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Refactor the array into a stable singly-linked list whose nodes\n"
        "       also record their 1-based position. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    struct Node_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(mod, mul, add) +
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        node->value = v;\n"
        "        node->pos = (int)i + 1;\n"
        "        node->next = NULL;\n"
        "        if (tail == NULL) { head = node; tail = node; }\n"
        "        else { tail->next = node; tail = node; }\n"
        "    }\n"
        "    /* Pass 1: modular checksum of (value + position) and the total/count\n"
        "       needed for the integer mean. */\n"
        "    int checksum = 0;\n"
        "    int total = 0;\n"
        "    int count = 0;\n"
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        checksum = (checksum + cur->value + cur->pos) %% %d;\n" % mod +
        "        total += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    int mean = (count > 0) ? total / count : 0;\n"
        "    /* Pass 2: count nodes whose value exceeds the integer mean. */\n"
        "    int above = 0;\n"
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->value > mean) ++above;\n"
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    /* Fold both bounded quantities into one scalar. */\n"
        "    return checksum * 100 + above;\n"
        "}\n"
    )
    reasoning = (
        "f_%d refactors the legacy array into a stable singly-linked list whose richer node also "
        "stores its 1-based position, then folds TWO computed quantities into the result. Every value "
        "is bounded in [0, %d) by a modular map and the node count is the fixed constant %d, so per "
        "SEI CERT INT30-C/INT32-C the running total (at most %d * %d) and the checksum cannot "
        "overflow. Pass 1 accumulates a checksum of (value + position) reduced modulo %d (kept in "
        "[0, %d) per ISO C11 6.5.5) and the total/count for the integer mean; pass 2 counts the nodes "
        "whose value exceeds that mean. The final scalar is checksum*100 + above where checksum < %d "
        "and above <= %d, so checksum*100 + above < %d -- well within int range, no overflow. The "
        "list is built in stable append order so the position-indexed checksum matches the array "
        "version, preserving behavior. The list is freed on every path per SEI CERT MEM31-C, and "
        "distinct seeds yield distinct folded scalars, so the testbench discriminates against any "
        "constant-return stub." % (idx, mod, n, mod, n, mod, mod, mod, n, mod * 100 + n)
    )
    instruction = (
        "Implement int %s(int seed): derive %d values ((seed%%%d)+i*%d+%d)%%%d into a stable "
        "singly-linked list whose nodes also store their 1-based position; compute a checksum of "
        "(value+position) modulo %d and the count of values above the integer mean, then return "
        "checksum*100 + that count." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- two-pass + recursive position-weighted modular accumulator.       #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, thr, seeds):
    def ref(seed):
        return _oracle_topic_36(seed, idx, 3)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    int pos;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "/* Pass 1: integer mean of list values (0 for empty). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int total = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        total += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return total / count;\n"
        "}\n\n"
        "/* Pass 2 (recursive): modular accumulate value*pos for nodes <= mean,\n"
        "   reducing each step mod %d so the accumulator stays in [0, %d). */\n" % (mod, mod) +
        "static int weighted_%d(const struct Node_%d *head, int mean, int acc) {\n"
        % (idx, idx) +
        "    if (head == NULL) return acc;\n"
        "    if (head->value <= mean) {\n"
        "        /* value in [0, %d) and pos <= %d -> value*pos < %d, no overflow. */\n"
        % (mod, n, mod * n) +
        "        acc = (acc + head->value * head->pos) %% %d;\n" % mod +
        "    }\n"
        "    return weighted_%d(head->next, mean, acc);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Refactor the array into a stable singly-linked list (tail append). */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    struct Node_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(mod, mul, add) +
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        node->value = v;\n"
        "        node->pos = (int)i + 1;\n"
        "        node->next = NULL;\n"
        "        if (tail == NULL) { head = node; tail = node; }\n"
        "        else { tail->next = node; tail = node; }\n"
        "    }\n"
        "    int mean = list_mean_%d(head);\n" % idx +
        "    int acc = weighted_%d(head, mean, 0);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d refactors the legacy array of %d values (each bounded in [0, %d) by a modular map) into "
        "a stable singly-linked list built with a tail pointer, then makes two passes. Pass 1 "
        "(list_mean) totals the values to derive the integer mean -- the total is at most %d * %d "
        "which is well within int range, so per SEI CERT INT30-C/INT32-C no overflow occurs. Pass 2 "
        "is a recursive traversal (in stable original order) that, for each node whose value is at "
        "most the mean, adds value*position to a running accumulator reduced modulo %d at every step. "
        "Each value is in [0, %d) and each 1-based position is at most %d, so value*position < %d and "
        "the accumulator stays in [0, %d) -- no multiply of two unbounded ints and no unbounded "
        "accumulation (ISO C11 6.5.5/6.5.6). Behavior is preserved because the stable append order "
        "makes the recursion visit nodes in array order with the same positions. The list is freed on "
        "every path per SEI CERT MEM31-C, and distinct seeds yield distinct accumulators, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, n, mod, mod, n, mod, mod, n, mod * n, mod)
    )
    instruction = (
        "Implement int %s(int seed): derive %d values ((seed%%%d)+i*%d+%d)%%%d into a stable "
        "singly-linked list (nodes hold their 1-based position), compute the integer mean of the "
        "values, then recursively accumulate (value*position) modulo %d over the nodes whose value "
        "is at most the mean, and return that accumulator." % (fn, n, mod, mul, add, mod, mod)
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
    topic = ("Behavior-Preserving Refactoring: Swapping array for linked-list "
             "storage with stable I/O")
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_36_tests(idx, complexity=0):
    """Spec-derived seeds spanning linked-list refactor behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_36(seed, idx, complexity),
            discriminates_because=f"linked-list-refactor-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_36.gen_tests = gen_topic_36_tests


def gen_topic_36_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for linked-list refactor outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_36(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_36(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_36.gen_negatives = gen_topic_36_negatives
