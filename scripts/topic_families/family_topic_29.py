"""Candidate-template family for strict-C generator, COMPLEXITY-TIERED.

Topic: "Diagnostic-Driven Repair: Repairing a -Wanalyzer-use-after-free from the diagnostic"

Every tier builds heap-allocated structure(s), reads them, and tears them down
with the *repaired* teardown idiom -- capture each node's `next` pointer into a
local BEFORE calling free, so no pointer into released storage is ever read.
The naive teardown (`free(cur); cur = cur->next;`) is exactly what GCC's
-fanalyzer reports as -Wanalyzer-use-after-free; the emitted code is the repair.

Four structurally DISTINCT skeletons (not just different constants):

  complexity 0 -- baseline: build one singly-linked list of bounded values,
                  one forward pass computes (sum of EVEN values) + (count of ODD
                  values), then a repaired teardown frees every node.
  complexity 1 -- + a pre-processing FILTER list: first build a list, copy only
                  the values passing a predicate into a SECOND list (each source
                  node freed during the copy with the repaired idiom), then
                  summarize the filtered list and tear it down. Two lists, two
                  repaired teardowns, an extra helper.
  complexity 2 -- a richer node carrying a second computed field, plus a SECOND
                  folded quantity: each node stores value and a running tag; one
                  pass folds two accumulators (a modular weighted sum and a parity
                  count) combined into the scalar result. Struct gains a field;
                  the result blends two computed quantities.
  complexity 3 -- the most elaborate: build a list, then REVERSE it in place by
                  pointer-splicing (a second structural pass), traverse the
                  reversed list once with a recursive accumulator that sums every
                  other node modularly, then a repaired teardown frees the
                  reversed list. Reversal + recursion + modular fold.

Every tier: self-complete warning-clean ISO C11 under
gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer and ASan/UBSan; entry
fn f_{idx}(int seed) returns a scalar long; discriminates (>=3 asserts, >=2
distinct expected values from a Python oracle that EXACTLY mirrors the C);
F6-overflow-safe (all node values bounded in [0, mod) with mod < ~120, small
fixed counts, modular accumulators stay in [0, mod), no unbounded multiply or
accumulation); every malloc is freed on every path via the repaired teardown.
"""


_SEEDS = [3, 17, 42, 8]


def _topic_29_params(idx, complexity=0):
    """Return tier-specific list length and shared bounded constants."""
    complexity = max(0, min(int(complexity), 3))
    n = 4 + (idx % 4)
    if complexity >= 1:
        n += 1
    if complexity == 3:
        n += 1
    return n, 1 + (idx % 7), idx % 11, 50 + (idx % 40)


def family_topic_29(idx, complexity=0):
    """Return a verified strict-C quadruplet for the use-after-free-repair family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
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


_TOPIC = "Diagnostic-Driven Repair: Repairing a -Wanalyzer-use-after-free from the diagnostic"


def _node_val(seed, i, mul, add, mod):
    """Floored (non-negative) modulo so the Python oracle matches C's truncated
    `%` for ANY seed sign (identical to plain `%` for the family's positive
    seeds; future-proofs C/Python parity against a negative seed)."""
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


def _oracle_topic_29(seed, idx, complexity=0):
    """Tier-specific use-after-free-repair oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _topic_29_params(idx, complexity)
    values = [_node_val(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 1:
        values = [value for value in values if value % 3 != 0]
    if complexity in (0, 1):
        return sum(value for value in values if value % 2 == 0) + sum(
            value % 2 != 0 for value in values
        )
    if complexity == 2:
        weighted = sum(
            value * (i + 1) for i, value in enumerate(values)
        ) % mod
        return weighted + sum(value % 2 != 0 for value in values)
    reversed_values = list(reversed(values))
    return sum(reversed_values[::2]) % mod


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: one list, single pass, repaired teardown.              #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n, mul, add, mod = _topic_29_params(idx, 0)
    seeds = _SEEDS
    exps = [_oracle_topic_29(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int val;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Build a list of n nodes (head holds node 0). NULL on OOM after\n"
        "   releasing any partial list (no leak). */\n"
        "static struct Node_%d *build_%d(int seed) {\n" % (idx, idx) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    size_t n = %d;\n" % n +
        "    for (size_t k = n; k > 0; --k) {\n"
        "        size_t i = k - 1;\n"
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *next = head->next;\n" % idx +
        "                free(head);\n"
        "                head = next;\n"
        "            }\n"
        "            return NULL;\n"
        "        }\n"
        "        node->val = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Node_%d *head = build_%d(seed);\n" % (idx, idx) +
        "    if (head == NULL) return -1;\n"
        "    long even_sum = 0;\n"
        "    long odd_count = 0;\n"
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->val %% 2 == 0) even_sum += cur->val;\n"
        "        else odd_count += 1;\n"
        "    }\n"
        "    /* Repaired teardown: capture next BEFORE free (no use-after-free). */\n"
        "    struct Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        struct Node_%d *next = cur->next;\n" % idx +
        "        free(cur);\n"
        "        cur = next;\n"
        "    }\n"
        "    return even_sum + odd_count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds one heap singly-linked list of %d nodes whose values are bounded in [0, %d) by a "
        "modular map, so per SEI CERT INT30-C/INT32-C neither a value nor the capped sum can overflow. "
        "A single forward pass computes (sum of EVEN values) + (count of ODD values). Per ISO C11 6.2.4 "
        "the lifetime of allocated storage ends at free, so reading cur->next after free(cur) -- the "
        "naive teardown -- is the -Wanalyzer-use-after-free diagnostic; the repaired teardown captures "
        "next = cur->next into a local BEFORE free(cur) (SEI CERT MEM30-C: do not access freed memory), "
        "and every node is freed (including the OOM path) so there is no leak. Distinct seeds yield "
        "distinct summaries, so the testbench discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement long %s(int seed): build a heap singly-linked list of %d bounded nodes, return "
        "(sum of even values) + (count of odd values), and tear the list down by capturing each node's "
        "next pointer before freeing it (repairing the -Wanalyzer-use-after-free)." % (fn, n)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter into a SECOND list, then summarize. Two teardowns.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n, mul, add, mod = _topic_29_params(idx, 1)
    seeds = _SEEDS
    exps = [_oracle_topic_29(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int val;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Free a whole list with the repaired idiom (next captured before free). */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *next = head->next;\n" % idx +
        "        free(head);\n"
        "        head = next;\n"
        "    }\n"
        "}\n\n"
        "/* Build a list of n nodes (head holds node 0). NULL on OOM (no leak). */\n"
        "static struct Node_%d *build_%d(int seed) {\n" % (idx, idx) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    size_t n = %d;\n" % n +
        "    for (size_t k = n; k > 0; --k) {\n"
        "        size_t i = k - 1;\n"
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_list_%d(head); return NULL; }\n" % idx +
        "        node->val = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Node_%d *src = build_%d(seed);\n" % (idx, idx) +
        "    if (src == NULL) return -1;\n"
        "    /* Pre-filter: copy nodes whose value is NOT a multiple of 3 into a\n"
        "       second list, freeing each source node with the repaired idiom. */\n"
        "    struct Node_%d *kept = NULL;\n" % idx +
        "    struct Node_%d *tail = NULL;\n" % idx +
        "    struct Node_%d *cur = src;\n" % idx +
        "    while (cur != NULL) {\n"
        "        struct Node_%d *next = cur->next;  /* capture before free */\n" % idx +
        "        if (cur->val %% 3 != 0) {\n"
        "            struct Node_%d *copy = malloc(sizeof *copy);\n" % idx +
        "            if (copy == NULL) {\n"
        "                free(cur);\n"
        "                free_list_%d(next);\n" % idx +
        "                free_list_%d(kept);\n" % idx +
        "                return -1;\n"
        "            }\n"
        "            copy->val = cur->val;\n"
        "            copy->next = NULL;\n"
        "            if (tail == NULL) { kept = copy; tail = copy; }\n"
        "            else { tail->next = copy; tail = copy; }\n"
        "        }\n"
        "        free(cur);\n"
        "        cur = next;\n"
        "    }\n"
        "    /* Summarize the filtered list. */\n"
        "    long even_sum = 0;\n"
        "    long odd_count = 0;\n"
        "    for (struct Node_%d *p = kept; p != NULL; p = p->next) {\n" % idx +
        "        if (p->val %% 2 == 0) even_sum += p->val;\n"
        "        else odd_count += 1;\n"
        "    }\n"
        "    free_list_%d(kept);\n" % idx +
        "    return even_sum + odd_count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds one heap list of %d nodes (values bounded in [0, %d) by a modular map, so per SEI "
        "CERT INT30-C/INT32-C no value or capped sum overflows), then runs a pre-processing FILTER pass "
        "that copies only the values not divisible by 3 into a SECOND list. The filter consumes the "
        "source list with the repaired teardown idiom -- next = cur->next captured BEFORE free(cur), per "
        "ISO C11 6.2.4 lifetime end and SEI CERT MEM30-C, repairing the -Wanalyzer-use-after-free that "
        "the naive `free(cur); cur = cur->next;` would trigger. A second pass summarizes the filtered "
        "list as (sum of evens) + (count of odds), and that list is freed with the same idiom. Every "
        "malloc is freed on every path (OOM included). Distinct seeds yield distinct results, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement long %s(int seed): build a heap list of %d bounded nodes, filter out values divisible "
        "by 3 into a second list (freeing each source node by capturing its next before free), then "
        "return (sum of evens) + (count of odds) over the filtered list and tear it down." % (fn, n)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- richer node (extra field) + two folded quantities.               #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n, mul, add, mod = _topic_29_params(idx, 2)
    seeds = _SEEDS
    exps = [_oracle_topic_29(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int val;\n"
        "    int weight;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Build a list of n nodes; node i carries val and weight = i+1.\n"
        "   NULL on OOM after releasing the partial list (no leak). */\n"
        "static struct Node_%d *build_%d(int seed) {\n" % (idx, idx) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    size_t n = %d;\n" % n +
        "    for (size_t k = n; k > 0; --k) {\n"
        "        size_t i = k - 1;\n"
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *next = head->next;\n" % idx +
        "                free(head);\n"
        "                head = next;\n"
        "            }\n"
        "            return NULL;\n"
        "        }\n"
        "        node->val = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        node->weight = (int)i + 1;\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Node_%d *head = build_%d(seed);\n" % (idx, idx) +
        "    if (head == NULL) return -1;\n"
        "    /* One pass folds TWO accumulators: a modular weighted sum and a\n"
        "       parity count. val < %d and weight <= %d, so val*weight stays well\n"
        "       within int and the modular reduction keeps wsum in [0, %d). */\n" % (mod, n, mod) +
        "    long wsum = 0;\n"
        "    long odd_count = 0;\n"
        "    for (struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        wsum = (wsum + (long)cur->val * cur->weight) %% %d;\n" % mod +
        "        if (cur->val %% 2 != 0) odd_count += 1;\n"
        "    }\n"
        "    /* Repaired teardown: capture next BEFORE free (no use-after-free). */\n"
        "    struct Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        struct Node_%d *next = cur->next;\n" % idx +
        "        free(cur);\n"
        "        cur = next;\n"
        "    }\n"
        "    return wsum + odd_count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a heap list whose richer node carries both a value (bounded in [0, %d) by a modular "
        "map) and a weight = index+1 (<= %d). A single pass folds TWO quantities: a modular weighted sum "
        "wsum = (wsum + val*weight) %% %d -- val*weight is at most (%d-1)*%d which is far within int per "
        "SEI CERT INT30-C/INT32-C, and the modular reduction keeps wsum in [0, %d) -- and a parity count "
        "of the odd values; the scalar result blends the two. The teardown is the repaired idiom: per "
        "ISO C11 6.2.4 storage lifetime ends at free, so next = cur->next is captured BEFORE free(cur) "
        "(SEI CERT MEM30-C), repairing the -Wanalyzer-use-after-free; every node is freed (OOM path "
        "included). Distinct seeds yield distinct blended results, so the testbench discriminates against "
        "any constant-return stub." % (idx, mod, n, mod, mod, n, mod)
    )
    instruction = (
        "Implement long %s(int seed): build a heap list of %d nodes, each carrying a bounded value and a "
        "weight (index+1); in one pass compute a modular weighted sum and a count of odd values, return "
        "their blend, and tear the list down by capturing each next before freeing." % (fn, n)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- in-place reversal + recursive modular fold over the reversed list.#
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n, mul, add, mod = _topic_29_params(idx, 3)
    seeds = _SEEDS
    exps = [_oracle_topic_29(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int val;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Build a list of n nodes (head holds node 0). NULL on OOM (no leak). */\n"
        "static struct Node_%d *build_%d(int seed) {\n" % (idx, idx) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    size_t n = %d;\n" % n +
        "    for (size_t k = n; k > 0; --k) {\n"
        "        size_t i = k - 1;\n"
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *next = head->next;\n" % idx +
        "                free(head);\n"
        "                head = next;\n"
        "            }\n"
        "            return NULL;\n"
        "        }\n"
        "        node->val = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "/* Reverse a singly-linked list in place by pointer-splicing. */\n"
        "static struct Node_%d *reverse_%d(struct Node_%d *head) {\n" % (idx, idx, idx) +
        "    struct Node_%d *prev = NULL;\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *next = head->next;\n" % idx +
        "        head->next = prev;\n"
        "        prev = head;\n"
        "        head = next;\n"
        "    }\n"
        "    return prev;\n"
        "}\n\n"
        "/* Recursive fold: sum every other node (positions 0,2,4,...) modulo M.\n"
        "   `take` is 1 when the current node is at an even position. */\n"
        "static long fold_%d(const struct Node_%d *head, int take) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    long rest = fold_%d(head->next, take ? 0 : 1);\n" % idx +
        "    long here = take ? head->val : 0;\n"
        "    return (here + rest) %% %d;\n" % mod +
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Node_%d *head = build_%d(seed);\n" % (idx, idx) +
        "    if (head == NULL) return -1;\n"
        "    /* Second structural pass: reverse the list in place. */\n"
        "    head = reverse_%d(head);\n" % idx +
        "    /* Recursive modular fold over the reversed list. */\n"
        "    long result = fold_%d(head, 1);\n" % idx +
        "    /* Repaired teardown: capture next BEFORE free (no use-after-free). */\n"
        "    struct Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        struct Node_%d *next = cur->next;\n" % idx +
        "        free(cur);\n"
        "        cur = next;\n"
        "    }\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a heap list of %d nodes (values bounded in [0, %d) by a modular map, so per SEI CERT "
        "INT30-C/INT32-C no value overflows), REVERSES it in place by pointer-splicing (a distinct second "
        "structural pass that captures next before relinking, never reading freed storage), then folds it "
        "with a recursive accumulator that sums every other node (positions 0,2,4,...) modulo %d, keeping "
        "the result in [0, %d). The teardown is the repaired idiom: per ISO C11 6.2.4 storage lifetime "
        "ends at free, so next = cur->next is captured BEFORE free(cur) (SEI CERT MEM30-C), repairing the "
        "-Wanalyzer-use-after-free that the naive `free(cur); cur = cur->next;` would raise; every node is "
        "freed (OOM path included). Distinct seeds yield distinct folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement long %s(int seed): build a heap list of %d bounded nodes, reverse it in place, "
        "recursively sum every other node modulo a small modulus, then tear the list down by capturing "
        "each node's next before freeing it (repairing the -Wanalyzer-use-after-free)." % (fn, n)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly ---------------------------------------------

def _pack(fn, seeds, exps, code, reasoning, instruction):
    asserts = "\n".join("    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_29_tests(idx, complexity=0):
    """Spec-derived seeds spanning use-after-free repair behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_29(seed, idx, complexity),
            discriminates_because=f"use-after-free-repair-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_29.gen_tests = gen_topic_29_tests


def gen_topic_29_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for use-after-free-repair outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_29(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_29(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_29.gen_negatives = gen_topic_29_negatives
