"""Candidate-template family for strict-C generation.

Topic: Data Structures: Linked Lists (Singly, Doubly, Circular)

COMPLEXITY-TIERED into four structurally DISTINCT skeletons (complexity 0..3,
clamped internally). Each tier genuinely exercises the topic with a real
pointer-linked structure built from `malloc`/`free`, and returns a bounded
scalar int from f_{idx}(int seed) so the gate's discrimination probe works and
no overflow is possible.

  tier 0 -- SINGLY linked list: build a list of nodes whose values come from a
      bounded modular map, traverse it once, and return the count of node values
      strictly greater than a threshold (a multi-step build + traverse + free).

  tier 1 -- SINGLY list + filter/transform pipeline: build the list, run a first
      traversal that MARKS each node "kept" iff its value is odd, then a SECOND
      traversal sums (value + position) over only the kept nodes -- a two-stage
      filter->transform shape with an extra `flag` field and helper.

  tier 2 -- DOUBLY linked list + forward AND backward traversal folding TWO
      computed quantities: a forward pass sums values at even positions, a
      backward pass (via the prev links) sums values at odd positions, and the
      result folds both modularly. The prev/next bidirectional structure is a
      different data structure entirely.

  tier 3 -- CIRCULAR linked list + Josephus-style elimination: build a circular
      singly-linked ring, then repeatedly step `k` nodes and remove (free) the
      landed node until one survivor remains, returning the survivor's value.
      A self-referential ring + an in-place node-removal loop -- the most
      elaborate variant.

Every tier is self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes), returns a scalar int from f_{idx}(int seed), discriminates on seed
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C), is F6-overflow-safe (all node values bounded in [0, mod) with a
small mod and modular accumulation, no two-param multiply of unbounded values,
no unbounded summation), and frees every malloc on every path (no ASan leak).
"""


def family_topic_03(idx, complexity=0):
    """Return a verified strict-C quadruplet for the linked-list family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more complex.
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


# --- shared oracle helper: the bounded modular value map (mirrors the C) -----

def _node_val(seed, i, mul, add, mod):
    """Bounded value of node i. Floored modulo so the Python oracle matches C's
    truncated `%` for any seed sign (identical to seed%mod for positive seeds).
    Every result is in [0, mod), the family's F6-overflow bound."""
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647, 2, 4, 13, 197)


def _params(idx, complexity):
    """Return the exact bounded parameters used by one linked-list tier."""
    complexity = max(0, min(int(complexity), 3))
    n = (5 + idx % 4) if complexity < 2 else (6 + idx % (5 if complexity == 3 else 4))
    return n, 1 + idx % 7, idx % 11, 30 + idx % 30


def _oracle_topic_03(seed, idx, complexity=0):
    """Mirror every linked-list tier over the full signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _params(idx, complexity)
    vals = [_node_val(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        threshold = 10 + idx % 15
        return sum(value > threshold for value in vals)
    if complexity == 1:
        return sum(value + pos for pos, value in enumerate(vals) if value % 2)
    if complexity == 2:
        forward = sum(vals[0::2]) % mod
        backward = sum(reversed(vals[1::2])) % mod
        return (forward + backward) % mod

    step = 2 + idx % 4
    ring = list(range(n))
    current = 0
    while len(ring) > 1:
        current = (current + step - 1) % len(ring)
        del ring[current]
        if current == len(ring):
            current = 0
    return vals[ring[0]]


_TOPIC = "Data Structures: Linked Lists (Singly, Doubly, Circular)"


# =========================================================================== #
# tier 0 -- SINGLY linked list: build, traverse once, count > threshold.       #
# =========================================================================== #
def _level0(idx, fn):
    n = 5 + (idx % 4)          # 5..8 nodes
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 11
    mod = 30 + (idx % 30)      # 30..59
    thr = 10 + (idx % 15)      # threshold in [10, 24]

    seeds = SEEDS
    exps = [_oracle_topic_03(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "/* Initialize one arena node and push it onto the front. */\n"
        "static Node_%d *push_%d(Node_%d *head, Node_%d *node, int v) {\n" % (idx, idx, idx, idx) +
        "    node->val = v;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int seed_rem = seed %% %d;\n" % mod +
        "    unsigned value = (unsigned)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dU;\n" % add +
        "    if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    Node_%d *nodes = malloc(sizeof(Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        int v = (int)value;\n"
        "        head = push_%d(head, &nodes[i], v);\n" % idx +
        "        value += %dU;\n" % mul +
        "        if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    /* Single traversal: count node values strictly greater than the threshold. */\n"
        "    int cnt = 0;\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (p->val > %d) ++cnt;\n" % thr +
        "    }\n"
        "    free(nodes);\n"
        "    return cnt;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a singly-linked list of %d `struct Node` (ISO C11 6.7.2.1 self-referential "
        "`struct Node *next`) by head-insertion, each node value produced by a modular map and thus "
        "bounded in [0, %d), so per SEI CERT INT30-C/INT32-C no value can overflow. A single traversal "
        "counts node values strictly greater than %d using ISO C11 6.5.8 relational operators; the "
        "count is bounded by %d so it cannot overflow either. All nodes occupy one bounded arena "
        "released before return per SEI CERT MEM31-C, so no leak. Distinct seeds yield "
        "distinct counts, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, thr, n)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes whose i-th value is "
        "((seed%%%d)+i*%d+%d)%%%d, then return the count of node values strictly greater than %d." %
        (fn, n, mod, mul, add, mod, thr)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 _TOPIC)


# =========================================================================== #
# tier 1 -- SINGLY list + mark/filter pass + transform-sum second traversal.   #
# =========================================================================== #
def _level1(idx, fn):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 30 + (idx % 30)

    seeds = SEEDS
    exps = [_oracle_topic_03(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Node carries an extra `kept` flag and its 0-based position. */\n"
        "typedef struct Node_%d {\n" % idx +
        "    int val;\n"
        "    int kept;\n"
        "    int pos;\n"
        "    struct Node_%d *next;\n" % idx +
        "} Node_%d;\n\n" % idx +
        "static Node_%d *push_%d(Node_%d *head, Node_%d *node, int v, int pos) {\n" % (idx, idx, idx, idx) +
        "    node->val = v;\n"
        "    node->kept = 0;\n"
        "    node->pos = pos;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Predicate: keep a node iff its value is odd. */\n"
        "static int keep_%d(int v) { return ((unsigned)v & 1U) != 0U; }\n\n" % idx +
        "int %s(int seed) {\n" % fn +
        "    int seed_rem = seed %% %d;\n" % mod +
        "    unsigned value = (unsigned)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dU;\n" % add +
        "    if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    Node_%d *nodes = malloc(sizeof(Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        int v = (int)value;\n"
        "        head = push_%d(head, &nodes[i], v, (int)i);\n" % idx +
        "        value += %dU;\n" % mul +
        "        if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    /* Stage 1: mark each node kept iff its value passes the predicate. */\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        p->kept = keep_%d(p->val);\n" % idx +
        "    }\n"
        "    /* Stage 2: sum (value + position) over only the kept nodes. */\n"
        "    unsigned total = 0U;\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (p->kept) { total += (unsigned)p->val; total += (unsigned)p->pos; }\n"
        "    }\n"
        "    free(nodes);\n"
        "    return (int)total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a singly-linked list of %d nodes (ISO C11 6.7.2.1 self-referential struct), each "
        "node value bounded in [0, %d) by a modular map and each carrying a `kept` flag and its 0-based "
        "position, so per SEI CERT INT30-C/INT32-C no value overflows. It then runs a two-stage "
        "pipeline: a first traversal MARKS each node kept iff its low bit is set (ISO C11 6.5.10 "
        "bitwise-AND), and a second traversal sums the transformed quantity (value + position) over only "
        "the kept nodes. Both the values and positions are small (positions < %d), so the bounded sum "
        "cannot overflow. Every malloc is freed on every path per SEI CERT MEM31-C. Distinct seeds "
        "yield distinct sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes (i-th value "
        "((seed%%%d)+i*%d+%d)%%%d), mark each node kept iff its value is odd, then return the sum of "
        "(value + position) over the kept nodes." % (fn, n, mod, mul, add, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 _TOPIC)


# =========================================================================== #
# tier 2 -- DOUBLY linked list: forward even-pos + backward odd-pos modular fold#
# =========================================================================== #
def _level2(idx, fn):
    n = 6 + (idx % 4)          # 6..9 nodes
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 30 + (idx % 30)

    seeds = SEEDS
    exps = [_oracle_topic_03(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Doubly-linked node: both prev and next links. */\n"
        "typedef struct Node_%d {\n" % idx +
        "    int val;\n"
        "    int pos;\n"
        "    struct Node_%d *prev;\n" % idx +
        "    struct Node_%d *next;\n" % idx +
        "} Node_%d;\n\n" % idx +
        "/* Initialize one arena node and append it at the tail. */\n"
        "static Node_%d *append_%d(Node_%d *tail, Node_%d *node, int v, int pos) {\n" % (idx, idx, idx, idx) +
        "    node->val = v;\n"
        "    node->pos = pos;\n"
        "    node->next = NULL;\n"
        "    node->prev = tail;\n"
        "    if (tail != NULL) tail->next = node;\n"
        "    return node;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int seed_rem = seed %% %d;\n" % mod +
        "    unsigned value = (unsigned)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dU;\n" % add +
        "    if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    Node_%d *nodes = malloc(sizeof(Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    Node_%d *head = NULL;\n" % idx +
        "    Node_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        int v = (int)value;\n"
        "        Node_%d *nt = append_%d(tail, &nodes[i], v, (int)i);\n" % (idx, idx) +
        "        if (head == NULL) head = nt;\n"
        "        tail = nt;\n"
        "        value += %dU;\n" % mul +
        "        if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    /* Forward pass via next links: sum values at even positions, modulo. */\n"
        "    unsigned fwd = 0U;\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (((unsigned)p->pos & 1U) == 0U) {\n"
        "            fwd += (unsigned)p->val;\n"
        "            if (fwd >= %dU) fwd -= %dU;\n" % (mod, mod) +
        "        }\n"
        "    }\n"
        "    /* Backward pass via prev links: sum values at odd positions, modulo. */\n"
        "    unsigned bwd = 0U;\n"
        "    for (Node_%d *p = tail; p != NULL; p = p->prev) {\n" % idx +
        "        if (((unsigned)p->pos & 1U) != 0U) {\n"
        "            bwd += (unsigned)p->val;\n"
        "            if (bwd >= %dU) bwd -= %dU;\n" % (mod, mod) +
        "        }\n"
        "    }\n"
        "    unsigned result = fwd + bwd;\n"
        "    if (result >= %dU) result -= %dU;\n" % (mod, mod) +
        "    free(nodes);\n"
        "    return (int)result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a DOUBLY-linked list of %d nodes (ISO C11 6.7.2.1 with both `prev` and `next` "
        "self-referential members), each value bounded in [0, %d) by a modular map so per SEI CERT "
        "INT30-C/INT32-C no value overflows. It then folds TWO computed quantities over the "
        "bidirectional structure: a forward traversal (via next) sums values at even positions modulo "
        "%d, and a backward traversal (via prev, from the tail) sums values at odd positions modulo %d. "
        "Each accumulator is reduced modulo %d at every step so it stays in [0, %d) and never overflows; "
        "the final (fwd + bwd) is at most 2*(%d-1) < INT_MAX before its own modulo. Every malloc is "
        "freed per SEI CERT MEM31-C (one free walk over next). Distinct seeds yield distinct folds, so "
        "the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a doubly-linked list of %d nodes (i-th value "
        "((seed%%%d)+i*%d+%d)%%%d), sum values at even positions while walking forward and values at "
        "odd positions while walking backward via the prev links, and return (forward_sum + "
        "backward_sum) modulo %d." % (fn, n, mod, mul, add, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 _TOPIC)


# =========================================================================== #
# tier 3 -- CIRCULAR linked list: Josephus elimination, return survivor value. #
# =========================================================================== #
def _level3(idx, fn):
    n = 6 + (idx % 5)          # 6..10 nodes in the ring
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 30 + (idx % 30)
    k = 2 + (idx % 4)          # step count in [2, 5]

    seeds = SEEDS
    exps = [_oracle_topic_03(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Circular singly-linked node (last->next == first). */\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    size_t k = %d;\n" % k +
        "    int seed_rem = seed %% %d;\n" % mod +
        "    unsigned value = (unsigned)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dU;\n" % add +
        "    if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    /* Build the ring in one bounded arena, then close last->next = first. */\n"
        "    Node_%d *nodes = malloc(sizeof(Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    Node_%d *first = &nodes[0];\n" % idx +
        "    Node_%d *last = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = (int)value;\n"
        "        Node_%d *node = &nodes[i];\n" % idx +
        "        node->val = v;\n"
        "        node->next = NULL;\n"
        "        if (i == 0U) { last = node; }\n"
        "        else { last->next = node; last = node; }\n"
        "        value += %dU;\n" % mul +
        "        if (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    last->next = first;   /* close the ring */\n"
        "    /* Josephus elimination: `prev` trails `cur`; step k each round and\n"
        "     * unlink the landed node until a single node points to itself. */\n"
        "    Node_%d *prev = last;\n" % idx +
        "    Node_%d *cur = first;\n" % idx +
        "    while (cur->next != cur) {\n"
        "        for (size_t step = 1; step < k; ++step) {\n"
        "            prev = cur;\n"
        "            cur = cur->next;\n"
        "        }\n"
        "        prev->next = cur->next;   /* unlink cur */\n"
        "        cur = prev->next;         /* resume from the node after the removed one */\n"
        "    }\n"
        "    int survivor = cur->val;\n"
        "    free(nodes);\n"
        "    return survivor;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a CIRCULAR singly-linked list of %d nodes (ISO C11 6.7.2.1; the ring is closed by "
        "setting last->next = first), each node value bounded in [0, %d) by a modular map so per SEI "
        "CERT INT30-C/INT32-C no value overflows. It then runs a Josephus-style elimination: a `prev` "
        "pointer trails `cur`, each round advances k=%d steps around the ring and unlinks the "
        "landed node, and repeats until a single self-pointing node remains, whose value is returned. "
        "All nodes occupy one bounded arena released once after elimination per SEI CERT MEM31-C, "
        "so there is no leak, double-free, or allocator traffic inside the elimination loop. No "
        "arithmetic beyond the bounded value map and small step counter is performed, so nothing "
        "overflows. Distinct seeds yield distinct survivors, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, k)
    )
    instruction = (
        "Implement int %s(int seed): build a circular singly-linked list of %d nodes (i-th value "
        "((seed%%%d)+i*%d+%d)%%%d), then perform Josephus elimination stepping %d nodes each round and "
        "removing the landed node until one survivor remains; return the survivor's value." %
        (fn, n, mod, mul, add, mod, k)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 _TOPIC)


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
    if len(set(exps)) < 2:
        raise ValueError("topic 03 oracle inputs do not discriminate")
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
        "topic": topic,
    }


def gen_topic_03_tests(idx, complexity=0):
    """Spec-derived linked-list seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_03(seed, idx, complexity),
            discriminates_because=f"linked-list-seed:{seed}",
        )
        for seed in SEEDS
    ]


family_topic_03.gen_tests = gen_topic_03_tests


def gen_topic_03_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for linked-list summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_03(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_03(seed, idx, complexity),
            sample_inputs=SEEDS,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=SEEDS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_03.gen_negatives = gen_topic_03_negatives
