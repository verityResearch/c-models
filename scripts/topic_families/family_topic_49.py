"""Phase-2 family: linked-list mutation tracing, complexity-tiered.

Topic (kept EXACTLY): "Output Prediction & Execution Tracing: Tracing the final
state of a linked-list mutation".

Four structurally DISTINCT skeletons (not just different constants). Every level
builds a singly-linked list internally from the seed, applies a mutation that
rewrites the list topology, and traces the FINAL state down to a single scalar:

  complexity 0 -- baseline: build a list, REVERSE it in place, then return the
                  modular sum of value*(position+1) over the reversed list. One
                  builder + an in-place reversal + a single weighted traversal.
  complexity 1 -- + a pre-processing FILTER stage: build the list, delete every
                  node whose value is even (a second helper rewrites the list),
                  THEN reverse the survivors, then weighted-sum the result.
  complexity 2 -- a SECOND computed quantity folded in: build the list, split it
                  by parity into two sub-lists (a richer partition step), splice
                  the odd list after the even list, and fold a position-weighted
                  running accumulator that mixes value AND running length.
  complexity 3 -- a heap/second-pass variant: build the list, rotate it left by
                  k nodes (re-links the tail to the head and cuts), then make a
                  SECOND recursive pass that accumulates value*depth modularly
                  and folds in the normalized seed to prevent cyclic collapse.

Every level: self-complete ISO C11, entry fn f_{idx}(int seed), scalar int
return, discriminating (>=4 asserts, >=2 distinct expected from a Python oracle
that EXACTLY mirrors the C bit-for-bit), F6-overflow-safe (all node values
bounded in [0, mod) with mod < ~70, fixed small node counts, the accumulator
kept in [0, mod) by floored modulo on BOTH sides, no two-param multiply of
unbounded values, no unbounded accumulation), and one exact node arena is freed
on every owning path (no ASan leak, analyzer-clean).
"""

from functools import lru_cache


_TOPIC = "Output Prediction & Execution Tracing: Tracing the final state of a linked-list mutation"


def _params(idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    base_n = (5, 6, 6, 7)[complexity]
    return base_n + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30


def _tier3_seed_weight(idx):
    """Pick 1 or 2 so depth weights plus seed witness cannot cancel mod M."""
    n, _, _, mod = _params(idx, 3)
    return 2 if (n * (n + 1) // 2 + 1) % mod == 0 else 1


def _oracle_topic_49(seed, idx, complexity=0):
    """Mirror every topology mutation over compact Python value lists."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _params(idx, complexity)
    values = _build_vals(seed, n, mul, add, mod)
    if complexity == 0:
        values.reverse()
        return sum(value * (pos + 1) for pos, value in enumerate(values)) % mod
    if complexity == 1:
        values = [value for value in values if value % 2 != 0]
        values.reverse()
        return sum(value * (pos + 1) for pos, value in enumerate(values)) % mod
    if complexity == 2:
        values = ([value for value in values if value % 2 == 0]
                  + [value for value in values if value % 2 != 0])
        return sum(value + pos + 1 for pos, value in enumerate(values)) % mod
    k = 1 + idx % (n - 1)
    values = values[k:] + values[:k]
    depth_fold = sum(value * ((depth + 1) % mod)
                     for depth, value in enumerate(values))
    reduced_seed = ((seed % mod) + mod) % mod
    return (depth_fold + _tier3_seed_weight(idx) * reduced_seed) % mod


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_49(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_49(seed, idx, tier)
                != _oracle_topic_49(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_49(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 49 cannot find eight signed seeds")


def family_topic_49(idx, complexity=0):
    """Return a verified strict-C quadruplet for the linked-list-mutation family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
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


# --- shared oracle / C building blocks (mirror the C exactly) ----------------

def _build_vals(seed, n, mul, add, mod):
    """The list values in head->tail order (built by appending value i)."""
    reduced = ((seed % mod) + mod) % mod
    return [(reduced + i * mul + add) % mod for i in range(n)]


_BUILD_C = (
    "/* Build a list of n nodes; node i holds ((seed mod M)+i*mul+add) mod M.  */\n"
    "/* Bounded in [0, M) so per SEI CERT INT30-C/INT32-C nothing can overflow. */\n"
    "static Node_%(idx)d *build_%(idx)d(Node_%(idx)d *nodes, int reduced_seed, size_t n, int mul, int add, int mod) {\n"
    "    Node_%(idx)d head_sentinel;\n"
    "    head_sentinel.next = NULL;\n"
    "    Node_%(idx)d *tail = &head_sentinel;\n"
    "    for (size_t i = 0; i < n; ++i) {\n"
    "        Node_%(idx)d *node = &nodes[i];\n"
    "        node->val = (reduced_seed + (int)i * mul + add) %% mod;\n"
    "        node->next = NULL;\n"
    "        tail->next = node;\n"
    "        tail = node;\n"
    "    }\n"
    "    return head_sentinel.next;\n"
    "}\n"
)


def _struct_c(idx):
    return "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx)


# === complexity 0 : build + in-place reverse + weighted modular sum ===========

def _level0(idx, fn):
    n, mul, add, mod = _params(idx, 0)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_49(seed, idx, 0) for seed in seeds]

    sub = {"idx": idx}
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _struct_c(idx)
        + (_BUILD_C % sub) + "\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *nodes = malloc(%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    Node_%d *head = build_%d(nodes, sr, %d, %d, %d, %d);\n" % (idx, idx, n, mul, add, mod) +
        "    /* Mutation: reverse the list in place. */\n"
        "    Node_%d *prev = NULL;\n" % idx +
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        Node_%d *nx = cur->next;\n" % idx +
        "        cur->next = prev;\n"
        "        prev = cur;\n"
        "        cur = nx;\n"
        "    }\n"
        "    head = prev;\n"
        "    /* Trace: weighted modular sum over the reversed list. */\n"
        "    int acc = 0;\n"
        "    int pos = 0;\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        acc = (acc + p->val * (pos + 1)) %% %d;\n" % mod +
        "        ++pos;\n"
        "    }\n"
        "    free(nodes);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d nodes from the seed (every node value bounded in "
        "[0, %d) by a floored modular map, so per SEI CERT INT30-C/INT32-C neither a value nor the "
        "running accumulator -- itself reduced modulo %d after every step -- can overflow), then "
        "performs the classic in-place reversal that rewrites each node's `next` link (ISO C11 6.5.2.3 "
        "member access via `->` on a valid, non-freed pointer), and finally traces the reversed list "
        "with a position-weighted sum taken modulo %d. v*(pos+1) is bounded by mod*(n+1) < 2^31 so the "
        "per-step product is in range. The exact node arena is freed before return per SEI CERT MEM31-C "
        "(no leak, no double-free), and distinct seeds yield distinct reversed traces, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes (node i = "
        "((seed%%%d)+i*%d+%d)%%%d), reverse it in place, then return the sum modulo %d of "
        "value*(position+1) over the reversed list." % (fn, n, mod, mul, add, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Output Prediction & Execution Tracing: Tracing the final state of a linked-list mutation")


# === complexity 1 : delete-even FILTER pass + reverse + weighted sum =========

def _level1(idx, fn):
    n, mul, add, mod = _params(idx, 1)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_49(seed, idx, 1) for seed in seeds]

    sub = {"idx": idx}
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _struct_c(idx)
        + (_BUILD_C % sub) + "\n"
        "/* Pre-pass: delete every node whose value is even; returns the new head. */\n"
        "static Node_%d *drop_even_%d(Node_%d *head) {\n" % (idx, idx, idx) +
        "    Node_%d dummy;\n" % idx +
        "    dummy.next = head;\n"
        "    Node_%d *prev = &dummy;\n" % idx +
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        Node_%d *nx = cur->next;\n" % idx +
        "        if (cur->val %% 2 == 0) {\n"
        "            prev->next = nx;\n"
        "        } else {\n"
        "            prev = cur;\n"
        "        }\n"
        "        cur = nx;\n"
        "    }\n"
        "    return dummy.next;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *nodes = malloc(%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    Node_%d *head = build_%d(nodes, sr, %d, %d, %d, %d);\n" % (idx, idx, n, mul, add, mod) +
        "    /* Stage 1 (pre-pass): filter out even-valued nodes. */\n"
        "    head = drop_even_%d(head);\n" % idx +
        "    /* Stage 2: reverse the surviving (odd) nodes in place. */\n"
        "    Node_%d *prev = NULL;\n" % idx +
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        Node_%d *nx = cur->next;\n" % idx +
        "        cur->next = prev;\n"
        "        prev = cur;\n"
        "        cur = nx;\n"
        "    }\n"
        "    head = prev;\n"
        "    /* Trace: weighted modular sum over the surviving reversed list. */\n"
        "    int acc = 0;\n"
        "    int pos = 0;\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        acc = (acc + p->val * (pos + 1)) %% %d;\n" % mod +
        "        ++pos;\n"
        "    }\n"
        "    free(nodes);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d nodes from the seed (values bounded in [0, %d) by a "
        "floored modular map, so per SEI CERT INT30-C/INT32-C no value, product, or modular accumulator "
        "can overflow), then runs a two-stage mutation: stage 1 (drop_even) is a pre-processing filter "
        "that unlinks every even-valued node via a dummy-head sentinel; stage 2 reverses the surviving "
        "odd nodes in place. All nodes share one exact arena, retained across topology rewrites. The "
        "final trace is a position-weighted sum taken modulo %d over the rewritten list (ISO C11 6.5.2.3 "
        "`->` member access on valid pointers; v*(pos+1) < 2^31). The arena is freed once before return "
        "(no leak), and distinct seeds yield distinct survivor traces, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes (node i = "
        "((seed%%%d)+i*%d+%d)%%%d), delete every node whose value is even, reverse the survivors, "
        "then return the sum modulo %d of value*(position+1) over the result." %
        (fn, n, mod, mul, add, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Output Prediction & Execution Tracing: Tracing the final state of a linked-list mutation")


# === complexity 2 : parity-partition splice + dual-quantity fold =============

def _level2(idx, fn):
    n, mul, add, mod = _params(idx, 2)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_49(seed, idx, 2) for seed in seeds]

    sub = {"idx": idx}
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _struct_c(idx)
        + (_BUILD_C % sub) + "\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *nodes = malloc(%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    Node_%d *head = build_%d(nodes, sr, %d, %d, %d, %d);\n" % (idx, idx, n, mul, add, mod) +
        "    /* Mutation: partition by parity into an even list and an odd list. */\n"
        "    Node_%d even_d;\n" % idx +
        "    even_d.next = NULL;\n"
        "    Node_%d odd_d;\n" % idx +
        "    odd_d.next = NULL;\n"
        "    Node_%d *even_tail = &even_d;\n" % idx +
        "    Node_%d *odd_tail = &odd_d;\n" % idx +
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur != NULL) {\n"
        "        Node_%d *nx = cur->next;\n" % idx +
        "        cur->next = NULL;\n"
        "        if (cur->val %% 2 == 0) {\n"
        "            even_tail->next = cur;\n"
        "            even_tail = cur;\n"
        "        } else {\n"
        "            odd_tail->next = cur;\n"
        "            odd_tail = cur;\n"
        "        }\n"
        "        cur = nx;\n"
        "    }\n"
        "    /* Splice: even sub-list followed by the odd sub-list. */\n"
        "    even_tail->next = odd_d.next;\n"
        "    head = even_d.next;\n"
        "    /* Trace TWO folded quantities: value plus running length, modulo M. */\n"
        "    int acc = 0;\n"
        "    int run_len = 0;\n"
        "    for (Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        run_len += 1;\n"
        "        acc = (acc + p->val + run_len) %% %d;\n" % mod +
        "    }\n"
        "    free(nodes);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d nodes from the seed (values bounded in [0, %d) by a "
        "floored modular map, so per SEI CERT INT30-C/INT32-C nothing overflows), then performs a "
        "parity partition: every node is re-linked onto one of two sub-lists (even-valued vs odd-valued) "
        "built with dummy-head sentinels, after which the even sub-list is spliced ahead of the odd "
        "sub-list to form the mutated topology. The trace folds TWO quantities together -- each node's "
        "value AND the running length seen so far -- reduced modulo %d every step, so the accumulator "
        "stays in [0, %d). All re-linked nodes remain owned by one exact arena, which is freed once "
        "per SEI CERT MEM31-C (ISO C11 6.5.2.3 `->` access on valid "
        "pointers; no leak, no double-free). Distinct seeds yield distinct partition folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes (node i = "
        "((seed%%%d)+i*%d+%d)%%%d), partition the nodes by parity into an even sub-list and an odd "
        "sub-list, splice the even sub-list ahead of the odd one, then return the sum modulo %d of "
        "(value + running-length) over the spliced list." % (fn, n, mod, mul, add, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Output Prediction & Execution Tracing: Tracing the final state of a linked-list mutation")


# === complexity 3 : rotate-left-by-k + recursive depth-weighted second pass ===

def _level3(idx, fn):
    n, mul, add, mod = _params(idx, 3)

    def k_of(n_):
        return 1 + (idx % (n_ - 1)) if n_ > 1 else 0  # 1..n-1

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_49(seed, idx, 3) for seed in seeds]

    k = k_of(n)
    seed_weight = _tier3_seed_weight(idx)
    sub = {"idx": idx}
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _struct_c(idx)
        + (_BUILD_C % sub) + "\n"
        "/* Rotate the list left by k nodes: re-link the tail to the old head, then\n"
        "   cut after the (k)th node so the (k+1)th becomes the new head. */\n"
        "static Node_%d *rotate_left_%d(Node_%d *head, size_t k) {\n" % (idx, idx, idx) +
        "    if (head == NULL || k == 0) return head;\n"
        "    size_t len = 1;\n"
        "    Node_%d *tail = head;\n" % idx +
        "    while (tail->next != NULL) { tail = tail->next; ++len; }\n"
        "    k %%= len;\n"
        "    if (k == 0) return head;\n"
        "    Node_%d *new_tail = head;\n" % idx +
        "    for (size_t i = 1; i < k; ++i) new_tail = new_tail->next;\n"
        "    Node_%d *new_head = new_tail->next;\n" % idx +
        "    tail->next = head;\n"
        "    new_tail->next = NULL;\n"
        "    return new_head;\n"
        "}\n\n"
        "/* Recursive second pass: accumulate (value * depth) modulo M, depth 1-based. */\n"
        "static int depth_fold_%d(const Node_%d *p, int depth, int mod) {\n" % (idx, idx) +
        "    if (p == NULL) return 0;\n"
        "    int here = (p->val * (depth %% mod)) %% mod;\n"
        "    int rest = depth_fold_%d(p->next, depth + 1, mod);\n" % idx +
        "    return (here + rest) %% mod;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *nodes = malloc(%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    Node_%d *head = build_%d(nodes, sr, %d, %d, %d, %d);\n" % (idx, idx, n, mul, add, mod) +
        "    /* Mutation: rotate the list left by k nodes. */\n"
        "    head = rotate_left_%d(head, %d);\n" % (idx, k) +
        "    /* Trace: recursive depth-weighted modular fold over the rotated list. */\n"
        "    int acc = depth_fold_%d(head, 1, %d);\n" % (idx, mod) +
        "    free(nodes);\n"
        "    return (acc + %d * sr) %% %d;\n" % (seed_weight, mod) +
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d nodes from the seed (values bounded in [0, %d) by a "
        "floored modular map, so per SEI CERT INT30-C/INT32-C nothing overflows), then mutates the "
        "topology with a left-rotation by k=%d: it walks to the tail, re-links the tail to the old head "
        "to close the list, advances to the kth node, and cuts there so the (k+1)th node becomes the new "
        "head (k is reduced modulo the length so it is always a valid in-range offset). A SECOND, "
        "recursive pass (depth_fold) then folds value*(depth mod M) over the rotated list and adds "
        "the normalized seed witness with bound weight %d (chosen so depth weights cannot cancel all input shift), every "
        "intermediate reduced modulo %d so the result stays in [0, %d) and the depth factor is bounded "
        "by M (ISO C11 6.5.2.3 `->` access on valid pointers; the recursion depth is the fixed node "
        "count, no unbounded stack). The exact node arena is freed once before return per SEI CERT MEM31-C "
        "(no leak, no double-free -- the rotation only re-links). Distinct seeds yield "
        "distinct rotated depth-folds, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, k, seed_weight, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes (node i = "
        "((seed%%%d)+i*%d+%d)%%%d), rotate it left by %d nodes, then make a recursive pass returning "
        "the sum modulo %d of value*(1-based depth) plus %d times the normalized seed witness." %
        (fn, n, mod, mul, add, mod, k, mod, seed_weight)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Output Prediction & Execution Tracing: Tracing the final state of a linked-list mutation")


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 49 oracle seeds do not discriminate")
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


def gen_topic_49_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning linked-list topology mutations."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_49(seed, idx, complexity),
            discriminates_because=f"linked-mutation-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_49.gen_tests = gen_topic_49_tests


def gen_topic_49_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for linked-list topology traces."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_49(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_49(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_49.gen_negatives = gen_topic_49_negatives
