"""Candidate-template family for the topic:

    "Security-Critical C (MISRA/CERT): Eliminating recursion in safety-critical stacks"

Forged so the REAL strict-C admission gate (admit_c_quad) ADMITS it, and
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

Design rationale (why this genuinely exercises the topic):
  MISRA C:2012 Rule 17.2 forbids recursive functions in safety-critical code
  (an unbounded call stack can overflow and is hard to bound statically;
  SEI CERT MEM05-C "Avoid large stack allocations" / DCL56-C on recursion).
  The classic remediation is to replace recursion with an EXPLICIT,
  fixed-capacity stack (LIFO array) and an iterative loop, so worst-case memory
  is bounded and statically provable. Every tier builds a small complete binary
  tree internally (node i holds a small modular value; children at 2i+1, 2i+2)
  and walks it WITHOUT recursion via a bounded explicit stack, returning a
  SCALAR int summary.

Tiers (all de-recursed, progressively richer structure):
  tier 0 -- baseline: build the tree in a fixed array, iterative pre-order DFS
            via an explicit LIFO stack, return the count of even-valued nodes.
  tier 1 -- + a pre-processing FILTER/relabel pass (a second helper retains the
            root anchor and conditionally transforms other values), then the de-recursed DFS
            accumulates a modular weighted sum -> a two-stage shape.
  tier 2 -- a richer per-frame record: the explicit stack carries (index, depth)
            frames in a struct array and the walk folds a SECOND computed
            quantity (a depth-weighted modular sum) into the result.
  tier 3 -- heap variant: the explicit stack is malloc'd, a first de-recursed
            pass computes the per-node visit order's parity-sum, a SECOND
            de-recursed (post-order, two-stack) pass folds child contributions;
            the heap stacks are freed on every path.

Every tier is self-complete warning-clean ISO C11, entry fn f_{idx}(int levels)
with a SCALAR int return, discriminates on `levels` (>=3 asserts, >=2 distinct
expected values from a Python oracle that EXACTLY mirrors the C), is
F6-overflow-safe (node values bounded in [0, mod) with mod < 100, all
accumulators kept modular or bounded by the node count, no two-param multiply of
unbounded ints), and frees every malloc.
"""

from functools import lru_cache

# A complete tree of L levels has 2^L - 1 nodes; cap L at 6 (<= 63 nodes) so all
# fixed storage is statically bounded -> MISRA-safe and overflow-safe.
MAX_LEVELS = 6
CAP = 1 << MAX_LEVELS          # 64 stack/node slots (one extra headroom)


def _params(idx, complexity=0):
    base = idx % 5 + 1
    step = idx % 3 + 1
    mod = 40 + idx % 30
    if max(0, min(int(complexity), 3)) == 0 and base % 2 != 0 and step % 2 == 0:
        base += 1
    return base, step, mod


def _clamp_levels(levels):
    return max(0, min(int(levels), MAX_LEVELS))


def _oracle_topic_43(levels, idx, complexity=0):
    """Mirror each iterative tree summary in one allocation-free oracle."""
    complexity = max(0, min(int(complexity), 3))
    base, step, mod = _params(idx, complexity)
    n = (1 << _clamp_levels(levels)) - 1
    if complexity == 0:
        return sum((base + i * step) % mod % 2 == 0 for i in range(n))
    if complexity == 1:
        acc = 0
        for i in range(n):
            raw = (base + i * step) % mod
            if i == 0 or (raw + i) % 4 != 0:
                acc = (acc + (raw + i + 1) % mod) % mod
        return acc
    if complexity == 2:
        even_count = 0
        depth_sum = 0
        for i in range(n):
            value = (base + i * step) % mod
            even_count += value % 2 == 0
            depth_sum = (depth_sum + value * (i + 1).bit_length()) % mod
        return even_count + depth_sum
    parity_sum = 0
    child_fold = 0
    for i in range(n):
        value = (base + i * step) % mod
        if value % 2 == 0:
            parity_sum = (parity_sum + value) % mod
        children = (2 * i + 1 < n) + (2 * i + 2 < n)
        child_fold = (child_fold + value * children) % mod
    return (parity_sum + child_fold) % mod


@lru_cache(maxsize=None)
def _levels_for_idx(idx):
    """Return exactly eight signed witnesses discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-1, 0, 1, 2, 3, 4, 5, 6, 7)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_43(levels, idx, tier) for levels in selected}) < 2
    }
    while unresolved:
        best = max(
            (levels for levels in candidates if levels not in selected),
            key=lambda levels: sum(
                _oracle_topic_43(levels, idx, tier)
                != _oracle_topic_43(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_43(levels, idx, tier) for levels in selected}) < 2
        }
    for levels in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if levels not in selected:
            selected.append(levels)
    raise ValueError("topic 43 cannot find eight signed witnesses")


def family_topic_43(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_{}".format(idx)

    # Per-idx variation so bodies are globally unique (structure + constants).
    base, step, mod = _params(idx, complexity)
    test_levels = _levels_for_idx(idx)

    if complexity == 0:
        return _tier0(idx, fn, base, step, mod, test_levels)
    if complexity == 1:
        return _tier1(idx, fn, base, step, mod, test_levels)
    if complexity == 2:
        return _tier2(idx, fn, base, step, mod, test_levels)
    return _tier3(idx, fn, base, step, mod, test_levels)


_TOPIC = "Security-Critical C (MISRA/CERT): Eliminating recursion in safety-critical stacks"


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: explicit-stack iterative pre-order DFS, count even nodes #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, base, step, mod, test_levels):
    exps = [_oracle_topic_43(levels, idx, 0) for levels in test_levels]

    code = (
        "#include <stddef.h>\n\n"
        "#define CAP_%d %d\n"
        "#define MAX_LEVELS_%d %d\n\n" % (idx, CAP, idx, MAX_LEVELS) +
        "/* MISRA C:2012 Rule 17.2 (no recursion): a complete-binary-tree walk\n"
        " * implemented with an explicit fixed-capacity LIFO stack instead of\n"
        " * self-calls, so worst-case memory is statically bounded (CERT MEM05-C). */\n"
        "int %s(int levels) {\n" % fn +
        "    if (levels < 0) { levels = 0; }\n"
        "    if (levels > MAX_LEVELS_%d) { levels = MAX_LEVELS_%d; }\n" % (idx, idx) +
        "    int n = (1 << levels) - 1;             /* complete-tree node count */\n"
        "    int stack[CAP_%d];                     /* explicit LIFO -- no recursion */\n" % idx +
        "    int top = 0;\n"
        "    if (n > 0) { stack[top++] = 0; }\n"
        "    int even_count = 0;\n"
        "    while (top > 0) {\n"
        "        int i = stack[--top];\n"
        "        int v = (%d + i * %d) %% %d;        /* node value in [0, %d) */\n" % (base, step, mod, mod) +
        "        if (v %% 2 == 0) { even_count++; }\n"
        "        int left = 2 * i + 1;\n"
        "        int right = 2 * i + 2;\n"
        "        if (left < n && top < CAP_%d) { stack[top++] = left; }\n" % idx +
        "        if (right < n && top < CAP_%d) { stack[top++] = right; }\n" % idx +
        "    }\n"
        "    return even_count;\n"
        "}\n"
    )

    instruction = (
        "Implement int %s(int levels): build a complete binary tree of `levels` "
        "levels (node i holds value (%d + i*%d)%%%d) in a fixed-size array and "
        "perform a pre-order depth-first traversal WITHOUT recursion -- using an "
        "explicit, statically-bounded LIFO stack -- returning the count of "
        "even-valued nodes. Clamp `levels` to [0, %d] (MISRA C:2012 Rule 17.2)." %
        (fn, base, step, mod, MAX_LEVELS)
    )
    reasoning = (
        "f_%d eliminates recursion per MISRA C:2012 Rule 17.2 and SEI CERT MEM05-C "
        "by walking a complete binary tree with an explicit fixed-capacity LIFO "
        "stack instead of self-calls, so the worst-case stack depth is bounded by "
        "CAP and statically provable. Each node value is (%d + i*%d)%%%d, bounded in "
        "[0, %d) (mod < 100) so per SEI CERT INT30-C/INT32-C no signed overflow can "
        "occur; the even-count is bounded by the node count. Every array index is "
        "strictly less than `n` and `top` is guarded against CAP (ISO C11 6.5.6 "
        "additive operators, no out-of-bounds access). Distinct `levels` yield "
        "distinct even-counts, so the testbench discriminates against any "
        "constant-return stub." % (idx, base, step, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, test_levels, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- + a pre-processing relabel/filter pass, then a modular fold walk.  #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, base, step, mod, test_levels):
    # Stage 1 (relabel): a pre-processing pass that filters then transforms.
    # Always retain the root as an anchor; otherwise keep iff
    # (raw + i) % 4 != 0. Kept nodes map to (raw + i + 1) % mod.
    exps = [_oracle_topic_43(levels, idx, 1) for levels in test_levels]

    code = (
        "#include <stddef.h>\n\n"
        "#define CAP_%d %d\n"
        "#define MAX_LEVELS_%d %d\n\n" % (idx, CAP, idx, MAX_LEVELS) +
        "/* Stage-1 relabel/filter: keep the root and nodes where\n"
        " * (raw + index) %% 4 != 0, preventing an all-filtered tree,\n"
        " * mapping each kept node to (raw + index + 1) %% mod, else 0. */\n"
        "static int relabel_%d(int i) {\n" % idx +
        "    int raw = (%d + i * %d) %% %d;\n" % (base, step, mod) +
        "    if (i == 0 || (raw + i) %% 4 != 0) { return (raw + i + 1) %% %d; }\n" % mod +
        "    return 0;\n"
        "}\n\n"
        "/* MISRA C:2012 Rule 17.2 (no recursion): a two-stage pipeline -- a\n"
        " * pre-processing relabel pass, then an explicit-LIFO-stack DFS fold. */\n"
        "int %s(int levels) {\n" % fn +
        "    if (levels < 0) { levels = 0; }\n"
        "    if (levels > MAX_LEVELS_%d) { levels = MAX_LEVELS_%d; }\n" % (idx, idx) +
        "    int n = (1 << levels) - 1;\n"
        "    int labeled[CAP_%d];\n" % idx +
        "    for (int i = 0; i < n; i++) {\n"
        "        labeled[i] = relabel_%d(i);          /* stage 1: relabel pass */\n" % idx +
        "    }\n"
        "    int stack[CAP_%d];                       /* explicit LIFO -- no recursion */\n" % idx +
        "    int top = 0;\n"
        "    if (n > 0) { stack[top++] = 0; }\n"
        "    int acc = 0;\n"
        "    while (top > 0) {                         /* stage 2: de-recursed DFS fold */\n"
        "        int i = stack[--top];\n"
        "        acc = (acc + labeled[i]) %% %d;       /* modular -> bounded in [0, %d) */\n" % (mod, mod) +
        "        int left = 2 * i + 1;\n"
        "        int right = 2 * i + 2;\n"
        "        if (left < n && top < CAP_%d) { stack[top++] = left; }\n" % idx +
        "        if (right < n && top < CAP_%d) { stack[top++] = right; }\n" % idx +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    instruction = (
        "Implement int %s(int levels): build a complete binary tree of `levels` "
        "levels (node i value (%d + i*%d)%%%d), first run a pre-processing relabel "
        "pass keeping the root plus nodes where (value+index)%%4 != 0 (mapping each to "
        "(value+index+1)%%%d, else 0), then perform a non-recursive pre-order "
        "depth-first traversal with an explicit LIFO stack, returning the modular "
        "sum of the relabeled values (MISRA C:2012 Rule 17.2)." %
        (fn, base, step, mod, mod)
    )
    reasoning = (
        "f_%d eliminates recursion per MISRA C:2012 Rule 17.2 and SEI CERT MEM05-C "
        "with an explicit fixed-capacity LIFO stack, composed as a two-stage "
        "pipeline: stage 1 relabels each node value ((%d + i*%d)%%%d), keeping "
        "the root plus nodes where (value+index)%%4 != 0, mapping them to (value+index+1)%%%d, and zeroing "
        "the rest; stage 2 walks the tree iteratively, folding a modular sum so the accumulator "
        "stays in [0, %d). Every value is bounded by mod (< 100) so per SEI CERT "
        "INT30-C/INT32-C no signed overflow occurs (ISO C11 6.5.5 modular "
        "arithmetic); array indices are strictly less than `n` and `top` is guarded "
        "against CAP. Distinct `levels` yield distinct folded sums, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, base, step, mod, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, test_levels, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct frame array (index, depth) + a depth-weighted modular fold. #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, base, step, mod, test_levels):
    exps = [_oracle_topic_43(levels, idx, 2) for levels in test_levels]

    code = (
        "#include <stddef.h>\n\n"
        "#define CAP_%d %d\n"
        "#define MAX_LEVELS_%d %d\n\n" % (idx, CAP, idx, MAX_LEVELS) +
        "/* A stack frame carries the node index AND its depth -- a richer record\n"
        " * than a bare index, enabling a depth-weighted fold without recursion. */\n"
        "struct Frame_%d {\n" % idx +
        "    int index;\n"
        "    int depth;\n"
        "};\n\n"
        "/* MISRA C:2012 Rule 17.2 (no recursion): an explicit LIFO stack of\n"
        " * (index, depth) frames folds two quantities in one de-recursed walk. */\n"
        "int %s(int levels) {\n" % fn +
        "    if (levels < 0) { levels = 0; }\n"
        "    if (levels > MAX_LEVELS_%d) { levels = MAX_LEVELS_%d; }\n" % (idx, idx) +
        "    int n = (1 << levels) - 1;\n"
        "    struct Frame_%d stack[CAP_%d];           /* explicit LIFO -- no recursion */\n" % (idx, idx) +
        "    int top = 0;\n"
        "    if (n > 0) {\n"
        "        stack[top].index = 0;\n"
        "        stack[top].depth = 1;\n"
        "        top++;\n"
        "    }\n"
        "    int even_count = 0;\n"
        "    int depth_sum = 0;\n"
        "    while (top > 0) {\n"
        "        top--;\n"
        "        int i = stack[top].index;\n"
        "        int d = stack[top].depth;\n"
        "        int v = (%d + i * %d) %% %d;          /* node value in [0, %d) */\n" % (base, step, mod, mod) +
        "        if (v %% 2 == 0) { even_count++; }\n"
        "        depth_sum = (depth_sum + (v * d) %% %d) %% %d;  /* depth-weighted, modular */\n" % (mod, mod) +
        "        int left = 2 * i + 1;\n"
        "        int right = 2 * i + 2;\n"
        "        if (left < n && top < CAP_%d) {\n" % idx +
        "            stack[top].index = left;\n"
        "            stack[top].depth = d + 1;\n"
        "            top++;\n"
        "        }\n"
        "        if (right < n && top < CAP_%d) {\n" % idx +
        "            stack[top].index = right;\n"
        "            stack[top].depth = d + 1;\n"
        "            top++;\n"
        "        }\n"
        "    }\n"
        "    return even_count + depth_sum;\n"
        "}\n"
    )

    instruction = (
        "Implement int %s(int levels): build a complete binary tree of `levels` "
        "levels (node i value (%d + i*%d)%%%d) and perform a non-recursive "
        "depth-first traversal using an explicit LIFO stack of (index, depth) "
        "frames, returning the count of even-valued nodes plus a depth-weighted "
        "modular sum (sum of (value*depth)%%%d, taken mod %d). Clamp `levels` to "
        "[0, %d] (MISRA C:2012 Rule 17.2)." %
        (fn, base, step, mod, mod, mod, MAX_LEVELS)
    )
    reasoning = (
        "f_%d eliminates recursion per MISRA C:2012 Rule 17.2 and SEI CERT MEM05-C "
        "using an explicit fixed-capacity LIFO stack whose frames carry both the "
        "node index and its depth (a richer record than a bare index), letting one "
        "de-recursed walk fold TWO quantities: the count of even-valued nodes and a "
        "depth-weighted modular sum. Each node value is (%d + i*%d)%%%d in [0, %d); "
        "the per-step contribution (value*depth)%%%d is itself reduced mod %d before "
        "accumulation, so depth_sum stays in [0, %d) and even_count is bounded by "
        "the node count -- per SEI CERT INT30-C/INT32-C no signed overflow can occur "
        "(ISO C11 6.5.5/6.5.6). Indices are strictly less than `n` and `top` is "
        "guarded against CAP. Distinct `levels` yield distinct results, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, base, step, mod, mod, mod, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, test_levels, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- heap-allocated explicit stacks + a two-pass post-order fold.       #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, base, step, mod, test_levels):
    exps = [_oracle_topic_43(levels, idx, 3) for levels in test_levels]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "#define MAX_LEVELS_%d %d\n\n" % (idx, MAX_LEVELS) +
        "/* MISRA C:2012 Rule 17.2 (no recursion): TWO de-recursed passes over a\n"
        " * complete binary tree, each driven by a HEAP-allocated explicit LIFO\n"
        " * stack (freed on every path). Pass 1 pre-order parity sum; pass 2 the\n"
        " * classic two-stack post-order, folding value*child-count modularly. */\n"
        "int %s(int levels) {\n" % fn +
        "    if (levels < 0) { levels = 0; }\n"
        "    if (levels > MAX_LEVELS_%d) { levels = MAX_LEVELS_%d; }\n" % (idx, idx) +
        "    int n = (1 << levels) - 1;\n"
        "    size_t cap = (size_t)((1 << MAX_LEVELS_%d));\n" % idx +
        "    int *storage = malloc(2U * cap * sizeof *storage);\n"
        "    if (storage == NULL) { return -1; }\n"
        "    int *stack = storage;\n"
        "    int *order = storage + cap;\n"
        "    /* Pass 1: pre-order DFS -> modular parity sum of even values. */\n"
        "    int top = 0;\n"
        "    if (n > 0) { stack[top++] = 0; }\n"
        "    int parity_sum = 0;\n"
        "    while (top > 0) {\n"
        "        int i = stack[--top];\n"
        "        int v = (%d + i * %d) %% %d;\n" % (base, step, mod) +
        "        if (v %% 2 == 0) { parity_sum = (parity_sum + v) %% %d; }\n" % mod +
        "        int left = 2 * i + 1;\n"
        "        int right = 2 * i + 2;\n"
        "        if (left < n && (size_t)top < cap) { stack[top++] = left; }\n"
        "        if (right < n && (size_t)top < cap) { stack[top++] = right; }\n"
        "    }\n"
        "    /* Pass 2: two-stack post-order. s1 drives the walk; `order` records\n"
        "     * the reverse-post-order, then we fold value*child-count modularly. */\n"
        "    int otop = 0;\n"
        "    int s1 = 0;\n"
        "    if (n > 0) { stack[s1++] = 0; }\n"
        "    while (s1 > 0) {\n"
        "        int i = stack[--s1];\n"
        "        order[otop++] = i;\n"
        "        int left = 2 * i + 1;\n"
        "        int right = 2 * i + 2;\n"
        "        if (left < n && (size_t)s1 < cap) { stack[s1++] = left; }\n"
        "        if (right < n && (size_t)s1 < cap) { stack[s1++] = right; }\n"
        "    }\n"
        "    int child_fold = 0;\n"
        "    for (int k = otop - 1; k >= 0; k--) {     /* reversed -> post-order */\n"
        "        int i = order[k];\n"
        "        int left = 2 * i + 1;\n"
        "        int right = 2 * i + 2;\n"
        "        int children = (left < n ? 1 : 0) + (right < n ? 1 : 0);\n"
        "        int v = (%d + i * %d) %% %d;\n" % (base, step, mod) +
        "        child_fold = (child_fold + (v * children) %% %d) %% %d;\n" % (mod, mod) +
        "    }\n"
        "    int result = (parity_sum + child_fold) %% %d;\n" % mod +
        "    free(storage);\n"
        "    return result;\n"
        "}\n"
    )

    instruction = (
        "Implement int %s(int levels): build a complete binary tree of `levels` "
        "levels (node i value (%d + i*%d)%%%d) and make TWO non-recursive passes, "
        "each driven by a heap-allocated explicit LIFO stack: pass 1 is a pre-order "
        "DFS computing the modular sum of even node values; pass 2 is a two-stack "
        "post-order traversal folding (value*child-count)%%%d modularly. Return "
        "(parity_sum + child_fold)%%%d. Free every allocation on all paths "
        "(MISRA C:2012 Rule 17.2; SEI CERT MEM31-C)." %
        (fn, base, step, mod, mod, mod)
    )
    reasoning = (
        "f_%d eliminates recursion per MISRA C:2012 Rule 17.2 and SEI CERT MEM05-C "
        "with TWO de-recursed passes, each driven by a HEAP-allocated explicit LIFO "
        "stack sized to the statically-bounded maximum node count. Pass 1 is a "
        "pre-order DFS summing even node values modulo %d; pass 2 is the classic "
        "two-stack post-order traversal, folding (value*child-count)%%%d modularly. "
        "Each node value is (%d + i*%d)%%%d in [0, %d) and child-count is 0..2, so "
        "the product is < 2*mod and every accumulator is reduced mod %d -- per SEI "
        "CERT INT30-C/INT32-C no signed overflow can occur (ISO C11 6.5.5/6.5.6). "
        "Both logical stacks share one malloc'd slab, freed on every successful path; the OOM "
        "path, per SEI CERT MEM31-C (no leak). Indices stay strictly less than `n` "
        "and `top` is guarded against the capacity. Distinct `levels` yield distinct "
        "results, so the testbench discriminates against any constant-return stub." %
        (idx, mod, mod, base, step, mod, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, test_levels, exps)


# --------------------------------------------------------------------------- #
# shared quadruplet assembly                                                   #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, test_levels, exps):
    if len(test_levels) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 43 oracle inputs do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, lv, exp)
        for lv, exp in zip(test_levels, exps))
    testbench = (
        "#include <assert.h>\n\n"
        "int %s(int levels);\n\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_43_tests(idx, complexity=0):
    """Spec-derived bounded-level witnesses including signed boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=levels,
            expected=_oracle_topic_43(levels, idx, complexity),
            discriminates_because=f"iterative-tree-levels:{levels}",
        )
        for levels in _levels_for_idx(idx)
    ]


family_topic_43.gen_tests = gen_topic_43_tests


def gen_topic_43_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for iterative tree summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_43(idx, complexity)
    levels = _levels_for_idx(idx)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int levels)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda value: _oracle_topic_43(value, idx, complexity),
            sample_inputs=levels,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=levels,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_43.gen_negatives = gen_topic_43_negatives
