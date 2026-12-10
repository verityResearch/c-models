"""Diagnostic-Driven Repair family: correcting a UBSan signed-integer-overflow
finding, COMPLEXITY-TIERED into four structurally distinct skeletons
(complexity 0..3, clamped internally).

Scenario thread (kept across every tier): a routine accumulated/combined a run
of int-derived quantities directly in `int`; UBSan flagged signed integer
overflow (ISO C11 6.5 p5 -> undefined behavior). The REPAIR, in every tier,
bounds each derived quantity in [0, mod) via a floored modular map (mod < 1000)
and folds in bounded unsigned arithmetic with subtraction-based reductions, so
no intermediate ever overflows (SEI CERT INT30-C / INT32-C). Each tier under
test is the CORRECTED, overflow-free implementation.

  Level 0 -- the compact repair: build a small buffer of `n` bounded values from
    the seed, fold them with a modular running accumulator (the overflow-free
    replacement for the defective int sum), and return that scalar. One entry
    point with a single forward pass.

  Level 1 -- + a pre-filter stage: a second helper marks each value "kept" iff a
    predicate holds (value not a multiple of 3); a second pass folds modularly
    only the kept values, plus a count. Adds a predicate helper and a two-stage
    filter->fold shape absent at level 0.

  Level 2 -- a richer record + a second computed quantity folded into the result:
    parse values into a `struct Cell {int val; int rank;}` array, insertion-sort
    by value, then fold TWO quantities (a modular sum of the sorted values and a
    modular weighted sum val*rank, implemented by bounded repeated addition +
    subtraction reduction) and combine them. A struct array + a second statistic.

  Level 3 -- heap-allocated singly-linked list + two traversals + recursion:
    link bounded values within one exact malloc'd `struct Node` arena, traverse once to
    derive an integer-mean threshold, then recursively fold (modularly) only the nodes
    at or below the threshold. A pointer-linked structure, a build helper, a
    recursive accumulator, and one arena free.

Every level is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes, own helpers), returns a scalar `long` from f_{idx}(int seed),
discriminates on seed (>=4 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C, floored modulo on both sides), is
F6-overflow-safe (every value bounded in [0, mod) with mod < 1000, small fixed
counts, bounded unsigned accumulation guarded by subtraction reductions, no
unbounded two-operand multiply, no unbounded accumulation), and frees every
malloc (no ASan leak). The entry fn takes one scalar `int` seed, so F6 forces
amplifying boundaries (46341, 13, 1291, ...) at it; the leading floored modular
map collapses ANY seed into [0, mod) before arithmetic, so no boundary input
can overflow.
"""

from functools import lru_cache


def family_topic_87(idx, complexity=0):
    """Return a verified strict-C quadruplet for the diagnostic-repair family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex, all on the overflow-repair topic.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _level_params(idx)
    seeds = _seeds_for_idx(idx)
    value = lambda seed, i: _value(seed, i, mul, add, mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, value)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, value)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, value)
    return _level3(idx, fn, n, mul, add, mod, seeds, value)


_OVERFLOW_PROSE = (
    "The original code accumulated these int-derived quantities directly in an "
    "`int`, and UBSan reported \"signed integer overflow ... cannot be "
    "represented in type 'int'\" (ISO C11 6.5 p5: an arithmetic result not "
    "representable in its type is undefined behavior). "
)


def _level_params(idx):
    return (5 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30)


def _value(seed, i, mul, add, mod):
    """Mirror the C normalized remainder for every signed-int seed."""
    return (((seed % mod) + mod) % mod + i * mul + add) % mod


def _oracle_topic_87(seed, idx, complexity):
    """Canonical long-result oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _level_params(idx)
    vals = [_value(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return sum(vals) % mod
    if complexity == 1:
        kept = [value for value in vals if value % 3 != 0]
        return (sum(kept) + len(kept)) % mod
    if complexity == 2:
        ordered = sorted(vals)
        return (sum(ordered) + sum(rank * value for rank, value in enumerate(ordered))) % mod
    threshold = sum(vals) // n
    return sum(value for value in vals if value <= threshold) % mod


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark only the protected INT_MAX witness as sanitizer-expected."""
    if seed == 2147483647:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_87(seed, idx, complexity)


def _inject_signed_overflow_probe(source, idx):
    """Insert one exact raw signed increment before the repaired algorithm."""
    marker = "long f_%d(int seed) {\n" % idx
    if source.count(marker) != 1:
        raise ValueError(
            "topic-87 signed-overflow hook requires exactly one entry marker")
    probe = (
        marker
        + "    volatile int overflow_probe = seed + 1;\n"
        + "    (void)overflow_probe;\n"
    )
    return source.replace(marker, probe, 1)


def _topic_87_branch_states(seed, idx):
    """Observable wrap, filter, insertion-sort, and threshold outcomes."""
    n, mul, add, mod = _level_params(idx)
    vals = [_value(seed, i, mul, add, mod) for i in range(n)]
    kept = [value for value in vals if value % 3 != 0]
    ordered = []
    sort_states = set()
    for value in vals:
        shifted = any(old > value for old in ordered)
        sort_states.add("sort_shift" if shifted else "sort_append")
        ordered.append(value)
        ordered.sort()
    threshold = sum(vals) // n
    return (
        {"value_wrap" if vals[i] < vals[i - 1] else "value_rise" for i in range(1, n)},
        {
            "filter_keep" if kept else "filter_empty",
            "filter_drop" if len(kept) < n else "filter_all",
        },
        sort_states,
        {"threshold_le" if value <= threshold else "threshold_gt" for value in vals},
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering the exact modulo-residue behavior."""
    mod = _level_params(idx)[3]
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, states in enumerate(_topic_87_branch_states(seed, idx)):
            reachable[level].update(states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    for seed in selected:
        for level, states in enumerate(_topic_87_branch_states(seed, idx)):
            covered[level].update(states)
    while covered != reachable and len(selected) < 8:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(states - covered[level])
                for level, states in enumerate(_topic_87_branch_states(seed, idx))
            ),
        )
        selected.append(best)
        for level, states in enumerate(_topic_87_branch_states(best, idx)):
            covered[level].update(states)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    return tuple(selected)


def _value_cursor_setup(mod, add):
    """Initialize one bounded value cursor without an index product."""
    return (
        "    int value_seed = ((seed %% %d) + %d) %% %d;\n" %
        (mod, mod, mod) +
        "    unsigned value_cursor = (unsigned)value_seed;\n"
        "    value_cursor += %dU;\n" % add +
        "    while (value_cursor >= %dU) value_cursor -= %dU;\n" %
        (mod, mod)
    )


def _value_cursor_advance(mod, mul):
    """Advance the bounded cursor by one exact generated-value step."""
    return (
        "        value_cursor += %dU;\n" % mul +
        "        while (value_cursor >= %dU) value_cursor -= %dU;\n" %
        (mod, mod)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact repair: bounded buffer + modular running accumulator.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, value):
    del value
    exps = [_oracle_topic_87(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _value_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (int)value_cursor;\n" +
        _value_cursor_advance(mod, mul) +
        "    }\n"
        "    /* Repair: a MODULAR running accumulator replaces the int sum that\n"
        "       UBSan flagged; bounded subtraction keeps acc in [0, %d). */\n" % mod +
        "    unsigned acc = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc += (unsigned)buf[i];\n"
        "        while (acc >= %dU) acc -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    return (long)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a buffer of %d seed-derived values and folds them. %s"
        "The repair, per SEI CERT INT30-C/INT32-C, bounds every value in [0, %d) "
        "with a floored modular map (ISO C11 6.5.5) and replaces the overflowing "
        "int sum with a bounded unsigned running accumulator: repeated subtraction "
        "reduces each partial result mod %d, so acc is always in [0, %d) and the "
        "addition has operands below %d -- no "
        "intermediate can overflow for any seed. Fixed storage is exact for the "
        "idx-derived count, and distinct seeds yield distinct accumulators, so the "
        "testbench discriminates against any constant-return stub." % (
            idx, n, _OVERFLOW_PROSE, mod, mod, mod, mod)
    )
    instruction = (
        "A reviewer's UBSan run flagged signed integer overflow in the int "
        "accumulation inside %s. Repair it: build %d values "
        "((seed%%%d)+i*%d+%d)%%%d and return their MODULAR sum (running "
        "accumulator reduced mod %d) as a `long`, with no overflow UB." % (
            fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + predicate pre-filter, then modular fold of kept values + count. #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, value):
    del value
    exps = [_oracle_topic_87(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Arena_%d {\n" % idx +
        "    int buf[%d];\n" % n +
        "    int keep[%d];\n" % n +
        "};\n\n"
        "/* Pre-filter predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int keep_val_%d(unsigned v) {\n" % idx +
        "    while (v >= 3U) v -= 3U;\n"
        "    return v != 0U;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Arena_%d *arena = malloc(sizeof *arena);\n" % idx +
        "    if (arena == NULL) return -1;\n"
        "    int *buf = arena->buf;\n"
        "    int *keep = arena->keep;\n" +
        _value_cursor_setup(mod, add) +
        "    /* Stage 1: generate values and mark which pass the predicate. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (int)value_cursor;\n"
        "        keep[i] = keep_val_%d(value_cursor);\n" % idx +
        _value_cursor_advance(mod, mul) +
        "    }\n"
        "    /* Stage 2: MODULAR fold of the kept values (repairs the int sum that\n"
        "       UBSan flagged) plus a kept-count, all kept in [0, %d). */\n" % mod +
        "    unsigned acc = 0U;\n"
        "    unsigned kept = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep[i]) {\n"
        "            acc += (unsigned)buf[i];\n"
        "            while (acc >= %dU) acc -= %dU;\n" % (mod, mod) +
        "            ++kept;\n"
        "        }\n"
        "    }\n"
        "    unsigned result = acc + kept;\n"
        "    while (result >= %dU) result -= %dU;\n" % (mod, mod) +
        "    free(arena);\n"
        "    return (long)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d adds a pre-filter stage ahead of the repaired fold. %s"
        "The repair (SEI CERT INT30-C/INT32-C) bounds every value in [0, %d) with a "
        "floored modular map (ISO C11 6.5.5); stage 1 uses unsigned subtraction to mark "
        "each value kept iff it is not a multiple of 3, and stage 2 folds ONLY the kept values with a bounded "
        "unsigned accumulator reduced by subtraction mod %d each step, so acc stays in "
        "[0, %d). The kept count is at most %d, so (acc + kept) remains bounded before its final "
        "subtraction reduction -- no addition can overflow for any seed. Both arrays share one exact "
        "typed arena that is freed before return per MEM31-C, and distinct seeds yield distinct results, so "
        "the testbench discriminates against any constant-return stub." % (
            idx, _OVERFLOW_PROSE, mod, mod, mod, n)
    )
    instruction = (
        "Repair the UBSan signed-overflow finding in %s: generate %d values "
        "((seed%%%d)+i*%d+%d)%%%d, keep those not divisible by 3, and return "
        "(modular sum of kept values + kept count) mod %d as a `long`, with no "
        "overflow UB." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct record + sort + a SECOND computed quantity folded in.      #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, value):
    del value
    exps = [_oracle_topic_87(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Cell_%d {\n" % idx +
        "    int val;\n"
        "    int rank;\n"
        "};\n\n"
        "struct CellArena_%d {\n" % idx +
        "    struct Cell_%d cells[%d];\n" % (idx, n) +
        "};\n\n"
        "/* Ascending insertion sort over n cells by value. */\n"
        "static void sort_cells_%d(struct Cell_%d *a, size_t n) {\n" % (idx, idx) +
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        struct Cell_%d key = a[i];\n" % idx +
        "        size_t j = i;\n"
        "        while (j > 0 && a[j - 1].val > key.val) {\n"
        "            a[j] = a[j - 1];\n"
        "            --j;\n"
        "        }\n"
        "        a[j] = key;\n"
        "    }\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct CellArena_%d *arena = malloc(sizeof *arena);\n" % idx +
        "    if (arena == NULL) return -1;\n"
        "    struct Cell_%d *cells = arena->cells;\n" % idx +
        _value_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        cells[i].val = (int)value_cursor;\n"
        "        cells[i].rank = 0;\n" +
        _value_cursor_advance(mod, mul) +
        "    }\n"
        "    sort_cells_%d(cells, n);\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        cells[i].rank = (int)i;\n"
        "    }\n"
        "    /* Quantity A: modular sum of sorted values (repairs the int sum). */\n"
        "    unsigned sum_mod = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        sum_mod += (unsigned)cells[i].val;\n"
        "        while (sum_mod >= %dU) sum_mod -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    /* Quantity B: modular weighted sum val*rank via repeated addition. */\n"
        "    unsigned wsum_mod = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        for (int rank = 0; rank < cells[i].rank; ++rank) {\n"
        "            wsum_mod += (unsigned)cells[i].val;\n"
        "            while (wsum_mod >= %dU) wsum_mod -= %dU;\n" % (mod, mod) +
        "        }\n"
        "    }\n"
        "    unsigned result = sum_mod + wsum_mod;\n"
        "    while (result >= %dU) result -= %dU;\n" % (mod, mod) +
        "    free(arena);\n"
        "    return (long)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d uses a `struct Cell` record array and folds a SECOND computed quantity "
        "into the result. %sThe repair (SEI CERT INT30-C/INT32-C) bounds every value "
        "in [0, %d) with a floored modular map (ISO C11 6.5.5), insertion-sorts the "
        "cells ascending by value (ISO C11 6.5.8 ordered comparisons), then computes "
        "two modular quantities: A, the modular sum of the sorted values, and B, the "
        "modular weighted sum val*rank. Each val is < %d and each rank is < %d; bounded "
        "repeated addition implements the weighting without a variable signed product, "
        "and both unsigned accumulators are reduced by subtraction mod %d each step so "
        "they remain in [0, %d) -- no add or multiply can overflow for any seed. The typed arena is freed before "
        "return per MEM31-C, and distinct seeds yield distinct combined results, so the "
        "testbench discriminates against any constant-return stub." % (
            idx, _OVERFLOW_PROSE, mod, mod, n, mod, mod)
    )
    instruction = (
        "Repair the UBSan signed-overflow finding in %s: generate %d values "
        "((seed%%%d)+i*%d+%d)%%%d into a struct array, sort ascending by value, then "
        "return (modular sum of values + modular sum of value*rank) mod %d as a `long`, "
        "with no overflow UB." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two traversals + recursive modular fold.       #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, value):
    del value
    exps = [_oracle_topic_87(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "struct NodeArena_%d {\n" % idx +
        "    struct Node_%d nodes[%d];\n" % (idx, n) +
        "};\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list).\n"
        "   Each value < %d and the list has at most %d nodes, so the running sum\n" % (mod, n) +
        "   is bounded unsigned arithmetic; subtraction computes the quotient. */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned sum = 0U;\n"
        "    unsigned count = 0U;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += (unsigned)cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0;\n"
        "    unsigned mean = 0U;\n"
        "    while (sum >= count) { sum -= count; ++mean; }\n"
        "    return (int)mean;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): MODULAR fold of nodes with value <= thresh. */\n"
        "static unsigned sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0U;\n"
        "    unsigned rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) {\n"
        "        rest += (unsigned)head->value;\n"
        "        while (rest >= %dU) rest -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct NodeArena_%d *arena = malloc(sizeof *arena);\n" % idx +
        "    if (arena == NULL) return -1;\n"
        "    struct Node_%d *nodes = arena->nodes;\n" % idx +
        "    struct Node_%d *head = NULL;\n" % idx +
        _value_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        nodes[i].value = (int)value_cursor;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n" +
        _value_cursor_advance(mod, mul) +
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    unsigned acc = sum_le_%d(head, thresh);\n" % idx +
        "    free(arena);\n"
        "    return (long)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a heap-allocated singly-linked list and makes two traversals with "
        "a recursive fold. %sThe repair (SEI CERT INT30-C/INT32-C) bounds every node "
        "value in [0, %d) with a floored modular map (ISO C11 6.5.5); the values are "
        "linked within one exact typed node arena. Traversal 1 totals at most %d values "
        "below %d in bounded unsigned arithmetic, then derives the exact integer mean by "
        "repeated subtraction rather than signed division. A recursive traversal 2 folds, "
        "MODULO %d by bounded subtraction, only nodes whose value is at most that threshold, "
        "so its accumulator stays in [0, %d) and never overflows. "
        "The arena is freed before return per MEM31-C, while allocation failure returns immediately, and "
        "distinct seeds yield distinct folds, so the testbench discriminates against any "
        "constant-return stub." % (idx, _OVERFLOW_PROSE, mod, n, mod, mod, mod)
    )
    instruction = (
        "Repair the UBSan signed-overflow finding in %s: generate %d values "
        "((seed%%%d)+i*%d+%d)%%%d, push them onto a linked list, compute the integer "
        "mean of the values (in bounded unsigned arithmetic), then return the modular sum "
        "(mod %d) of all node values at most that mean, as a `long`, with no overflow "
        "UB." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join("    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    topic = (
        "Diagnostic-Driven Repair: Correcting a UBSan signed-integer-overflow "
        "finding"
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_87_tests(idx, complexity=0):
    """Signed witnesses spanning exact residue behavior and repair branches."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_87(seed, idx, complexity),
            discriminates_because="ubsan-overflow-repair-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_87.gen_tests = gen_topic_87_tests


def gen_topic_87_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and sanitizer-bound signed-overflow negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_87(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_87(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": (
                    lambda code: _inject_signed_overflow_probe(code, idx))},
            oracle_mutation_hooks={
                "signed_overflow": (
                    lambda seed: _signed_overflow_witness_oracle(
                        seed, idx, complexity))},
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_87.gen_negatives = gen_topic_87_negatives
