"""Topic family: "Output Prediction & Execution Tracing: Computing the return
value of a recursive function".

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped). Every tier is centred on a RECURSIVE function whose
return value the testbench predicts by hand-tracing the recursion -- that is the
topic. The tiers escalate the structure around (and inside) the recursion:

  tier 0 -- compact recursive routine: build a small modularly-bounded array from
            the seed, then RECURSIVELY fold it (index-weighted, mod m) into a
            scalar with a bounded endpoint-product anchor. One helper + entry.
  tier 1 -- + a pre-processing FILTER stage: a first recursive pass marks which
            slots survive a predicate, then a second recursive pass folds only the
            survivors. A second helper and a two-phase recursive shape.
  tier 2 -- richer structure + a second computed quantity: DOUBLE recursion
            (divide-and-conquer over the array) returns BOTH a modular sum and a
            running max via an out-parameter struct, and the result folds the two
            quantities together. A different control-flow shape entirely.
  tier 3 -- heap / linked-list variant: link values within one exact malloc'd
            `struct Node` arena, then a RECURSIVE traversal computes the return value (an
            alternating-sign modular fold). An explicit free walk; OOM-safe.

Every tier is self-complete warning-clean ISO C11 (only bare <angle-bracket>
system includes in code.c), the entry fn is exactly f_{idx}(int seed) returning a
scalar int, and discriminates (>=4 asserts, >=2 distinct expected from a Python
oracle that exactly mirrors the C). The generated C normalizes the complete
signed-int domain without negating INT_MIN, then computes mathematical residues
with bounded unsigned addition, subtraction, and repeated addition. No positive
path contains a division, remainder, signed product, or signed accumulation;
tier 3 frees its one exact arena.
"""

from functools import lru_cache


def family_topic_88(idx, complexity=0):
    """Return a verified strict-C quadruplet for the recursive-trace family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        recursive skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _level_params(idx)
    seeds = _seeds_for_idx(idx)
    elem = lambda seed, i: _elem(seed, i, mul, add, mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, elem)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, elem)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, elem)
    return _level3(idx, fn, n, mul, add, mod, seeds, elem)


def _level_params(idx):
    return (6 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30)


def _elem(seed, i, mul, add, mod):
    """Mirror the C normalized remainder for every signed-int seed."""
    return (((seed % mod) + mod) % mod + i * mul + add) % mod


def _weighted_fold(vals, mod, keep=None):
    total = 0
    for i in range(len(vals) - 1, -1, -1):
        if keep is None or keep[i]:
            total = (vals[i] * (i + 1) + total) % mod
    return total


def _oracle_topic_88(seed, idx, complexity):
    """Canonical recursive-result oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _level_params(idx)
    vals = [_elem(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return (_weighted_fold(vals, mod) + vals[0] * vals[-1]) % mod
    if complexity == 1:
        keep = [value % 3 != 0 for value in vals]
        return (_weighted_fold(vals, mod, keep) + sum(keep)) % mod
    if complexity == 2:
        return (sum(vals) % mod + max(vals)) % mod
    reversed_vals = list(reversed(vals))
    total = 0
    for depth in range(len(reversed_vals) - 1, -1, -1):
        weighted = ((depth + 1) * reversed_vals[depth]) % mod
        term = weighted if depth % 2 == 0 else -weighted
        total = (term + total) % mod
    return total


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark only INT_MAX, which overflows after seed normalization is omitted."""
    if seed == 2147483647:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_88(seed, idx, complexity)


def _inject_topic_88_signed_overflow(source, idx):
    """Inject one guarded INT32_MAX overflow before safe normalization."""
    needle = "    unsigned value_cursor = trace_norm_%d(seed);\n" % idx
    replacement = (
        "    int32_t unsafe_seed = (int32_t)seed;\n"
        "    if (unsafe_seed == INT32_MAX) unsafe_seed += 1;\n"
        "    unsigned value_cursor = trace_norm_%d(unsafe_seed);\n" % idx
    )
    if source.count(needle) != 1:
        raise ValueError(
            "topic-88 signed-overflow hook requires one safe normalization")
    return source.replace(needle, replacement, 1)


def _topic_88_branch_states(seed, idx):
    """Observable recursive wrap, filter, combine, and sign outcomes."""
    n, mul, add, mod = _level_params(idx)
    vals = [_elem(seed, i, mul, add, mod) for i in range(n)]
    kept = [value for value in vals if value % 3 != 0]
    combine_states = set()

    def combine(lo, hi):
        if hi - lo == 1:
            return vals[lo]
        mid = lo + (hi - lo) // 2
        left = combine(lo, mid)
        right = combine(mid, hi)
        combine_states.add("max_left" if left > right else "max_right" if right > left else "max_tie")
        return max(left, right)

    combine(0, n)
    reversed_vals = list(reversed(vals))
    total = 0
    sign_states = set()
    for depth in range(len(reversed_vals) - 1, -1, -1):
        weighted = ((depth + 1) * reversed_vals[depth]) % mod
        term = weighted if depth % 2 == 0 else -weighted
        sign_states.add("negative_partial" if term + total < 0 else "nonnegative_partial")
        total = (term + total) % mod
    return (
        {"value_wrap" if vals[i] < vals[i - 1] else "value_rise" for i in range(1, n)},
        {
            "filter_keep" if kept else "filter_empty",
            "filter_drop" if len(kept) < n else "filter_all",
        },
        combine_states,
        sign_states,
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering the exact modulo-residue behavior."""
    mod = _level_params(idx)[3]
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, states in enumerate(_topic_88_branch_states(seed, idx)):
            reachable[level].update(states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    for seed in selected:
        for level, states in enumerate(_topic_88_branch_states(seed, idx)):
            covered[level].update(states)
    while covered != reachable and len(selected) < 8:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(states - covered[level])
                for level, states in enumerate(_topic_88_branch_states(seed, idx))
            ),
        )
        selected.append(best)
        for level, states in enumerate(_topic_88_branch_states(best, idx)):
            covered[level].update(states)
    for level in range(4):
        outputs = {_oracle_topic_88(seed, idx, level) for seed in selected}
        if len(outputs) >= 2:
            continue
        witness = next(
            seed for seed in candidates
            if seed not in selected and _oracle_topic_88(seed, idx, level) not in outputs
        )
        selected.append(witness)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    return tuple(selected)


def _emit_math_helpers(idx, mod, *, include_reduce_by=False):
    """Emit MIN-safe normalization and exact bounded unsigned arithmetic."""
    reduce_by = (
        "static unsigned trace_reduce_by_%d(unsigned value, unsigned modulus) {\n" % idx +
        "    while (value >= modulus) {\n"
        "        value -= modulus;\n"
        "    }\n"
        "    return value;\n"
        "}\n\n"
        if include_reduce_by else ""
    )
    return (
        "#define TRACE_MOD_%d %dU\n\n" % (idx, mod) +
        "static unsigned trace_add_%d(unsigned left, unsigned right) {\n" % idx +
        "    unsigned sum = left + right;\n"
        "    if (sum >= TRACE_MOD_%d) {\n" % idx +
        "        sum -= TRACE_MOD_%d;\n" % idx +
        "    }\n"
        "    return sum;\n"
        "}\n\n"
        "static unsigned trace_scale_%d(unsigned value, unsigned count) {\n" % idx +
        "    unsigned result = 0U;\n"
        "    for (unsigned step = 0U; step < count; ++step) {\n"
        "        result = trace_add_%d(result, value);\n" % idx +
        "    }\n"
        "    return result;\n"
        "}\n\n"
        "static unsigned trace_reduce_full_%d(unsigned value) {\n" % idx +
        "    unsigned rem = 0U;\n"
        "    unsigned mask = ~0U;\n"
        "    mask -= mask >> 1U;\n"
        "    while (mask != 0U) {\n"
        "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        "        rem = (rem << 1U) | top;\n"
        "        if (rem >= TRACE_MOD_%d) {\n" % idx +
        "            rem -= TRACE_MOD_%d;\n" % idx +
        "        }\n"
        "        mask >>= 1U;\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        "static unsigned trace_norm_%d(int value) {\n" % idx +
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) {\n"
        "        magnitude = 0U - magnitude;\n"
        "    }\n"
        "    unsigned rem = trace_reduce_full_%d(magnitude);\n" % idx +
        "    if (value < 0 && rem != 0U) {\n"
        "        rem = TRACE_MOD_%d - rem;\n" % idx +
        "    }\n"
        "    return rem;\n"
        "}\n\n" +
        reduce_by
    )


def _emit_fill_array(idx, mul, add):
    """Fill one unsigned array with an exact bounded residue cursor."""
    return (
        "    unsigned value_cursor = trace_norm_%d(seed);\n" % idx +
        "    value_cursor = trace_add_%d(value_cursor, %dU);\n" % (idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        a[i] = value_cursor;\n"
        "        value_cursor = trace_add_%d(value_cursor, %dU);\n" %
        (idx, mul) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Tier 0 -- compact recursive index-weighted modular fold over an array.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, elem):
    del elem
    exps = [_oracle_topic_88(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Recursively fold a[i..n) into an index-weighted residue. */\n"
        "static unsigned fold_%d(const unsigned *a, size_t i, size_t n) {\n" % idx +
        "    if (i == n) {\n"
        "        return 0U;\n"
        "    }\n"
        "    unsigned rest = fold_%d(a, i + 1U, n);\n" % idx +
        "    unsigned weighted = trace_scale_%d(a[i], (unsigned)i + 1U);\n" % idx +
        "    return trace_add_%d(weighted, rest);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned a[%d];\n" % n +
        _emit_fill_array(idx, mul, add) +
        "    unsigned recursive = fold_%d(a, 0U, n);\n" % idx +
        "    unsigned anchor = trace_scale_%d(a[0], a[n - 1U]);\n" % idx +
        "    return (int)trace_add_%d(recursive, anchor);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed array of %d elements, each bounded in [0, %d), then "
        "RECURSIVELY folds it: fold(i) returns zero at i==n and otherwise combines "
        "the residue of a[i]*(i+1) with fold(i+1). To PREDICT the return value, "
        "unfold the recursion from its base case. The C computes each mathematical "
        "product by bounded repeated addition and reduces each sum with at most one "
        "subtraction; the MIN-safe bit reducer normalizes every signed seed without "
        "division, remainder, or signed negation. Per ISO C11 6.2.5p9 and SEI CERT "
        "INT30-C/INT32-C, all arithmetic is defined unsigned arithmetic and every "
        "stored residue remains below %d. The similarly scaled endpoint anchor "
        "prevents coefficient cancellation, and distinct seeds yield distinct folds." %
        (idx, n, mod, mod)
    )
    instruction = (
        "Trace the recursion: implement int %s(int seed) that fills a[i] = ((seed%%%d)+i*%d+%d)%%%d "
        "for i in [0,%d), then returns fold(0) where fold(n)=0 and fold(i)=(a[i]*(i+1)%%%d + "
        "fold(i+1))%%%d; combine fold(0) with the bounded endpoint product a[0]*a[n-1], modulo %d. "
        "Predict its return value for several seeds by hand-tracing the recursion." %
        (fn, mod, mul, add, mod, n, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 1 -- + a recursive FILTER pre-pass: keep, then recursively fold kept.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, elem):
    del elem
    exps = [_oracle_topic_88(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n" +
        _emit_math_helpers(idx, mod, include_reduce_by=True) +
        "/* Pass 1 (recursive): mark keep[i] = 1 iff a[i] is not a multiple of 3. */\n"
        "static unsigned mark_%d(const unsigned *a, unsigned *keep, size_t i, size_t n) {\n" % idx +
        "    if (i == n) {\n"
        "        return 0U;\n"
        "    }\n"
        "    keep[i] = trace_reduce_by_%d(a[i], 3U) != 0U ? 1U : 0U;\n" % idx +
        "    return keep[i] + mark_%d(a, keep, i + 1U, n);\n" % idx +
        "}\n\n"
        "/* Pass 2 (recursive): fold only kept elements into a bounded residue. */\n"
        "static unsigned fold_%d(const unsigned *a, const unsigned *keep, size_t i, size_t n) {\n" % idx +
        "    if (i == n) {\n"
        "        return 0U;\n"
        "    }\n"
        "    unsigned rest = fold_%d(a, keep, i + 1U, n);\n" % idx +
        "    if (keep[i] != 0U) {\n"
        "        unsigned weighted = trace_scale_%d(a[i], (unsigned)i + 1U);\n" % idx +
        "        return trace_add_%d(weighted, rest);\n" % idx +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned a[%d];\n" % n +
        "    unsigned keep[%d];\n" % n +
        _emit_fill_array(idx, mul, add) +
        "    unsigned kept = mark_%d(a, keep, 0U, n);\n" % idx +
        "    unsigned folded = fold_%d(a, keep, 0U, n);\n" % idx +
        "    return (int)trace_add_%d(folded, kept);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d runs a TWO-PHASE recursive computation over %d values in [0, %d). "
        "The first recursion marks values whose bounded subtraction residue by "
        "three is nonzero and returns the kept count. The second recursively "
        "combines only kept index-weighted values. To PREDICT the result, unfold "
        "both recursions from their base cases. MIN-safe normalization, bounded "
        "repeated addition, and subtraction implement the mathematical residues "
        "without division, remainder, or signed products. Per ISO C11 6.2.5p9 "
        "and SEI CERT INT30-C/INT32-C, each value and fold stays below %d; the "
        "kept count is below the modulus. Distinct seeds yield distinct folds." %
        (idx, n, mod, mod)
    )
    instruction = (
        "Trace the recursion: implement int %s(int seed) that fills a[i] = ((seed%%%d)+i*%d+%d)%%%d "
        "for i in [0,%d), recursively marks keep[i]=1 iff a[i] is not a multiple of 3, then "
        "recursively folds the kept elements: fold(n)=0, fold(i)=(a[i]*(i+1)%%%d + fold(i+1))%%%d "
        "for kept i, then adds the recursively returned kept count modulo %d. Predict its return value "
        "for several seeds by hand-tracing." %
        (fn, mod, mul, add, mod, n, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 2 -- DOUBLE (divide-and-conquer) recursion returning sum AND max.        #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, elem):
    del elem
    exps = [_oracle_topic_88(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "struct Agg_%d {\n" % idx +
        "    unsigned sum;\n"
        "    unsigned max;\n"
        "};\n\n"
        "/* Divide-and-conquer DOUBLE recursion over the half-open range [lo, hi):\n"
        "   returns BOTH a bounded sum residue and the maximum of the slice. */\n"
        "static struct Agg_%d dc_%d(const unsigned *a, size_t lo, size_t hi) {\n" % (idx, idx) +
        "    struct Agg_%d r;\n" % idx +
        "    if (hi - lo == 1U) {\n"
        "        r.sum = trace_scale_%d(a[lo], 1U);\n" % idx +
        "        r.max = a[lo];\n"
        "        return r;\n"
        "    }\n"
        "    size_t mid = lo + ((hi - lo) >> 1U);\n"
        "    struct Agg_%d l = dc_%d(a, lo, mid);\n" % (idx, idx) +
        "    struct Agg_%d rr = dc_%d(a, mid, hi);\n" % (idx, idx) +
        "    r.sum = trace_add_%d(l.sum, rr.sum);\n" % idx +
        "    r.max = (l.max >= rr.max) ? l.max : rr.max;\n"
        "    return r;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned a[%d];\n" % n +
        _emit_fill_array(idx, mul, add) +
        "    struct Agg_%d agg = dc_%d(a, 0U, n);\n" % (idx, idx) +
        "    return (int)trace_add_%d(agg.sum, agg.max);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d computes its result with DOUBLE divide-and-conquer recursion over "
        "%d values in [0, %d). dc(lo,hi) returns both a sum residue and the "
        "maximum: a singleton returns (a[lo], a[lo]); an internal node splits, "
        "recurses on both halves, combines the sums with bounded addition, and "
        "selects the greater maximum. The entry combines those two quantities. "
        "To PREDICT the return value, unfold the binary recursion tree from its "
        "leaves. MIN-safe normalization and subtraction-based reductions avoid "
        "division, remainder, signed products, and signed accumulation. Per ISO "
        "C11 6.2.5p9 / 6.5.8 and SEI CERT INT30-C/INT32-C, every arithmetic "
        "intermediate is defined and each stored result remains below %d." %
        (idx, n, mod, mod)
    )
    instruction = (
        "Trace the recursion: implement int %s(int seed) that fills a[i] = ((seed%%%d)+i*%d+%d)%%%d "
        "for i in [0,%d), then uses divide-and-conquer recursion dc(lo,hi) returning the modular sum "
        "and the max of a[lo..hi); for a singleton return (a[lo]%%%d, a[lo]), otherwise split at the "
        "midpoint and combine. Return (sum + max%%%d)%%%d. Predict its value for several seeds." %
        (fn, mod, mul, add, mod, n, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 3 -- linked-list build + RECURSIVE alternating-sign modular fold.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, elem):
    del elem
    exps = [_oracle_topic_88(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "struct Node_%d {\n" % idx +
        "    unsigned value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* RECURSIVE depth-weighted alternating-sign residue fold. */\n"
        "static unsigned fold_%d(const struct Node_%d *node, unsigned depth) {\n" % (idx, idx) +
        "    if (node == NULL) {\n"
        "        return 0U;\n"
        "    }\n"
        "    unsigned rest = fold_%d(node->next, depth + 1U);\n" % idx +
        "    unsigned term = trace_scale_%d(node->value, depth + 1U);\n" % idx +
        "    if ((depth & 1U) != 0U && term != 0U) {\n"
        "        term = TRACE_MOD_%d - term;\n" % idx +
        "    }\n"
        "    return trace_add_%d(term, rest);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" %
        (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    unsigned value_cursor = trace_norm_%d(seed);\n" % idx +
        "    value_cursor = trace_add_%d(value_cursor, %dU);\n" % (idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        nodes[i].value = value_cursor;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "        value_cursor = trace_add_%d(value_cursor, %dU);\n" %
        (idx, mul) +
        "    }\n"
        "    unsigned result = fold_%d(head, 0U);\n" % idx +
        "    free(nodes);\n"
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d links %d values in [0, %d) within one exact arena, pushing each "
        "node onto the head so traversal order is reversed. A RECURSIVE traversal "
        "computes the depth-weighted alternating-sign residue: even depths add the "
        "scaled value, while odd depths add its bounded modular complement. To "
        "PREDICT the result, unfold recursion from the list tail. Scaling uses "
        "bounded repeated addition, and both sign conversion and combination use "
        "subtraction-based unsigned reductions; no division, remainder, signed "
        "product, or signed negation is present. ISO C11 6.2.5p9 and SEI CERT "
        "INT30-C/INT32-C keep every residue below %d. The exact arena is freed on "
        "the success path, and allocation failure returns immediately per SEI "
        "CERT MEM31-C. Distinct seeds yield distinct recursive folds." %
        (idx, n, mod, mod)
    )
    instruction = (
        "Trace the recursion: implement int %s(int seed) that pushes n=%d values "
        "((seed%%%d)+i*%d+%d)%%%d (i in [0,n)) onto the front of a singly-linked list, then returns "
        "fold(head,0) where fold(NULL,d)=0 and fold(node,d)=(sign*((d+1)*v%%%d) + fold(next,d+1)) "
        "with sign + at even depth and - at odd, reduced into [0,%d) with floored modulo. Predict "
        "its return value for several seeds." %
        (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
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
        "topic": "Output Prediction & Execution Tracing: Computing the return value of a recursive function",
    }


def gen_topic_88_tests(idx, complexity=0):
    """Signed witnesses spanning exact residue and recursive branch states."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_88(seed, idx, complexity),
            discriminates_because="recursive-trace-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_88.gen_tests = gen_topic_88_tests


def gen_topic_88_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for recursive return tracing."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_88(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_88(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": lambda code: (
                    _inject_topic_88_signed_overflow(code, idx)),
            },
            oracle_mutation_hooks={
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_88.gen_negatives = gen_topic_88_negatives
