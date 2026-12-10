"""Topic family: SIMD & Vectorization -- manual loop vectorization, COMPLEXITY-TIERED.

Real SSE/AVX intrinsics need non-ISO headers (<immintrin.h>) + -march, which fail
`-std=c11 -pedantic`. So this family expresses the *concept* of manual loop
vectorization in pure ISO C11: arrays processed with explicit multi-lane
accumulators advanced in lockstep (the unrolled SIMD body) and then horizontally
reduced -- exactly the hand-vectorization shape, but deterministic scalar C11.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped to 0..3):

  tier 0 -- baseline: build a bounded input lane buffer from the seed, run a
            4-lane strided sum-of-squares accumulator (the unrolled SIMD body)
            plus a scalar tail, then horizontally reduce the four lanes.
  tier 1 -- tier 0 + a PRE-PROCESSING masked-blend pass: a second helper first
            saturates/clamps each lane element through a vector-style select
            (a >= thr ? a : 0), THEN the 4-lane reduction runs over the masked
            buffer. Adds a distinct pre-pass stage and helper.
  tier 2 -- a richer struct-of-lanes accumulator: keep a `struct Lanes` of four
            independent partial sums AND a second computed quantity (a 4-lane
            running max), fold both, and combine sum-of-squares with the
            horizontal max into the scalar result. Two folded quantities.
  tier 3 -- heap-backed two-pass variant: malloc a lane buffer, gather strided
            lanes into it (pass 1), derive their mean, then a recursive horizontal
            tree-reduction (pass 2) sums only lanes at or below that mean like a
            masked SIMD shuffle-add reduction; the buffer is freed on every path.

Every tier: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes in code.c), entry fn f_{idx}(int seed) returning a scalar int,
discriminating (>=4 asserts, >=2 distinct expected from a Python oracle that
EXACTLY mirrors the C), F6-overflow-safe (every lane element bounded in [0, mod)
with mod < ~50, fixed tiny lengths, products only of bounded values, no unbounded
accumulation), and frees every malloc.
"""

from functools import lru_cache

_TOPIC = "SIMD & Vectorization: Manual loop vectorization with SSE/AVX intrinsics"

def family_topic_75(idx, complexity=0):
    """Return a verified strict-C quadruplet for the manual-vectorization family.

    Args:
      idx: sample index; parameterizes the entry-fn name and per-tier constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.

    Returns:
      A 5-key dict {instruction, reasoning, code, testbench, topic}.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx, bounded constants. mod < ~50 keeps every element small so that
    # element*element <= (mod-1)^2 < 2500 and no bounded accumulation overflows.
    n = 12 + (idx % 5)          # 12..16 lane elements
    mul = 1 + (idx % 6)         # 1..6
    add = idx % 9               # 0..8
    mod = 23 + (idx % 17)       # 23..39

    if complexity == 0:
        return _tier0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _tier1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _tier2(idx, fn, n, mul, add, mod)
    return _tier3(idx, fn, n, mul, add, mod)


def _elem(seed, i, mul, add, mod):
    """Lane element i for the given seed -- floored modulo so the Python oracle
    matches C's truncated `%` for ANY seed sign (identical to `seed % mod` for the
    family's positive seeds; future-proofs C/Python parity against a negative seed).
    Result is in [0, mod)."""
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _topic_75_params(idx):
    """Return the bounded lane geometry shared by every tier."""
    return 12 + idx % 5, 1 + idx % 6, idx % 9, 23 + idx % 17


def _topic_75_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n, mul, add, mod = _topic_75_params(idx)
    s = ((seed % mod) + mod) % mod
    raw = [s + i * mul + add for i in range(n)]
    buf = [value % mod for value in raw]

    wrap_states = {value >= mod for value in raw}
    out0 = sum(value * value for value in buf)

    threshold = mod // 2
    blend_states = {value >= threshold for value in buf}
    out1 = sum(value * value for value in buf if value >= threshold)

    squares = [0, 0, 0, 0]
    maxima = [0, 0, 0, 0]
    max_update_states = set()
    for i, value in enumerate(buf):
        lane = i % 4
        squares[lane] += value * value
        update = value > maxima[lane]
        max_update_states.add(update)
        if update:
            maxima[lane] = value
    out2 = sum(squares) - max(maxima)

    lane_mean = sum(squares) // 4
    lane_filter_states = {partial <= lane_mean for partial in squares}
    out3 = sum(partial for partial in squares if partial <= lane_mean)
    return (
        (out0, out1, out2, out3),
        (wrap_states, blend_states, max_update_states, lane_filter_states),
    )


def _oracle_topic_75(seed, idx, complexity=0):
    """Mirror the selected manual-vectorization tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_75_observation(seed, idx)[0][tier]


def _topic_75_branch_states(seed, idx):
    """Return wrap, blend, max-update, and lane-filter states."""
    return _topic_75_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every lane branch."""
    candidates = (-2147483648, 2147483647, *range(100))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_75_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2
                   and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
        if (
            len(chosen) >= 2
            and all(states == {False, True} for states in branch_sets)
            and all(len(outputs) >= 2 for outputs in output_sets)
        ):
            break
    assert all(states == {False, True} for states in branch_sets)
    assert all(len(outputs) >= 2 for outputs in output_sets)
    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    assert len(chosen) == 8
    return tuple(chosen)


def _narrow_topic_75_public_result(source, complexity):
    """Narrow only the tier's successful SIMD reduction through one byte."""
    tier = max(0, min(int(complexity), 3))
    needle = (
        "    return (int)(acc0 + acc1 + acc2 + acc3);\n",
        "    return (int)(acc0 + acc1 + acc2 + acc3);\n",
        "    return (int)(sum_sq - hmax);\n",
        "    return (int)result;\n",
    )[tier]
    if source.count(needle) != 1:
        raise ValueError("topic 75 successful return is not unique")
    replacement = needle.replace(
        "(int)", "(int)(unsigned char)", 1)
    return source.replace(needle, replacement, 1)


# C helpers shared by every tier: normalize the signed seed without division or
# remainder, then fill the lane buffer by advancing one bounded cursor.
def _emit_math_helpers(idx, mod):
    return (
        "#define VEC_MOD_%d %du\n\n" % (idx, mod)
        + "static unsigned vec_reduce_full_%d(unsigned value) {\n" % idx
        + "    unsigned rem = 0u;\n"
        + "    unsigned mask = ~0u;\n"
        + "    mask -= mask >> 1u;\n"
        + "    while (mask != 0u) {\n"
        + "        unsigned top = (value & mask) != 0u ? 1u : 0u;\n"
        + "        rem = (rem << 1u) | top;\n"
        + "        if (rem >= VEC_MOD_%d) rem -= VEC_MOD_%d;\n" % (idx, idx)
        + "        mask >>= 1u;\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + "static unsigned vec_norm_%d(int value) {\n" % idx
        + "    unsigned magnitude = (unsigned)value;\n"
        + "    if (value < 0) magnitude = 0u - magnitude;\n"
        + "    unsigned rem = vec_reduce_full_%d(magnitude);\n" % idx
        + "    if (value < 0 && rem != 0u) rem = VEC_MOD_%d - rem;\n" % idx
        + "    return rem;\n"
        + "}\n\n"
    )


def _emit_fill_buf(idx, n, mul, add):
    return (
        "    unsigned cursor = vec_norm_%d(seed);\n" % idx
        + "    cursor += %du;\n" % add
        + "    if (cursor >= VEC_MOD_%d) cursor -= VEC_MOD_%d;\n" % (idx, idx)
        +
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        buf[i] = cursor;\n"
        "        cursor += %du;\n" % mul +
        "        if (cursor >= VEC_MOD_%d) cursor -= VEC_MOD_%d;\n" % (idx, idx) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: 4-lane strided sum-of-squares + scalar tail + reduce.   #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_75(seed, idx, 0) for seed in seeds]
    code = (
        _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned buf[%d];\n" % n +
        _emit_fill_buf(idx, n, mul, add) +
        "    /* Emulate a 4-lane SIMD register: four independent partial sums. */\n"
        "    unsigned acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;\n"
        "    int i = 0;\n"
        "    /* Unrolled vector body: step by the 4-lane width. */\n"
        "    for (; i + 3 < %d; i += 4) {\n" % n +
        "        acc0 += buf[i + 0] * buf[i + 0];\n"
        "        acc1 += buf[i + 1] * buf[i + 1];\n"
        "        acc2 += buf[i + 2] * buf[i + 2];\n"
        "        acc3 += buf[i + 3] * buf[i + 3];\n"
        "    }\n"
        "    /* Scalar tail for lanes outside the last complete group. */\n"
        "    for (; i < %d; ++i) {\n" % n +
        "        acc0 += buf[i] * buf[i];\n"
        "    }\n"
        "    /* Horizontal reduction of the four lane accumulators. */\n"
        "    return (int)(acc0 + acc1 + acc2 + acc3);\n"
        "}\n"
    )
    reasoning = (
        "f_%d manually loop-vectorizes a sum-of-squares. It fills a fixed buffer of %d lane "
        "elements, each mapped into [0, %d) by a floored modular map, so per SEI CERT INT30-C/"
        "INT32-C each square is evaluated in unsigned arithmetic, is <= (%d-1)^2 < 2500, and the "
        "bounded total over <= %d terms stays below INT_MAX before its in-range int conversion "
        "(ISO C11 6.3.1.3, 6.5.5, 6.5.6). DOMAIN NARROWING restricts inputs to [0, %d), which is "
        "what keeps every product and accumulation in range. Four independent lane accumulators "
        "(the analogue of a __m128i holding 4 int32 lanes) advance in lockstep stepping the index "
        "by 4 (the unrolled SIMD body), a scalar tail handles the remainder lanes, and a final "
        "horizontal add reduces the lanes -- mirroring _mm_add_epi32 across lanes then a horizontal "
        "reduction. Distinct seeds yield distinct sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d elements ((seed%%%d)+i*%d+%d)%%%d, then "
        "compute the sum of a[i]*a[i] using a 4-lane manually-vectorized accumulator (four partial "
        "sums advanced in lockstep, a scalar tail, then a horizontal add)." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a PRE-PROCESSING masked-blend (clamp) pass.              #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, n, mul, add, mod):
    thr = mod // 2  # vector-style select threshold

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_75(seed, idx, 1) for seed in seeds]
    code = (
        "/* Vector-style masked blend: keep a lane iff it passes the predicate, else 0. */\n"
        "static void blend_%d(unsigned *dst, const unsigned *src, int n, unsigned thr) {\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        dst[i] = (src[i] >= thr) ? src[i] : 0;\n"
        "    }\n"
        "}\n\n"
        + _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned buf[%d];\n" % n +
        "    unsigned masked[%d];\n" % n +
        _emit_fill_buf(idx, n, mul, add) +
        "    /* Pre-processing pass: SIMD-style masked blend through a threshold. */\n"
        "    blend_%d(masked, buf, %d, %d);\n" % (idx, n, thr) +
        "    /* Emulate a 4-lane SIMD register over the masked buffer. */\n"
        "    unsigned acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;\n"
        "    int i = 0;\n"
        "    for (; i + 3 < %d; i += 4) {\n" % n +
        "        acc0 += masked[i + 0] * masked[i + 0];\n"
        "        acc1 += masked[i + 1] * masked[i + 1];\n"
        "        acc2 += masked[i + 2] * masked[i + 2];\n"
        "        acc3 += masked[i + 3] * masked[i + 3];\n"
        "    }\n"
        "    for (; i < %d; ++i) {\n" % n +
        "        acc0 += masked[i] * masked[i];\n"
        "    }\n"
        "    return (int)(acc0 + acc1 + acc2 + acc3);\n"
        "}\n"
    )
    reasoning = (
        "f_%d adds a pre-processing stage to the manual 4-lane sum-of-squares. It fills a buffer of "
        "%d elements bounded in [0, %d) by a floored modular map (DOMAIN NARROWING that guarantees, "
        "per SEI CERT INT30-C/INT32-C, each unsigned square is <= (%d-1)^2 < 2500 and the capped "
        "total remains below INT_MAX before conversion -- ISO C11 6.3.1.3/6.5.5/6.5.6). Stage 1 -- blend -- is a SIMD-style masked "
        "select: each lane is kept iff it is >= the threshold %d, otherwise zeroed (the analogue of "
        "_mm_blendv on a comparison mask). Stage 2 runs the four-lane lockstep accumulator (plus a "
        "scalar tail) over the masked buffer and horizontally reduces. The masking only ever shrinks "
        "magnitudes, so the in-range bound is preserved. Distinct seeds yield distinct masked sums, "
        "so the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, thr)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d elements ((seed%%%d)+i*%d+%d)%%%d, first "
        "apply a masked blend keeping only elements >= %d (others become 0), then compute the sum of "
        "squares of the masked buffer with a 4-lane manually-vectorized accumulator." %
        (fn, n, mod, mul, add, mod, thr)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-of-lanes accumulator: sum-of-squares AND a 4-lane max.     #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_75(seed, idx, 2) for seed in seeds]
    code = (
        "struct Lanes_%d {\n" % idx +
        "    unsigned sq[4];   /* per-lane sum of squares */\n"
        "    unsigned mx[4];   /* per-lane running maximum  */\n"
        "};\n\n"
        "/* Fold one 4-wide vector step into the lane accumulators. */\n"
        "static void fold_%d(struct Lanes_%d *L, const unsigned *v) {\n" % (idx, idx) +
        "    for (int lane = 0; lane < 4; ++lane) {\n"
        "        L->sq[lane] += v[lane] * v[lane];\n"
        "        if (v[lane] > L->mx[lane]) L->mx[lane] = v[lane];\n"
        "    }\n"
        "}\n\n"
        + _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned buf[%d];\n" % n +
        _emit_fill_buf(idx, n, mul, add) +
        "    struct Lanes_%d L;\n" % idx +
        "    for (int lane = 0; lane < 4; ++lane) { L.sq[lane] = 0; L.mx[lane] = 0; }\n"
        "    int i = 0;\n"
        "    /* Vectorized body: fold each aligned 4-wide step. */\n"
        "    for (; i + 3 < %d; i += 4) {\n" % n +
        "        fold_%d(&L, &buf[i]);\n" % idx +
        "    }\n"
        "    /* Scalar tail folds remaining lanes into lane 0. */\n"
        "    for (; i < %d; ++i) {\n" % n +
        "        L.sq[0] += buf[i] * buf[i];\n"
        "        if (buf[i] > L.mx[0]) L.mx[0] = buf[i];\n"
        "    }\n"
        "    /* Horizontal reductions of both folded quantities. */\n"
        "    unsigned sum_sq = L.sq[0] + L.sq[1] + L.sq[2] + L.sq[3];\n"
        "    unsigned hmax = L.mx[0];\n"
        "    for (int lane = 1; lane < 4; ++lane) {\n"
        "        if (L.mx[lane] > hmax) hmax = L.mx[lane];\n"
        "    }\n"
        "    return (int)(sum_sq - hmax);\n"
        "}\n"
    )
    reasoning = (
        "f_%d carries a richer vector accumulator: a `struct Lanes` holding TWO four-wide quantities "
        "-- a per-lane sum of squares and a per-lane running max. It fills a buffer of %d elements "
        "bounded in [0, %d) by a floored modular map (DOMAIN NARROWING; per SEI CERT INT30-C/INT32-C "
        "each unsigned square is <= (%d-1)^2 < 2500 and the capped sum over <= %d terms stays below "
        "INT_MAX before conversion -- ISO C11 6.3.1.3/6.5.5/6.5.6). The fold helper advances all four lanes per 4-wide step (the "
        "unrolled SIMD body), a scalar tail handles the remainder, and BOTH quantities are then "
        "horizontally reduced: the lane sums via a horizontal add, the lane maxima via a horizontal "
        "max (ISO C11 6.5.8 relational compares). The result combines them as sum_of_squares minus "
        "the horizontal max, which stays non-negative and in range since hmax <= sum_of_squares. "
        "Distinct seeds yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d elements ((seed%%%d)+i*%d+%d)%%%d, then in "
        "a single vectorized pass keep four lane sum-of-squares AND four lane running maxima in a "
        "struct, horizontally reduce both, and return (sum of squares) - (horizontal max)." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 3 -- heap-backed gather + recursive tree-reduction horizontal sum.     #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_75(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Recursive masked pairwise reduction of lanes at or below threshold. */\n"
        "static unsigned tree_sum_%d(const unsigned *a, size_t n, unsigned threshold) {\n" % idx +
        "    if (n == 1u) return a[0] <= threshold ? a[0] : 0u;\n"
        "    size_t half = n >> 1u;\n"
        "    return tree_sum_%d(a, half, threshold) +\n" % idx +
        "           tree_sum_%d(a + half, n - half, threshold);\n" % idx +
        "}\n\n"
        + _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned buf[%d];\n" % n +
        _emit_fill_buf(idx, n, mul, add) +
        "    /* Pass 1: gather strided lanes into a heap-allocated 4-wide partial buffer. */\n"
        "    unsigned *lanes = malloc(sizeof(unsigned[4]));\n"
        "    if (lanes == NULL) return -1;\n"
        "    for (int k = 0; k < 4; ++k) lanes[k] = 0u;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        lanes[(unsigned)i & 3u] += buf[i] * buf[i];\n"
        "    }\n"
        "    unsigned lane_mean = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) >> 2u;\n"
        "    /* Pass 2: recursively reduce only lanes at or below their mean. */\n"
        "    unsigned result = tree_sum_%d(lanes, 4u, lane_mean);\n" % idx +
        "    free(lanes);\n"
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d is a heap-backed two-pass manual vectorization. It fills a fixed buffer of %d elements "
        "bounded in [0, %d) by a floored modular map (DOMAIN NARROWING; per SEI CERT INT30-C/INT32-C "
        "each unsigned square is <= (%d-1)^2 < 2500 and the capped lane partials over <= %d terms "
        "stay below INT_MAX before conversion -- ISO C11 6.3.1.3/6.5.5/6.5.6). Pass 1 gathers strided lanes (index modulo 4, the SIMD "
        "lane assignment) into a malloc'd 4-wide partial buffer of squares and derives their integer mean. "
        "Pass 2 is a recursive masked pairwise reduction -- the analogue of a comparison mask followed "
        "by the log-depth SIMD shuffle-add horizontal sum -- that folds only lanes at or below the mean. "
        "The malloc'd buffer is freed on "
        "every path (including the OOM early-return) per SEI CERT MEM31-C, so there is no leak. "
        "Distinct seeds yield distinct sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d elements ((seed%%%d)+i*%d+%d)%%%d, gather "
        "the squares into a heap-allocated 4-lane partial buffer by index modulo 4, derive the lane "
        "mean, then recursively sum only lanes at or below that mean (freeing the buffer)." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly ---------------------------------------------
def _pack(fn, seeds, exps, code, reasoning, instruction):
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
        "topic": _TOPIC,
    }


def gen_topic_75_tests(idx, complexity=0):
    """Spec-derived signed-boundary witnesses spanning every lane branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_75(seed, idx, complexity),
            discriminates_because=f"manual-vector-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_75.gen_tests = gen_topic_75_tests


def gen_topic_75_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified arithmetic and result-width negatives for vectorization."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_75(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_75(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: (
                    scale_entry_return_expressions(code, "f_%d" % idx)),
                "type_unsafe_cast": lambda code: (
                    _narrow_topic_75_public_result(code, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_75.gen_negatives = gen_topic_75_negatives
