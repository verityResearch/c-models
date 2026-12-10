"""Portable-SIMD family (GCC/Clang `__attribute__((vector_size))`), complexity-tiered.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped 0..3):

  tier 0 -- baseline: build a 4-lane int vector from the seed via a bounded
            modular map, apply a per-lane affine transform with vector `+`,
            then horizontally reduce to `max(lanes)*2 + sum(lanes)`.
  tier 1 -- tier 0 + a pre/post-processing stage: after the affine transform a
            vector MASK pass (keep a lane only if it passes a per-lane predicate,
            else zero it) is folded in before the same horizontal reduction.
            Adds a second helper and a second vector pass absent at tier 0.
  tier 2 -- a richer computation: TWO vector quantities are computed and folded
            together -- a vector of modular dot-product terms built by repeated
            addition AND a horizontal lane max -- and the scalar result combines
            both. A second computed quantity + a second reduction shape.
  tier 3 -- heap variant: malloc a `rows`-by-4 unsigned grid, fill each row from
            load-bearing vector additions, run a first pass accumulating modular
            column sums, then a second pass over the stored rows picking the
            column maxima; free the buffer. A contiguous heap/second-pass structure
            with explicit allocation + free.

Every tier: self-complete and warning-clean in GCC/Clang C11 translation mode
(with the named vector extension), entry fn f_{idx}(int seed) returning a scalar
int, discriminates (>=3 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C bit-for-bit), and frees every malloc (tier 3).
The C path normalizes the complete signed-int domain without negating INT_MIN,
then uses bounded unsigned reductions and unsigned vector arithmetic. Every lane
remains in [0, mod), with mod below 100, and final exact casts remain below
INT_MAX.
"""

from functools import lru_cache

TOPIC = ("SIMD & Vectorization: Portable SIMD via compiler vector extensions "
         "(__attribute__((vector_size)))")


def family_topic_79(idx, complexity=0):
    """Return a verified strict-C quadruplet for the portable-SIMD family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally-distinct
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


# --------------------------------------------------------------------------- #
# Shared oracle helper: floored, non-negative modulo (matches the C below).   #
# --------------------------------------------------------------------------- #
def _fmod(x, m):
    return ((x % m) + m) % m


def _lane_vals(seed, scale, bias, mod):
    """The 4 post-affine lane values, each bounded into [0, mod). Mirrors C."""
    s = _fmod(seed, mod)
    lanes = []
    for i in range(4):
        base = _fmod(s + i * 7 + 3, mod)          # raw lane, in [0, mod)
        lane = _fmod(base * scale + bias, mod)    # affine, re-reduced into range
        lanes.append(lane)
    return lanes


def _topic_79_params(idx):
    """Return the bounded affine geometry shared by all four tiers."""
    return 1 + idx % 6, idx % 5, 17 + idx % 30, 3 + idx % 4, 3 + idx % 4


def _topic_79_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    scale, bias, mod, keep_mod, rows = _topic_79_params(idx)
    lanes = _lane_vals(seed, scale, bias, mod)

    hmax = 0
    max_states0 = set()
    for i, value in enumerate(lanes):
        update = i == 0 or value > hmax
        max_states0.add(update)
        if update:
            hmax = value
    out0 = hmax * 2 + sum(lanes)

    keep_states = {
        (value + i) % keep_mod != 0 for i, value in enumerate(lanes)
    }
    kept = [
        value if (value + i) % keep_mod != 0 else 0
        for i, value in enumerate(lanes)
    ]
    out1 = max(kept) * 2 + sum(kept)

    wbase = 1 + idx % 4
    dot = 0
    dot_reduce_states = set()
    for i, value in enumerate(lanes):
        term = value * (wbase + i) % mod
        dot_reduce_states.add(dot + term >= mod)
        dot = (dot + term) % mod
    out2 = dot + max(lanes) * 3

    s = seed % mod
    grid = []
    for row_idx in range(rows):
        row = []
        for i in range(4):
            base = (s + row_idx * 5 + i * 7 + 3) % mod
            row.append((base * scale + bias) % mod)
        grid.append(row)
    colsum = [0, 0, 0, 0]
    for row in grid:
        for i, value in enumerate(row):
            colsum[i] = (colsum[i] + value) % mod
    colmax = [0, 0, 0, 0]
    max_states3 = set()
    for row in grid:
        for i, value in enumerate(row):
            update = value > colmax[i]
            max_states3.add(update)
            if update:
                colmax[i] = value
    out3 = sum(colsum) + 2 * sum(colmax)
    return (out0, out1, out2, out3), (
        max_states0, keep_states, dot_reduce_states, max_states3,
    )


def _oracle_topic_79(seed, idx, complexity=0):
    """Mirror the selected portable-vector tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_79_observation(seed, idx)[0][tier]


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity=0):
    """Mark only INT_MAX, where the negative hook injects signed overflow."""
    if seed == 2147483647:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_79(seed, idx, complexity)


def _inject_topic_79_signed_overflow(source, idx, complexity):
    """Inject one guarded INT_MAX overflow before otherwise-safe normalization."""
    del complexity
    needle = "    unsigned base = simd_norm_%d(seed);\n" % idx
    replacement = (
        "    int32_t unsafe_seed = (int32_t)seed;\n"
        "    if (unsafe_seed == INT32_MAX) unsafe_seed += 1;\n"
        "    unsigned base = simd_norm_%d(unsafe_seed);\n" % idx
    )
    if source.count(needle) != 1:
        raise ValueError(
            "topic-79 signed-overflow hook requires one safe normalization")
    return source.replace(needle, replacement, 1)


def _topic_79_branch_states(seed, idx):
    """Return max, indexed-mask, dot-reduction, and column-max states."""
    return _topic_79_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every tier branch."""
    candidates = (-2147483648, 2147483647, *range(100))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_79_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2 and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
        if (
            all(states == {False, True} for states in branch_sets)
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


# --------------------------------------------------------------------------- #
# Shared C helpers: MIN-safe normalization and bounded unsigned arithmetic.   #
# --------------------------------------------------------------------------- #
def _emit_math_helpers(idx, mod, *, include_reduce_by=False):
    reduce_by = (
        "static unsigned simd_reduce_by_%d(unsigned value, unsigned modulus) {\n" % idx +
        "    while (value >= modulus) {\n"
        "        value -= modulus;\n"
        "    }\n"
        "    return value;\n"
        "}\n\n"
        if include_reduce_by else ""
    )
    return (
        "#define SIMD_MOD_%d %dU\n\n" % (idx, mod) +
        "static unsigned simd_reduce_%d(unsigned value) {\n" % idx +
        "    while (value >= SIMD_MOD_%d) {\n" % idx +
        "        value -= SIMD_MOD_%d;\n" % idx +
        "    }\n"
        "    return value;\n"
        "}\n\n" +
        reduce_by +
        "static unsigned simd_scale_%d(unsigned value, unsigned scale) {\n" % idx +
        "    unsigned result = 0U;\n"
        "    for (unsigned count = 0U; count < scale; ++count) {\n"
        "        result = simd_reduce_%d(result + value);\n" % idx +
        "    }\n"
        "    return result;\n"
        "}\n\n"
        "static unsigned simd_reduce_full_%d(unsigned value) {\n" % idx +
        "    unsigned rem = 0U;\n"
        "    unsigned mask = ~0U;\n"
        "    mask -= mask >> 1U;\n"
        "    while (mask != 0U) {\n"
        "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        "        rem = (rem << 1U) | top;\n"
        "        if (rem >= SIMD_MOD_%d) {\n" % idx +
        "            rem -= SIMD_MOD_%d;\n" % idx +
        "        }\n"
        "        mask >>= 1U;\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        "static unsigned simd_norm_%d(int value) {\n" % idx +
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) {\n"
        "        magnitude = 0U - magnitude;\n"
        "    }\n"
        "    unsigned rem = simd_reduce_full_%d(magnitude);\n" % idx +
        "    if (value < 0 && rem != 0U) {\n"
        "        rem = SIMD_MOD_%d - rem;\n" % idx +
        "    }\n"
        "    return rem;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Tier 0 -- baseline: one 4-lane vector, affine transform, horizontal reduce. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    scale = 1 + (idx % 6)        # 1..6
    bias = idx % 5              # 0..4
    mod = 17 + (idx % 30)      # 17..46

    def ref(seed):
        lanes = _lane_vals(seed, scale, bias, mod)
        hmax = max(lanes)
        hsum = sum(lanes)
        return hmax * 2 + hsum

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_79(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned scale = %dU;\n" % scale +
        "    unsigned bias = %dU;\n" % bias +
        "    unsigned base = simd_norm_%d(seed);\n" % idx +
        "    unsigned int offsets __attribute__((vector_size(16))) = "
        "{3U, 10U, 17U, 24U};\n"
        "    unsigned int vb __attribute__((vector_size(16))) = "
        "{bias, bias, bias, bias};\n"
        "    unsigned int scaled_offsets __attribute__((vector_size(16))) = "
        "{0U, 0U, 0U, 0U};\n"
        "    for (unsigned count = 0U; count < scale; ++count) {\n"
        "        scaled_offsets += offsets;\n"
        "    }\n"
        "    unsigned base_scaled = simd_scale_%d(base, scale);\n" % idx +
        "    unsigned int vbase __attribute__((vector_size(16))) = "
        "{base_scaled, base_scaled, base_scaled, base_scaled};\n"
        "    unsigned int lin __attribute__((vector_size(16))) = "
        "scaled_offsets + vbase + vb;\n"
        "    unsigned hmax = 0U;\n"
        "    unsigned hsum = 0U;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        unsigned value = simd_reduce_%d(lin[i]);\n" % idx +
        "        if (i == 0U || value > hmax) hmax = value;\n"
        "        hsum += value;\n"
        "    }\n"
        "    return (int)(hmax * 2U + hsum);\n"
        "}\n"
    )

    reasoning = (
        "f_%d uses the GCC/Clang vector-size extension to declare four "
        "unsigned 32-bit lanes. A MIN-safe normalizer maps the complete int seed "
        "domain into [0,%d). The affine map is decomposed modulo %d: fixed offsets "
        "are scaled by load-bearing repeated vector `+`, while "
        "the seed-derived base is scaled by bounded repeated addition and broadcast "
        "back into the vector. Unsigned vector addition is defined, and every lane "
        "is reduced below %d. ISO C11 6.2.5 defines unsigned scalar arithmetic "
        "modulo the type range; the vector extension uses that unsigned element "
        "type. The horizontal result is "
        "below 6*%d and therefore converts to int exactly. Distinct signed-boundary "
        "seeds yield discriminating reductions." %
        (idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) with a GCC/Clang four-lane unsigned 32-bit "
        "vector: normalize the complete seed domain modulo %d, decompose the "
        "affine lanes into offsets {3,10,17,24} vector-scaled by %d repeated adds "
        "plus a "
        "repeatedly scaled seed broadcast and bias %d, reduce each lane into "
        "[0,%d), and return "
        "max(lanes)*2 + sum(lanes)." % (fn, mod, scale, bias, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 1 -- tier 0 + a vector MASK pass (predicate -> zero failing lanes).    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    scale = 1 + (idx % 6)
    bias = idx % 5
    mod = 17 + (idx % 30)
    keep_mod = 3 + (idx % 4)    # 3..6: keep lane iff (lane % keep_mod) != 0

    def ref(seed):
        lanes = _lane_vals(seed, scale, bias, mod)
        kept = [v if ((v + i) % keep_mod != 0) else 0
                for i, v in enumerate(lanes)]
        hmax = max(kept)
        hsum = sum(kept)
        return hmax * 2 + hsum

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_79(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod, include_reduce_by=True) +
        "static unsigned mask_lane_%d(unsigned value, unsigned index,\n" % idx +
        "                              unsigned modulus) {\n"
        "    unsigned residue = simd_reduce_by_%d(value + index, modulus);\n" % idx +
        "    return residue == 0U ? 0U : value;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned scale = %dU;\n" % scale +
        "    unsigned bias = %dU;\n" % bias +
        "    unsigned keep_mod = %dU;\n" % keep_mod +
        "    unsigned base = simd_norm_%d(seed);\n" % idx +
        "    unsigned int offsets __attribute__((vector_size(16))) = "
        "{3U, 10U, 17U, 24U};\n"
        "    unsigned int scaled_offsets __attribute__((vector_size(16))) = "
        "{0U, 0U, 0U, 0U};\n"
        "    for (unsigned count = 0U; count < scale; ++count) {\n"
        "        scaled_offsets += offsets;\n"
        "    }\n"
        "    unsigned int vb __attribute__((vector_size(16))) = "
        "{bias, bias, bias, bias};\n"
        "    unsigned base_scaled = simd_scale_%d(base, scale);\n" % idx +
        "    unsigned int vbase __attribute__((vector_size(16))) = "
        "{base_scaled, base_scaled, base_scaled, base_scaled};\n"
        "    unsigned int lin __attribute__((vector_size(16))) = "
        "scaled_offsets + vbase + vb;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        lin[i] = simd_reduce_%d(lin[i]);\n" % idx +
        "        lin[i] = mask_lane_%d(lin[i], i, keep_mod);\n" % idx +
        "    }\n"
        "    unsigned hmax = 0U;\n"
        "    unsigned hsum = 0U;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        unsigned value = lin[i];\n"
        "        if (i == 0U || value > hmax) hmax = value;\n"
        "        hsum += value;\n"
        "    }\n"
        "    return (int)(hmax * 2U + hsum);\n"
        "}\n"
    )

    reasoning = (
        "f_%d retains the unsigned four-lane affine vector pass and adds "
        "an indexed mask pass. MIN-safe normalization and bounded repeated scalar "
        "and vector additions reproduce the affine map without signed edges or an "
        "unmapped vector product. Each lane is reduced below %d. The mask "
        "uses bounded subtraction to decide divisibility by %d without a signed "
        "remainder numerator, and can only replace a lane with zero. Consequently "
        "ISO C11 6.2.5 unsigned arithmetic applies to every scalar lane operation. "
        "The horizontal result remains below 6*%d and converts exactly to int; the "
        "indexed keep/drop states are both witnessed." %
        (idx, mod, keep_mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) with a four-lane unsigned 32-bit vector: "
        "normalize the seed, form affine lanes value*%d + %d modulo %d through "
        "bounded repeated vector addition, zero lanes whose value plus index is divisible "
        "by %d, and return max(lanes)*2 + sum(lanes)." %
        (fn, scale, bias, mod, keep_mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 2 -- two folded quantities: a modular dot accumulator + a vector max.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    scale = 1 + (idx % 6)
    bias = idx % 5
    mod = 17 + (idx % 30)
    wbase = 1 + (idx % 4)       # weight base for the dot accumulator

    def ref(seed):
        lanes = _lane_vals(seed, scale, bias, mod)
        weights = [_fmod(wbase + i, mod) for i in range(4)]
        # Quantity 1: modular dot accumulator (each product re-reduced into [0,mod)).
        dot = 0
        for i in range(4):
            dot = _fmod(dot + _fmod(lanes[i] * weights[i], mod), mod)
        # Quantity 2: horizontal max.
        hmax = max(lanes)
        return dot + hmax * 3

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_79(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned scale = %dU;\n" % scale +
        "    unsigned bias = %dU;\n" % bias +
        "    unsigned wbase = %dU;\n" % wbase +
        "    unsigned base = simd_norm_%d(seed);\n" % idx +
        "    unsigned int offsets __attribute__((vector_size(16))) = "
        "{3U, 10U, 17U, 24U};\n"
        "    unsigned int scaled_offsets __attribute__((vector_size(16))) = "
        "{0U, 0U, 0U, 0U};\n"
        "    for (unsigned count = 0U; count < scale; ++count) {\n"
        "        scaled_offsets += offsets;\n"
        "    }\n"
        "    unsigned int vb __attribute__((vector_size(16))) = "
        "{bias, bias, bias, bias};\n"
        "    unsigned int affine_offsets __attribute__((vector_size(16))) = "
        "scaled_offsets + vb;\n"
        "    unsigned base_scaled = simd_scale_%d(base, scale);\n" % idx +
        "    unsigned int vbase __attribute__((vector_size(16))) = "
        "{base_scaled, base_scaled, base_scaled, base_scaled};\n"
        "    unsigned int lin __attribute__((vector_size(16))) = "
        "affine_offsets + vbase;\n"
        "    unsigned int weights __attribute__((vector_size(16))) = "
        "{0U, 0U, 0U, 0U};\n"
        "    unsigned weight = wbase;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        weights[i] = weight;\n"
        "        weight = simd_reduce_%d(weight + 1U);\n" % idx +
        "    }\n"
        "    unsigned int products __attribute__((vector_size(16))) = "
        "{0U, 0U, 0U, 0U};\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        lin[i] = simd_reduce_%d(lin[i]);\n" % idx +
        "        unsigned offset_value = simd_reduce_%d(affine_offsets[i]);\n" % idx +
        "        unsigned offset_term = simd_scale_%d(offset_value, weights[i]);\n" % idx +
        "        unsigned base_term = simd_scale_%d(base_scaled, weights[i]);\n" % idx +
        "        products[i] = simd_reduce_%d(offset_term + base_term);\n" % idx +
        "    }\n"
        "    unsigned dot = 0U;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        dot = simd_reduce_%d(dot + products[i]);\n" % idx +
        "    }\n"
        "    unsigned hmax = 0U;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        if (i == 0U || lin[i] > hmax) hmax = lin[i];\n"
        "    }\n"
        "    return (int)(dot + hmax * 3U);\n"
        "}\n"
    )

    reasoning = (
        "f_%d computes two load-bearing unsigned vector quantities. "
        "MIN-safe normalization plus repeated scalar and vector addition avoids "
        "signed or analyzer-opaque products. The first vector holds affine lanes; "
        "the second holds their element-wise products with incremental weights, "
        "computed by bounded repeated addition under modular decomposition. Every "
        "lane, term, and accumulator is reduced below %d by bounded subtraction. "
        "This uses the modulo guarantee for unsigned arithmetic in ISO C11 6.2.5. "
        "The independent horizontal maximum is below %d, so dot+3*max is below "
        "4*%d and converts exactly to int. Both dot-reduction branches and max "
        "states are witnessed." % (idx, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) with unsigned four-lane vector arithmetic: "
        "build affine lanes value*%d + %d modulo %d by bounded repeated addition, "
        "form a second product vector with incremental weights the same way, then "
        "return its modular sum plus 3*max(lanes)." %
        (fn, scale, bias, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap: malloc a rows-by-four grid, vector-fill, two passes, free.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    scale = 1 + (idx % 6)
    bias = idx % 5
    mod = 17 + (idx % 30)
    rows = 3 + (idx % 4)       # 3..6 rows of 4 lanes each

    def ref(seed):
        s = _fmod(seed, mod)
        # Build `rows` rows; each row r has 4 affine lanes derived from (s, r, i).
        grid = []
        for r in range(rows):
            row = []
            for i in range(4):
                base = _fmod(s + r * 5 + i * 7 + 3, mod)
                lane = _fmod(base * scale + bias, mod)
                row.append(lane)
            grid.append(row)
        # Pass 1: per-column running modular sum (a 4-lane column fold).
        colsum = [0, 0, 0, 0]
        for r in range(rows):
            for i in range(4):
                colsum[i] = _fmod(colsum[i] + grid[r][i], mod)
        # Pass 2: per-column max over the stored rows.
        colmax = [0, 0, 0, 0]
        for r in range(rows):
            for i in range(4):
                if grid[r][i] > colmax[i]:
                    colmax[i] = grid[r][i]
        # Combine: sum of column sums + 2 * sum of column maxes.
        total = sum(colsum) + 2 * sum(colmax)
        return total

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_79(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    unsigned scale = %dU;\n" % scale +
        "    unsigned bias = %dU;\n" % bias +
        "    size_t rows = %dU;\n" % rows +
        "    unsigned base = simd_norm_%d(seed);\n" % idx +
        "    unsigned (*grid)[4] = malloc(sizeof(unsigned[%d][4]));\n" % rows +
        "    if (grid == NULL) return -1;\n"
        "    unsigned int offsets __attribute__((vector_size(16))) = "
        "{3U, 10U, 17U, 24U};\n"
        "    unsigned int scaled_offsets __attribute__((vector_size(16))) = "
        "{0U, 0U, 0U, 0U};\n"
        "    for (unsigned count = 0U; count < scale; ++count) {\n"
        "        scaled_offsets += offsets;\n"
        "    }\n"
        "    unsigned int vb __attribute__((vector_size(16))) = "
        "{bias, bias, bias, bias};\n"
        "    unsigned row_start = base;\n"
        "    for (size_t r = 0U; r < rows; ++r) {\n"
        "        unsigned row_scaled = simd_scale_%d(row_start, scale);\n" % idx +
        "        unsigned int vrow __attribute__((vector_size(16))) = "
        "{row_scaled, row_scaled, row_scaled, row_scaled};\n"
        "        unsigned int lin __attribute__((vector_size(16))) = "
        "scaled_offsets + vrow + vb;\n"
        "        for (unsigned i = 0U; i < 4U; ++i) {\n"
        "            grid[r][i] = simd_reduce_%d(lin[i]);\n" % idx +
        "        }\n"
        "        row_start = simd_reduce_%d(row_start + 5U);\n" % idx +
        "    }\n"
        "    unsigned colsum[4] = {0U, 0U, 0U, 0U};\n"
        "    for (size_t r = 0U; r < rows; ++r) {\n"
        "        for (unsigned i = 0U; i < 4U; ++i) {\n"
        "            colsum[i] = simd_reduce_%d(colsum[i] + grid[r][i]);\n" % idx +
        "        }\n"
        "    }\n"
        "    unsigned colmax[4] = {0U, 0U, 0U, 0U};\n"
        "    for (size_t r = 0U; r < rows; ++r) {\n"
        "        for (unsigned i = 0U; i < 4U; ++i) {\n"
        "            if (grid[r][i] > colmax[i]) colmax[i] = grid[r][i];\n"
        "        }\n"
        "    }\n"
        "    free(grid);\n"
        "    unsigned total = 0U;\n"
        "    for (unsigned i = 0U; i < 4U; ++i) {\n"
        "        total += colsum[i] + colmax[i] + colmax[i];\n"
        "    }\n"
        "    return (int)total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d heap-allocates a %d-by-four unsigned grid. One MIN-safe "
        "seed normalization and an incremental row cursor reproduce the affine "
        "grid without signed index products. Fixed lane offsets are scaled by "
        "load-bearing repeated vector addition; each row base is scaled by bounded "
        "scalar addition and broadcast before the vector additions. Every stored "
        "lane is reduced below %d under the ISO C11 6.2.5 unsigned-arithmetic "
        "rules. A first stored-row pass maintains four modular "
        "column sums; a second computes four column maxima. The final unsigned "
        "total is below 12*%d and converts exactly to int. The allocation is checked "
        "and freed, and both column-max branch states are witnessed." %
        (idx, rows, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): allocate a %d-by-four unsigned grid, fill "
        "it through vector additions with affine lanes value*%d + %d modulo %d, compute "
        "per-column modular sums and maxima in separate passes, free the grid, and "
        "return sum(colsum) + 2*sum(colmax)." %
        (fn, rows, scale, bias, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, seeds, exps, code, reasoning, instruction):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
        "topic": TOPIC,
    }


def gen_topic_79_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning every portable-vector branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_79(seed, idx, complexity),
            discriminates_because=f"portable-vector-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_79.gen_tests = gen_topic_79_tests


def gen_topic_79_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and sanitizer-bound portable-vector negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_79(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_79(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": lambda code: (
                    _inject_topic_79_signed_overflow(
                        code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_79.gen_negatives = gen_topic_79_negatives
