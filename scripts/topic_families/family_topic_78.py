"""SIMD & Vectorization family: horizontal reductions (sum/min/max) with SIMD
lanes, COMPLEXITY-TIERED into four structurally distinct skeletons.

A SIMD horizontal reduction collapses the lanes of a vector register into one
scalar. Hardware intrinsics (e.g. _mm256_hadd_epi32 + a shuffle, or ARM NEON
vaddvq) are not ISO C11, so every tier MODELS a vector register as a fixed-size
lane array filled deterministically from the seed and reduces it in portable,
deterministic standard C. The four tiers are different CODE SKELETONS, not just
different constants:

  complexity 0 -- baseline: fill one 8-lane register from the seed, do a single
    horizontal reduction (sum, min, max folded over the lanes) and pack the three
    sub-results into one scalar return. One helper + the entry point.

  complexity 1 -- + a pre-processing SATURATE pass: a second helper clamps every
    lane to a ceiling (modeling a vector min against a broadcast constant) BEFORE
    the horizontal reduction runs. Adds a distinct lane-wise transform stage.

  complexity 2 -- TWO registers + a vertical (lane-wise) combine, THEN a single
    horizontal reduction over the combined register, and a SECOND computed
    quantity (a lane-parity-weighted horizontal sum) folded into the packed
    result. A richer multi-register data shape with two reductions.

  complexity 3 -- a malloc'd register array (a "tile" of several SIMD rows): each
    row is horizontally reduced to an anchored sum/max scalar held in a heap partials
    buffer, then a SECOND-pass horizontal reduction folds the partials into the
    final scalar (a classic two-level tree reduction). Heap allocation, a partials
    structure, and a two-pass reduction -- the most elaborate variant.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), entry fn f_{idx}(int seed) returning a scalar int, discriminates (>=4
asserts, >=2 distinct expected values from a Python oracle that EXACTLY mirrors
the C bit-for-bit), and F6-overflow-safe (every lane is bounded in [0, mod) with
mod <= 64 via a FLOORED modular map applied identically in Python and C, lane
counts are small fixed constants, packing fields are masked, so per SEI CERT
INT30-C/INT32-C no value, no horizontal sum, and no packed word can overflow).
malloc (tier 3) is freed on every path per SEI CERT MEM31-C. Verified against
admit_c_quad for idx 0,1,2,777 at every tier (ADMIT_ALL, 4 distinct skeletons).
"""

from functools import lru_cache


_TOPIC = "SIMD & Vectorization: Horizontal reductions (sum/min/max) with SIMD lanes"


def family_topic_78(idx, complexity=0):
    """Return a verified strict-C quadruplet for the SIMD horizontal-reduction
    family at one of four structurally distinct complexity tiers.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every body is globally unique.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    lanes, mod, mul, add, sat, rows = _topic_78_params(idx)
    seeds = _seeds_for_idx(idx)

    def lane_val(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's
        # truncated `%` for ANY seed sign; identical to `seed % mod` for the
        # family's positive seeds. Bounds every lane in [0, mod).
        s = ((seed % mod) + mod) % mod
        return (s + i * mul + add) % mod

    if complexity == 0:
        return _level0(idx, fn, lanes, mod, mul, add, seeds, lane_val)
    if complexity == 1:
        return _level1(idx, fn, lanes, mod, mul, add, sat, seeds, lane_val)
    if complexity == 2:
        return _level2(idx, fn, lanes, mod, mul, add, seeds, lane_val)
    return _level3(idx, fn, lanes, mod, mul, add, rows, seeds, lane_val)


def _topic_78_params(idx):
    """Return the bounded lane geometry shared by all four levels."""
    lanes = 8
    mod = 16 + idx % 49
    return lanes, mod, 1 + idx % 7, idx % 13, 4 + idx % (mod - 5), 3 + idx % 4


def _topic_78_lane(seed, i, idx):
    """Mirror the C floored-modulo lane map for every signed int seed."""
    _, mod, mul, add, _, _ = _topic_78_params(idx)
    return (seed % mod + i * mul + add) % mod


def _topic_78_observation(seed, idx):
    """Return all level outputs and their load-bearing predicate outcomes."""
    lanes, mod, _, _, sat, rows = _topic_78_params(idx)
    reg = [_topic_78_lane(seed, i, idx) for i in range(lanes)]
    hmin = 2147483647
    hmax = 0
    extrema0 = set()
    for value in reg:
        extrema0.update((value < hmin, value > hmax))
        hmin = min(hmin, value)
        hmax = max(hmax, value)
    out0 = (hmax & 0xFF) | ((hmin & 0xFF) << 8) | ((sum(reg) & 0xFFFF) << 16)

    saturate_states = {value > sat for value in reg}
    saturated = [min(value, sat) for value in reg]
    out1 = (
        (max(saturated) & 0xFF)
        | ((min(saturated) & 0xFF) << 8)
        | ((sum(saturated) & 0xFFFF) << 16)
    )

    other = [_topic_78_lane(seed + 1, i, idx) for i in range(lanes)]
    combine_states = {reg[i] > other[i] for i in range(lanes)}
    combined = [max(reg[i], other[i]) for i in range(lanes)]
    weighted = sum(
        value if i % 2 == 0 else -value for i, value in enumerate(combined)
    ) % mod
    out2 = (
        (max(combined) & 0x7F)
        | ((min(combined) & 0x7F) << 7)
        | ((sum(combined) & 0x1FF) << 14)
        | ((weighted & 0x7F) << 23)
    )

    partials = []
    for row_idx in range(rows):
        row = [
            _topic_78_lane(seed, row_idx * lanes + i, idx)
            for i in range(lanes)
        ]
        partials.append((sum(row) + max(row)) % mod)
    pmin = 2147483647
    pmax = 0
    extrema3 = set()
    for value in partials:
        extrema3.update((value < pmin, value > pmax))
        pmin = min(pmin, value)
        pmax = max(pmax, value)
    out3 = (pmax & 0xFF) | ((pmin & 0xFF) << 8) | ((sum(partials) & 0xFFFF) << 16)
    return (out0, out1, out2, out3), (
        extrema0, saturate_states, combine_states, extrema3,
    )


def _oracle_topic_78(seed, idx, complexity=0):
    """Mirror the selected horizontal-reduction level exactly."""
    level = max(0, min(int(complexity), 3))
    return _topic_78_observation(seed, idx)[0][level]


def _oracle_topic_78_narrow_packed_result(seed, idx, complexity=0):
    """Bug oracle for truncating the public packed result to 16 bits."""
    return _oracle_topic_78(seed, idx, complexity) & 0xFFFF


def _narrow_topic_78_packed_result(source, idx, complexity):
    """Narrow only the entry function's final packed return value."""
    del idx, complexity
    needle = "    return (int)packed;\n"
    if source.count(needle) != 1:
        raise ValueError(
            "topic-78 type-cast hook requires exactly one packed return"
        )
    return source.replace(
        needle, "    return (int)(unsigned short)packed;\n", 1)


def _topic_78_branch_states(seed, idx):
    """Return extrema, saturation, combine, and partial-extrema states."""
    return _topic_78_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every level branch."""
    candidates = (-2147483648, 2147483647, *range(100))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_78_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[level]
                   for level, states in enumerate(branches))
            or any(len(output_sets[level]) < 2 and output not in output_sets[level]
                   for level, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for level in range(4):
                branch_sets[level].update(branches[level])
                output_sets[level].add(outputs[level])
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
# Shared C helpers: MIN-safe normalization and bounded unsigned reductions.    #
# --------------------------------------------------------------------------- #
def _emit_math_helpers(idx, mod):
    return (
        "#define HRED_MOD_%d %dU\n\n" % (idx, mod) +
        "static unsigned hred_reduce_%d(unsigned value) {\n" % idx +
        "    while (value >= HRED_MOD_%d) {\n" % idx +
        "        value -= HRED_MOD_%d;\n" % idx +
        "    }\n"
        "    return value;\n"
        "}\n\n"
        "static unsigned hred_reduce_full_%d(unsigned value) {\n" % idx +
        "    unsigned rem = 0U;\n"
        "    unsigned mask = ~0U;\n"
        "    mask -= mask >> 1U;\n"
        "    while (mask != 0U) {\n"
        "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        "        rem = (rem << 1U) | top;\n"
        "        if (rem >= HRED_MOD_%d) {\n" % idx +
        "            rem -= HRED_MOD_%d;\n" % idx +
        "        }\n"
        "        mask >>= 1U;\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        "static int hred_norm_%d(int value) {\n" % idx +
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) {\n"
        "        magnitude = 0U - magnitude;\n"
        "    }\n"
        "    unsigned rem = hred_reduce_full_%d(magnitude);\n" % idx +
        "    if (value < 0 && rem != 0U) {\n"
        "        rem = HRED_MOD_%d - rem;\n" % idx +
        "    }\n"
        "    return (int)rem;\n"
        "}\n\n"
    )


def _emit_fill(idx, mul, add, count_expr, buffer="reg", seed_offset=0,
               indent="    "):
    """Fill one register without signed products or additive remainders."""
    local = buffer.replace("->", "_").replace("[", "_").replace("]", "_")
    return (
        "%sunsigned base_%s = (unsigned)hred_norm_%d(seed);\n" %
        (indent, local, idx) +
        "%sunsigned lane_%s = hred_reduce_%d(base_%s + %dU + %dU);\n" %
        (indent, local, idx, local, seed_offset, add) +
        "%sfor (size_t i = 0; i < %s; ++i) {\n" %
        (indent, count_expr) +
        "%s    %s[i] = (int)lane_%s;\n" % (indent, buffer, local) +
        "%s    lane_%s = hred_reduce_%d(lane_%s + %dU);\n" %
        (indent, local, idx, local, mul) +
        "%s}\n" % indent
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: one register, one horizontal reduction, packed scalar.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, lanes, mod, mul, add, seeds, lane_val):
    # Packed return: bits 0-7 = hmax, 8-15 = hmin, 16-31 = hsum.
    # hsum <= lanes*(mod-1) <= 8*63 = 504 fits 16 bits; hmin,hmax < mod <= 64 fit 8 bits.
    def ref(seed):
        reg = [lane_val(seed, i) for i in range(lanes)]
        hsum = sum(reg)
        hmin = min(reg)
        hmax = max(reg)
        return (hmax & 0xFF) | ((hmin & 0xFF) << 8) | ((hsum & 0xFFFF) << 16)

    exps = [_oracle_topic_78(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Horizontal reduction of one SIMD register: fold lanes -> (sum,min,max). */\n"
        "static unsigned hreduce_%d(const int *reg, size_t n,\n" % idx +
        "                            unsigned *out_min, unsigned *out_max) {\n"
        "    unsigned hsum = 0U;\n"
        "    unsigned hmin = ~0U;\n"
        "    unsigned hmax = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned v = (unsigned)reg[i];\n"
        "        hsum += v;\n"
        "        if (v < hmin) hmin = v;\n"
        "        if (v > hmax) hmax = v;\n"
        "    }\n"
        "    *out_min = hmin;\n"
        "    *out_max = hmax;\n"
        "    return hsum;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int reg[%d];\n" % lanes +
        _emit_fill(idx, mul, add, str(lanes)) +
        "    unsigned hmin = 0U, hmax = 0U;\n"
        "    unsigned hsum = hreduce_%d(reg, %dU, &hmin, &hmax);\n" % (idx, lanes) +
        "    unsigned packed = (hmax & 0xFFU) | ((hmin & 0xFFU) << 8U)\n"
        "                    | ((hsum & 0xFFFFU) << 16U);\n"
        "    return (int)packed;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models an %d-lane SIMD register filled from the seed by a modular map, so every lane is "
        "bounded in [0, %d) and per SEI CERT INT30-C/INT32-C no lane value can overflow. It performs a "
        "single horizontal reduction (ISO C11 6.5.6 additive and 6.5.8 relational operators) folding the "
        "lanes into a horizontal sum, min, and max, then packs them into one 32-bit scalar (bits 0-7 max, "
        "8-15 min, 16-31 sum). The horizontal sum is at most %d*(%d-1) = %d which fits the 16-bit field, "
        "and min/max are each a single lane < %d fitting 8 bits, so the masked pack cannot overflow. "
        "Distinct seeds yield distinct packed reductions, so the testbench discriminates against any "
        "constant-return stub." % (idx, lanes, mod, lanes, mod, lanes * (mod - 1), mod)
    )
    instruction = (
        "Implement int %s(int seed): fill an %d-lane SIMD register with lane i = "
        "((seed%%%d)+i*%d+%d)%%%d, perform a horizontal reduction computing the lane sum, min and max, "
        "and return them packed into one int (bits 0-7 max, 8-15 min, 16-31 sum)." %
        (fn, lanes, mod, mul, add, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- level 0 + a pre-reduction lane-wise SATURATE pass.               #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, lanes, mod, mul, add, sat, seeds, lane_val):
    def ref(seed):
        reg = [lane_val(seed, i) for i in range(lanes)]
        # Pre-processing: saturate (vector min against a broadcast ceiling).
        reg = [v if v < sat else sat for v in reg]
        hsum = sum(reg)
        hmin = min(reg)
        hmax = max(reg)
        return (hmax & 0xFF) | ((hmin & 0xFF) << 8) | ((hsum & 0xFFFF) << 16)

    exps = [_oracle_topic_78(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Pre-processing pass: saturate each lane to ceiling (vector min vs broadcast). */\n"
        "static void saturate_%d(int *reg, size_t n, int ceil) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (reg[i] > ceil) reg[i] = ceil;\n"
        "    }\n"
        "}\n\n"
        "/* Horizontal reduction of one SIMD register: fold lanes -> (sum,min,max). */\n"
        "static unsigned hreduce_%d(const int *reg, size_t n,\n" % idx +
        "                            unsigned *out_min, unsigned *out_max) {\n"
        "    unsigned hsum = 0U;\n"
        "    unsigned hmin = ~0U;\n"
        "    unsigned hmax = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned v = (unsigned)reg[i];\n"
        "        hsum += v;\n"
        "        if (v < hmin) hmin = v;\n"
        "        if (v > hmax) hmax = v;\n"
        "    }\n"
        "    *out_min = hmin;\n"
        "    *out_max = hmax;\n"
        "    return hsum;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int reg[%d];\n" % lanes +
        _emit_fill(idx, mul, add, str(lanes)) +
        "    saturate_%d(reg, %dU, %d);\n" % (idx, lanes, sat) +
        "    unsigned hmin = 0U, hmax = 0U;\n"
        "    unsigned hsum = hreduce_%d(reg, %dU, &hmin, &hmax);\n" % (idx, lanes) +
        "    unsigned packed = (hmax & 0xFFU) | ((hmin & 0xFFU) << 8U)\n"
        "                    | ((hsum & 0xFFFFU) << 16U);\n"
        "    return (int)packed;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the baseline with a pre-reduction lane-wise SATURATE pass: saturate_%d clamps every "
        "lane to the ceiling %d (modeling a SIMD vector-min against a broadcast constant) BEFORE the "
        "horizontal reduction runs. Lanes start bounded in [0, %d) by the modular map and saturation only "
        "lowers them, so per SEI CERT INT30-C/INT32-C every value stays in range. hreduce then folds the "
        "saturated lanes into a horizontal sum (<= %d*%d = %d, fits the 16-bit field), min and max (each < "
        "%d, fit 8 bits), masked into one packed scalar (ISO C11 6.5.6/6.5.8). Distinct seeds yield "
        "distinct saturated reductions, so the testbench discriminates against any constant-return stub." %
        (idx, idx, sat, mod, lanes, sat, lanes * sat, mod)
    )
    instruction = (
        "Implement int %s(int seed): fill an %d-lane register with lane i = ((seed%%%d)+i*%d+%d)%%%d, "
        "saturate every lane to a ceiling of %d, then horizontally reduce to the lane sum, min and max "
        "and return them packed (bits 0-7 max, 8-15 min, 16-31 sum)." %
        (fn, lanes, mod, mul, add, mod, sat)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- TWO registers, vertical combine, two horizontal reductions.       #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, lanes, mod, mul, add, seeds, lane_val):
    def ref(seed):
        a = [lane_val(seed, i) for i in range(lanes)]
        # Second register: a different seed-offset so the two registers differ.
        b = [lane_val(seed + 1, i) for i in range(lanes)]
        # Vertical (lane-wise) combine: lane-wise max of the two registers,
        # each result floored-mod `mod` to stay in [0, mod).
        comb = [(max(a[i], b[i]) % mod) for i in range(lanes)]
        # First horizontal reduction: sum/min/max of the combined register.
        hsum = sum(comb)
        hmin = min(comb)
        hmax = max(comb)
        # Second computed quantity: parity-weighted horizontal sum (even lanes
        # added, odd lanes subtracted) reduced into [0, mod) by floored modulo.
        weighted = 0
        for i in range(lanes):
            weighted += comb[i] if (i % 2 == 0) else -comb[i]
        weighted = ((weighted % mod) + mod) % mod
        return ((hmax & 0x7F) | ((hmin & 0x7F) << 7) |
                ((hsum & 0x1FF) << 14) | ((weighted & 0x7F) << 23))

    exps = [_oracle_topic_78(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Vertical (lane-wise) combine of two already-bounded registers. */\n"
        "static void vcombine_%d(const int *a, const int *b, int *out,\n" % idx +
        "                         size_t n) {\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int m = (a[i] > b[i]) ? a[i] : b[i];\n"
        "        out[i] = m;\n"
        "    }\n"
        "}\n\n"
        "/* Horizontal reduction of one SIMD register: fold lanes -> (sum,min,max). */\n"
        "static unsigned hreduce_%d(const int *reg, size_t n,\n" % idx +
        "                            unsigned *out_min, unsigned *out_max) {\n"
        "    unsigned hsum = 0U;\n"
        "    unsigned hmin = ~0U;\n"
        "    unsigned hmax = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned v = (unsigned)reg[i];\n"
        "        hsum += v;\n"
        "        if (v < hmin) hmin = v;\n"
        "        if (v > hmax) hmax = v;\n"
        "    }\n"
        "    *out_min = hmin;\n"
        "    *out_max = hmax;\n"
        "    return hsum;\n"
        "}\n\n"
        "/* Second horizontal reduction: even sum minus odd sum modulo HRED_MOD. */\n"
        "static unsigned hweighted_%d(const int *reg, size_t n) {\n" % idx +
        "    unsigned even = 0U;\n"
        "    unsigned odd = 0U;\n"
        "    for (size_t i = 0; i < n; i += 2U) {\n"
        "        even = hred_reduce_%d(even + (unsigned)reg[i]);\n" % idx +
        "    }\n"
        "    for (size_t i = 1U; i < n; i += 2U) {\n"
        "        odd = hred_reduce_%d(odd + (unsigned)reg[i]);\n" % idx +
        "    }\n"
        "    if (even >= odd) return even - odd;\n"
        "    return HRED_MOD_%d - (odd - even);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int a[%d];\n" % lanes +
        "    int b[%d];\n" % lanes +
        "    int comb[%d];\n" % lanes +
        _emit_fill(idx, mul, add, str(lanes), buffer="a") +
        _emit_fill(idx, mul, add, str(lanes), buffer="b", seed_offset=1) +
        "    vcombine_%d(a, b, comb, %dU);\n" % (idx, lanes) +
        "    unsigned hmin = 0U, hmax = 0U;\n"
        "    unsigned hsum = hreduce_%d(comb, %dU, &hmin, &hmax);\n" % (idx, lanes) +
        "    unsigned weighted = hweighted_%d(comb, %dU);\n" % (idx, lanes) +
        "    unsigned packed = (hmax & 0x7FU) | ((hmin & 0x7FU) << 7U)\n"
        "                    | ((hsum & 0x1FFU) << 14U)\n"
        "                    | ((weighted & 0x7FU) << 23U);\n"
        "    return (int)packed;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models TWO %d-lane SIMD registers filled from the seed (a from seed, b from seed+1) by a "
        "modular map, so every lane is bounded in [0, %d) and per SEI CERT INT30-C/INT32-C cannot overflow. "
        "It first does a VERTICAL lane-wise combine (lane-wise max, floored into [0, %d)), then runs a "
        "horizontal reduction over the combined register for the sum/min/max, AND a second computed "
        "quantity -- a parity-weighted horizontal sum (even lanes added, odd subtracted) reduced by floored "
        "modulo into [0, %d) so the signed accumulator stays bounded. The four sub-results pack into one "
        "scalar in disjoint fields (bits 0-6 max, 7-13 min, 14-22 sum < %d, "
        "23-29 weighted < %d): the horizontal sum is at "
        "most %d*(%d-1) = %d fitting 16 bits, the others fit their masked fields, so no field overflows "
        "(ISO C11 6.5.6/6.5.8). Distinct seeds yield distinct combined reductions, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, lanes, mod, mod, mod, mod, mod, lanes, mod, lanes * (mod - 1))
    )
    instruction = (
        "Implement int %s(int seed): fill two %d-lane registers (a from seed, b from seed+1, lane i = "
        "((seed'%%%d)+i*%d+%d)%%%d), lane-wise combine them by max (mod %d), horizontally reduce the "
        "combined register to sum/min/max, also compute a parity-weighted horizontal sum mod %d, and "
        "return all four in disjoint fields of one int." %
        (fn, lanes, mod, mul, add, mod, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap tile of SIMD rows + two-level (per-row then partials) reduce. #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, lanes, mod, mul, add, rows, seeds, lane_val):
    def ref(seed):
        # Build a tile of `rows` SIMD registers; each row is offset by row*lanes
        # in the modular map so rows differ.
        partials = []
        for r in range(rows):
            row = [lane_val(seed, r * lanes + i) for i in range(lanes)]
            # Per-row horizontal reduction: anchored sum/max partial. Folding
            # the maximum prevents whole-tile seed cancellation modulo `mod`.
            row_sum = (sum(row) + max(row)) % mod
            partials.append(row_sum)
        # Second-pass horizontal reduction over the partials: fold to sum/min/max.
        psum = sum(partials)
        pmin = min(partials)
        pmax = max(partials)
        return (pmax & 0xFF) | ((pmin & 0xFF) << 8) | ((psum & 0xFFFF) << 16)

    exps = [_oracle_topic_78(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* Per-row horizontal reduction: anchored sum/max, floored into [0,mod). */\n"
        "static unsigned hsum_row_%d(const int *row, size_t n) {\n" % idx +
        "    unsigned s = 0U;\n"
        "    unsigned mx = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned value = (unsigned)row[i];\n"
        "        s += value;\n"
        "        if (value > mx) mx = value;\n"
        "    }\n"
        "    return hred_reduce_%d(s + mx);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t rows = %dU;\n" % rows +
        "    size_t lanes = %dU;\n" % lanes +
        "    /* Heap tile: rows*lanes ints, plus a heap partials buffer of `rows`. */\n"
        "    int *tile = malloc(rows * lanes * sizeof *tile);\n"
        "    if (tile == NULL) return -1;\n"
        "    unsigned *partials = malloc(rows * sizeof *partials);\n"
        "    if (partials == NULL) { free(tile); return -1; }\n"
        "    unsigned base = (unsigned)hred_norm_%d(seed);\n" % idx +
        "    unsigned lane = hred_reduce_%d(base + %dU);\n" % (idx, add) +
        "    for (size_t r = 0; r < rows; ++r) {\n"
        "        int *reg = tile + r * lanes;\n"
        "        for (size_t i = 0; i < lanes; ++i) {\n"
        "            reg[i] = (int)lane;\n"
        "            lane = hred_reduce_%d(lane + %dU);\n" % (idx, mul) +
        "        }\n"
        "        partials[r] = hsum_row_%d(reg, lanes);\n" % idx +
        "    }\n"
        "    /* Second-pass horizontal reduction over the partials: sum/min/max. */\n"
        "    unsigned psum = 0U;\n"
        "    unsigned pmin = ~0U;\n"
        "    unsigned pmax = 0U;\n"
        "    for (size_t r = 0; r < rows; ++r) {\n"
        "        unsigned v = partials[r];\n"
        "        psum += v;\n"
        "        if (v < pmin) pmin = v;\n"
        "        if (v > pmax) pmax = v;\n"
        "    }\n"
        "    unsigned packed = (pmax & 0xFFU) | ((pmin & 0xFFU) << 8U)\n"
        "                    | ((psum & 0xFFFFU) << 16U);\n"
        "    free(partials);\n"
        "    free(tile);\n"
        "    return (int)packed;\n"
        "}\n"
    )
    reasoning = (
        "f_%d performs a two-level SIMD tree reduction over a malloc'd tile of %d SIMD rows of %d lanes "
        "each. Every lane is filled by a modular map bounded in [0, %d), so per SEI CERT INT30-C/INT32-C no "
        "lane can overflow. Pass one horizontally reduces each row to an anchored sum/max partial floored "
        "into [0, %d); the maximum anchor prevents modular cancellation from erasing seed dependence. The "
        "partials are stored in a heap buffer; pass two horizontally reduces them into a "
        "final sum/min/max packed into one scalar (bits 0-7 max, 8-15 min, 16-31 sum). Each partial is < %d "
        "and there are at most %d rows, so the partial sum is at most %d*(%d-1) = %d fitting the 16-bit "
        "field, and min/max each fit 8 bits (ISO C11 6.5.6/6.5.8). Both heap buffers are freed on every "
        "path including the OOM path per SEI CERT MEM31-C (no leak). Distinct seeds yield distinct tiles "
        "and partials, so the testbench discriminates against any constant-return stub." %
        (idx, rows, lanes, mod, mod, mod, rows, rows, mod, rows * (mod - 1))
    )
    instruction = (
        "Implement int %s(int seed): allocate a tile of %d SIMD rows of %d lanes (lane (r,i) = "
        "((seed%%%d)+(r*%d+i)*%d+%d)%%%d), horizontally reduce each row to (lane sum + lane max) mod %d into a heap "
        "partials buffer, then horizontally reduce the partials to a sum/min/max packed into one int. "
        "Free all heap memory." %
        (fn, rows, lanes, mod, lanes, mul, add, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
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


def gen_topic_78_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning every reduction branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_78(seed, idx, complexity),
            discriminates_because=f"horizontal-reduction-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_78.gen_tests = gen_topic_78_tests


def gen_topic_78_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one and packed-result narrowing negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_78(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_78(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "type_unsafe_cast": lambda code: (
                    _narrow_topic_78_packed_result(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "type_unsafe_cast": lambda seed: (
                    _oracle_topic_78_narrow_packed_result(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "type_unsafe_cast"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_78.gen_negatives = gen_topic_78_negatives
