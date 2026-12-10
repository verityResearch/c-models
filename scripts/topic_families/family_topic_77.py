"""SIMD & Vectorization family: restrict-qualified pointers and auto-vectorization
hints, COMPLEXITY-TIERED into four structurally distinct skeletons (complexity
0..3, clamped internally).

The unifying topic device: every tier builds its working data INTERNALLY from a
single `int seed` via a bounded floored-modular map (so the entry function takes
no caller-supplied pointer the F6 audit could force into overflow), then does its
real work through `restrict`-qualified pointer parameters on helper functions --
the exact shape a vectorizing compiler lifts into SIMD lanes, because `restrict`
(ISO C11 6.7.3.1) proves the buffers do not alias so the loop body can be
reordered/prefetched/widened with no runtime overlap checks.

  Level 0 -- baseline restrict fused-map: fill one bounded source buffer from
    the seed, then a helper maps it into a distinct destination buffer through
    two restrict-qualified pointers while computing the modular sum -- one
    helper + the entry point, one forward vectorizable pass.

  Level 1 -- + a pre-processing restrict filter pass: a FIRST restrict helper
    copies only the elements passing a predicate into a compacted buffer (a
    classic gather/compaction the compiler can mask-vectorize), then the level-0
    fused-map helper reduces the survivors. Two restrict helpers, two passes.

  Level 2 -- TWO restrict buffers fused into a second computed quantity: build two
    non-aliasing bounded buffers, run a restrict-qualified element-wise fuse
    (a[i],b[i]) -> folded combination into a third buffer, then fold a SECOND
    statistic (a strided running max over that buffer) into the result. A richer
    data shape (dual inputs + an extra reduction) than level 1.

  Level 3 -- heap-allocated restrict double-buffer + a two-pass stencil: malloc a
    bounded buffer, run a restrict-qualified neighbour-averaging stencil into a
    second malloc'd buffer (the canonical restrict win -- src/dst proven distinct
    so no spill/reload), then a second restrict reduction over the stencil output.
    The most elaborate: heap, a double buffer, a stencil, and an explicit free of
    both buffers on every path.

Every level is self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), the entry function is exactly f_{idx}(int seed) returning a scalar int,
discriminates (>=4 asserts, >=2 distinct expected from a Python oracle that
EXACTLY mirrors the C bit-for-bit, including floored modulo), is F6-overflow-safe
(every element bounded in [0, mod) with mod < ~64, fixed small counts, the only
multiplies are by compile-time constants <= a small bound so every product stays
far under INT_MAX, and every accumulation is folded modulo `mod` so it can never
overflow regardless of seed magnitude), cites ISO C11 6.7.3.1 / SEI CERT
INT30-C/INT32-C/MEM31-C, and frees every malloc (no ASan leak).
"""

from functools import lru_cache

_TOPIC = "SIMD & Vectorization: restrict-qualified pointers and auto-vectorization hints"


def family_topic_77(idx, complexity=0):
    """Return a verified strict-C quadruplet for the SIMD/restrict family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every emitted body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        skeletons, progressively more elaborate.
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
# Shared oracle helpers -- mirror the C bit-for-bit.                           #
# --------------------------------------------------------------------------- #
def _bounded(seed, i, mul, add, mod):
    """Floored (non-negative) modulo so the Python oracle matches C's truncated
    `%` for ANY seed sign (the F6 audit forces large/edge seeds). Value in
    [0, mod)."""
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


def _topic_77_observation(seed, idx):
    """Return all level outputs and their load-bearing predicate outcomes."""
    mod = 32 + idx % 24
    cw = 1 + idx % 3
    mul = 1 + idx % 6
    add = idx % 7

    n0 = 6 + idx % 5
    src0 = [_bounded(seed, i, mul, add, mod) for i in range(n0)]
    acc0 = 0
    reduce0 = set()
    for i, value in enumerate(src0):
        term = (value * cw + i) % mod
        reduce0.add(acc0 + term >= mod)
        acc0 = (acc0 + term) % mod

    n1 = 7 + idx % 5
    keep_mod = 2 + idx % 3
    src1 = [_bounded(seed, i, mul, add, mod) for i in range(n1)]
    keep_states = {value % keep_mod != 0 for value in src1}
    kept = [value for value in src1 if value % keep_mod != 0]
    acc1 = 0
    for i, value in enumerate(kept):
        acc1 = (acc1 + (value * cw + i) % mod) % mod

    n2 = 6 + idx % 4
    mul_b = 1 + idx % 5
    add_b = idx % 11
    a = [_bounded(seed, i, mul, add, mod) for i in range(n2)]
    b = [_bounded(seed, i, mul_b, add_b, mod) for i in range(n2)]
    fused = [(a[i] * cw + b[i]) % mod for i in range(n2)]
    total2 = sum(fused) % mod
    maximum = 0
    max_states = set()
    for value in fused[::2]:
        update = value > maximum
        max_states.add(update)
        if update:
            maximum = value
    out2 = (total2 + maximum) % mod

    n3 = 8 + idx % 5
    src3 = [_bounded(seed, i, mul, add, mod) for i in range(n3)]
    stencil = []
    for i, value in enumerate(src3):
        lo = src3[i - 1] if i > 0 else value
        hi = src3[i + 1] if i + 1 < n3 else value
        stencil.append((lo + value + hi) // 3 % mod)
    acc3 = 0
    reduce3 = set()
    for i, value in enumerate(stencil):
        term = value if i % 2 == 0 else value * cw % mod
        reduce3.add(acc3 + term >= mod)
        acc3 = (acc3 + term) % mod
    return (acc0, acc1, out2, acc3), (
        reduce0, keep_states, max_states, reduce3,
    )


def _oracle_topic_77(seed, idx, complexity=0):
    """Mirror the selected restrict-vectorization level exactly."""
    level = max(0, min(int(complexity), 3))
    return _topic_77_observation(seed, idx)[0][level]


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark INT_MAX, whose raw lane-offset addition overflows."""
    if seed == 2147483647:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_77(seed, idx, complexity)


def _remove_topic_77_seed_normalization(source, idx, complexity):
    """Use the raw signed seed in each tier-local lane builder."""
    normalized = "restrict_norm_%d(seed)" % idx
    count = source.count(normalized)
    expected = 2 if max(0, min(int(complexity), 3)) == 2 else 1
    if count != expected:
        raise ValueError(
            "topic-77 signed-overflow hook requires exactly %d seed "
            "normalization%s" % (expected, "s" if expected != 1 else "")
        )
    return source.replace(normalized, "seed")


def _topic_77_branch_states(seed, idx):
    """Return level reduction, compaction, max, and stencil-reduction states."""
    return _topic_77_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every level branch."""
    candidates = (-2147483648, 2147483647, *range(100))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_77_observation(seed, idx)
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


def _emit_math_helpers(idx, mod):
    """Emit MIN-safe normalization and bounded unsigned modular reduction."""
    return (
        "#define RESTRICT_MOD_%d %dU\n\n" % (idx, mod) +
        "static unsigned restrict_reduce_%d(unsigned value) {\n" % idx +
        "    while (value >= RESTRICT_MOD_%d) {\n" % idx +
        "        value -= RESTRICT_MOD_%d;\n" % idx +
        "    }\n"
        "    return value;\n"
        "}\n\n"
        "static unsigned restrict_reduce_full_%d(unsigned value) {\n" % idx +
        "    unsigned rem = 0U;\n"
        "    unsigned mask = ~0U;\n"
        "    mask -= mask >> 1U;\n"
        "    while (mask != 0U) {\n"
        "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        "        rem = (rem << 1U) | top;\n"
        "        if (rem >= RESTRICT_MOD_%d) {\n" % idx +
        "            rem -= RESTRICT_MOD_%d;\n" % idx +
        "        }\n"
        "        mask >>= 1U;\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        "static int restrict_norm_%d(int value) {\n" % idx +
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) {\n"
        "        magnitude = 0U - magnitude;\n"
        "    }\n"
        "    unsigned rem = restrict_reduce_full_%d(magnitude);\n" % idx +
        "    if (value < 0 && rem != 0U) {\n"
        "        rem = RESTRICT_MOD_%d - rem;\n" % idx +
        "    }\n"
        "    return (int)rem;\n"
        "}\n\n"
    )


def _emit_fill(buf, n, mul, add, idx, indent="    "):
    """C snippet: fill buf[0..n) with the bounded modular map of ``seed``.

    The signed cursor is initialized from a normalized seed plus a positive,
    bounded lane offset. Removing only that normalization therefore restores
    the natural raw-seed overflow surface required by D-20260808-19."""
    local = buf.replace("->", "_").replace("[", "_").replace("]", "_")
    return (
        "%sint s_%s = restrict_norm_%d(seed);\n" % (indent, local, idx) +
        "%sint lane_%s = s_%s + %d + %d;\n" %
        (indent, local, local, mul, add) +
        "%sfor (size_t i = 0; i < %d; ++i) {\n" % (indent, n) +
        "%s    int current_%s = lane_%s - %d;\n" %
        (indent, local, local, mul) +
        "%s    %s[i] = restrict_norm_%d(current_%s);\n" %
        (indent, buf, idx, local) +
        "%s    lane_%s += %d;\n" % (indent, local, mul) +
        "%s}\n" % indent
    )


def _pack(idx, fn, code, reasoning, instruction, seeds, exps, topic_suffix):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e)
                        for s, e in zip(seeds, exps))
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


# --------------------------------------------------------------------------- #
# Level 0 -- baseline restrict fused-map: one buffer, one restrict reduction.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n = 6 + (idx % 5)            # 6..10
    mul = 1 + (idx % 6)         # 1..6
    add = idx % 7               # 0..6
    mod = 32 + (idx % 24)       # 32..55
    cw = 1 + (idx % 3)          # affine weight 1..3 (compile-time constant)

    def fused_sum(buf):
        # acc folded modulo `mod` each step so it never grows past mod.
        acc = 0
        for i in range(len(buf)):
            acc = (acc + (buf[i] * cw + i) % mod) % mod
        return acc

    def ref(seed):
        buf = [_bounded(seed, i, mul, add, mod) for i in range(n)]
        return fused_sum(buf)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_77(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* restrict fused map: dst and src are proven distinct, so the unit-stride\n"
        "   load/map/store body is freely vectorizable (ISO C11 6.7.3.1). Each term is\n"
        "   folded mod %d so acc stays in [0, %d) -- no overflow for any input. */\n" % (mod, mod) +
        "static int fused_sum_%d(const int *restrict src, int *restrict dst,\n" % idx +
        "                       size_t n) {\n"
        "    unsigned acc = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned term = (unsigned)src[i] * %dU + (unsigned)i;\n" % cw +
        "        term = restrict_reduce_%d(term);\n" % idx +
        "        dst[i] = (int)term;\n"
        "        acc = restrict_reduce_%d(acc + term);\n" % idx +
        "    }\n"
        "    return (int)acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int buf[%d];\n" % n +
        "    int mapped[%d];\n" % n +
        _emit_fill("buf", n, mul, add, idx) +
        "    return fused_sum_%d(buf, mapped, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        ""
        "f_%d fills a fixed buffer of %d ints from the seed via a bounded modular map "
        "(each element in [0, %d)), then reduces it through fused_sum, a helper taking a "
        "`const int *restrict` source and an `int *restrict` destination. The restrict "
        "qualifiers (ISO C11 6.7.3.1) bind the buffers as distinct, so the compiler may "
        "auto-vectorize the unit-stride load/map/store loop without an overlap check. "
        "Overflow safety (SEI CERT INT30-C/INT32-C): src[i] < %d, the affine map "
        "src[i]*%d + i has both operands and the constant small (product < %d), and the "
        "accumulator is folded modulo %d at every step so acc never leaves [0, %d) -- no "
        "signed-integer overflow can occur for ANY seed, since the floored modular map bounds "
        "every element independently of seed magnitude."
        "" % (idx, n, mod, mod, cw, mod * cw + n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): fill a buffer of %d ints with "
        "((seed%%%d)+i*%d+%d)%%%d, then map it into a distinct destination through "
        "restrict-qualified source/destination pointers and return the sum modulo %d "
        "of (value*%d + index) modulo %d." %
        (fn, n, mod, mul, add, mod, mod, cw, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "baseline restrict fused-map reduction")


# --------------------------------------------------------------------------- #
# Level 1 -- + a restrict filter/compaction pre-pass before the reduction.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n = 7 + (idx % 5)            # 7..11
    mul = 1 + (idx % 6)
    add = idx % 7
    mod = 32 + (idx % 24)
    cw = 1 + (idx % 3)
    keep_mod = 2 + (idx % 3)    # keep elements with value % keep_mod != 0

    def fused_sum(buf):
        acc = 0
        for i in range(len(buf)):
            acc = (acc + (buf[i] * cw + i) % mod) % mod
        return acc

    def ref(seed):
        buf = [_bounded(seed, i, mul, add, mod) for i in range(n)]
        kept = [v for v in buf if v % keep_mod != 0]
        return fused_sum(kept)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_77(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Pre-pass: restrict gather/compaction. dst and src are proven distinct,\n"
        "   so the compiler can mask-vectorize the predicated copy (ISO C11 6.7.3.1). */\n"
        "static size_t compact_%d(const int *restrict src, size_t n,\n" % idx +
        "                         int *restrict dst) {\n"
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% %d != 0) { dst[w] = src[i]; ++w; }\n" % keep_mod +
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* Reduction over the compacted survivors (acc folded mod %d). */\n" % mod +
        "static int fused_sum_%d(const int *restrict src, size_t n) {\n" % idx +
        "    unsigned acc = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned term = (unsigned)src[i] * %dU + (unsigned)i;\n" % cw +
        "        term = restrict_reduce_%d(term);\n" % idx +
        "        acc = restrict_reduce_%d(acc + term);\n" % idx +
        "    }\n"
        "    return (int)acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int buf[%d];\n" % n +
        "    int kept[%d];\n" % n +
        _emit_fill("buf", n, mul, add, idx) +
        "    size_t k = compact_%d(buf, %d, kept);\n" % (idx, n) +
        "    return fused_sum_%d(kept, k);\n" % idx +
        "}\n"
    )

    reasoning = (
        ""
        "f_%d builds a bounded buffer of %d ints (each in [0, %d)) from the seed, then runs a "
        "two-stage restrict pipeline. Stage 1 -- compact -- copies only elements with value %% "
        "%d != 0 from `const int *restrict src` into `int *restrict dst`; because the two "
        "pointers are restrict-qualified the compiler knows they cannot alias and may "
        "mask-vectorize the predicated gather (ISO C11 6.7.3.1). Stage 2 reduces the survivors "
        "through the same restrict fused-map. Overflow safety (SEI CERT INT30-C/INT32-C): every "
        "element is bounded in [0, %d) by a floored modular map, the only multiply is by the "
        "compile-time constant %d (product < %d), and the accumulator is folded modulo %d each "
        "step, so no signed-integer overflow can occur for any seed magnitude. The compacted "
        "buffer is the same size as the source so the write index never exceeds bounds."
        "" % (idx, n, mod, keep_mod, mod, cw, mod * cw + n, mod)
    )
    instruction = (
        "Implement int %s(int seed): fill a buffer of %d ints with "
        "((seed%%%d)+i*%d+%d)%%%d, compact (via a restrict gather) only the elements whose "
        "value mod %d is nonzero, then via a `const int *restrict` helper return the sum modulo "
        "%d of the per-element affine map (value*%d + index) modulo %d over the survivors." %
        (fn, n, mod, mul, add, mod, keep_mod, mod, cw, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "restrict filter pre-pass + fused-map reduction")


# --------------------------------------------------------------------------- #
# Level 2 -- two restrict buffers fused + a second strided statistic.          #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    na = 6 + (idx % 4)          # 6..9
    mul_a = 1 + (idx % 6)
    add_a = idx % 7
    mul_b = 1 + (idx % 5)
    add_b = idx % 11
    mod = 32 + (idx % 24)
    cw = 1 + (idx % 3)

    def ref(seed):
        a = [_bounded(seed, i, mul_a, add_a, mod) for i in range(na)]
        b = [_bounded(seed, i, mul_b, add_b, mod) for i in range(na)]
        # element-wise restrict fuse into c (folded mod `mod`)
        c = [(a[i] * cw + b[i]) % mod for i in range(na)]
        # quantity 1: modular sum over c
        s = 0
        for v in c:
            s = (s + v) % mod
        # quantity 2: strided running max over c (even indices), in [0, mod)
        mx = 0
        for i in range(0, len(c), 2):
            if c[i] > mx:
                mx = c[i]
        # fold both into the result, kept in [0, mod)
        return (s + mx) % mod

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_77(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Element-wise fuse of two NON-ALIASING buffers (a, b restrict) into c\n"
        "   (also restrict). Three restrict pointers proven mutually distinct ->\n"
        "   the unit-stride combine is fully vectorizable (ISO C11 6.7.3.1). */\n"
        "static void fuse2_%d(const int *restrict a, const int *restrict b,\n" % idx +
        "                     int *restrict c, size_t n) {\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned fused = (unsigned)a[i] * %dU + (unsigned)b[i];\n" % cw +
        "        c[i] = (int)restrict_reduce_%d(fused);\n" % idx +
        "    }\n"
        "}\n\n"
        "/* Quantity 1: modular sum (acc folded mod %d). */\n" % mod +
        "static int modsum_%d(const int *restrict src, size_t n) {\n" % idx +
        "    unsigned acc = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = restrict_reduce_%d(acc + (unsigned)src[i]);\n" % idx +
        "    }\n"
        "    return (int)acc;\n"
        "}\n\n"
        "/* Quantity 2: strided running max over even positions ([0, %d)). */\n" % mod +
        "static int stride_max_%d(const int *restrict src, size_t n) {\n" % idx +
        "    int mx = 0;\n"
        "    for (size_t i = 0; i < n; i += 2) {\n"
        "        if (src[i] > mx) mx = src[i];\n"
        "    }\n"
        "    return mx;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int a[%d];\n" % na +
        "    int b[%d];\n" % na +
        "    int c[%d];\n" % na +
        _emit_fill("a", na, mul_a, add_a, idx) +
        _emit_fill("b", na, mul_b, add_b, idx) +
        "    fuse2_%d(a, b, c, %d);\n" % (idx, na) +
        "    int s = modsum_%d(c, %d);\n" % (idx, na) +
        "    int mx = stride_max_%d(c, %d);\n" % (idx, na) +
        "    return (int)restrict_reduce_%d((unsigned)s + (unsigned)mx);\n" % idx +
        "}\n"
    )

    reasoning = (
        ""
        "f_%d builds TWO non-aliasing bounded buffers a and b (each element in [0, %d)) from the "
        "seed, then fuse2 combines them element-wise into a third buffer c through three "
        "`restrict`-qualified pointers; because all three are restrict-qualified the compiler "
        "knows they are mutually non-overlapping and can vectorize the unit-stride combine with "
        "no runtime alias checks (ISO C11 6.7.3.1). Two quantities are then folded into the "
        "result: modsum (a modular reduction over c) and stride_max (a running max over c's even "
        "positions). Overflow safety (SEI CERT INT30-C/INT32-C): every element of a, b, c is "
        "bounded in [0, %d); the single multiply is by the compile-time constant %d so a[i]*%d + "
        "b[i] < %d before the `%% %d` fold; the sum is folded modulo %d each step and the max is "
        "an element so both quantities stay in [0, %d); their sum is folded once more, so no "
        "signed-integer overflow can occur for any seed magnitude."
        "" % (idx, mod, mod, cw, cw, mod * cw + mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build two buffers a,b of %d ints each from the seed, fuse "
        "them element-wise via restrict pointers into c[i] = (a[i]*%d + b[i])%%%d, then return "
        "(modular sum of c + the running max over c's even positions) modulo %d." %
        (fn, na, cw, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "dual restrict fuse + second strided statistic")


# --------------------------------------------------------------------------- #
# Level 3 -- heap double-buffer + restrict stencil + second restrict reduce.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 8 + (idx % 5)           # 8..12
    mul = 1 + (idx % 6)
    add = idx % 7
    mod = 32 + (idx % 24)
    cw = 1 + (idx % 3)

    def stencil(src):
        # dst[i] = (src[i-1] + src[i] + src[i+1]) / 3, clamped edges; in [0, mod)
        m = len(src)
        dst = []
        for i in range(m):
            lo = src[i - 1] if i > 0 else src[i]
            hi = src[i + 1] if i + 1 < m else src[i]
            dst.append(((lo + src[i] + hi) // 3) % mod)
        return dst

    def reduce_alt(dst):
        # acc folded mod `mod`: add at even i, "rotate" (value*cw % mod) at odd i.
        acc = 0
        for i in range(len(dst)):
            if i % 2 == 0:
                acc = (acc + dst[i]) % mod
            else:
                acc = (acc + (dst[i] * cw) % mod) % mod
        return acc

    def ref(seed):
        src = [_bounded(seed, i, mul, add, mod) for i in range(n)]
        dst = stencil(src)
        return reduce_alt(dst)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_77(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n" +
        _emit_math_helpers(idx, mod) +
        "/* Neighbour-averaging stencil: src and dst are distinct heap buffers,\n"
        "   restrict-qualified so the compiler need not reload src after a dst\n"
        "   store -- the canonical auto-vectorization win (ISO C11 6.7.3.1).\n"
        "   Each output is an average of three [0, %d) values, so dst[i] in [0, %d). */\n" % (mod, mod) +
        "static void stencil_%d(const int *restrict src, int *restrict dst,\n" % idx +
        "                       size_t n) {\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned lo = (unsigned)((i > 0) ? src[i - 1] : src[i]);\n"
        "        unsigned hi = (unsigned)((i + 1 < n) ? src[i + 1] : src[i]);\n"
        "        unsigned total = lo + (unsigned)src[i] + hi;\n"
        "        dst[i] = (int)(total / 3U);\n"
        "    }\n"
        "}\n\n"
        "/* Second restrict reduction: alternate add / constant-scaled add, all\n"
        "   folded mod %d so acc stays in [0, %d). */\n" % (mod, mod) +
        "static int reduce_alt_%d(const int *restrict src, size_t n) {\n" % idx +
        "    unsigned acc = 0U;\n"
        "    for (size_t i = 0; i < n; i += 2) {\n"
        "        acc = restrict_reduce_%d(acc + (unsigned)src[i]);\n" % idx +
        "    }\n"
        "    for (size_t i = 1; i < n; i += 2) {\n"
        "        unsigned term = (unsigned)src[i] * %dU;\n" % cw +
        "        acc = restrict_reduce_%d(acc + term);\n" % idx +
        "    }\n"
        "    return (int)acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *src = malloc(n * sizeof *src);\n"
        "    if (src == NULL) return -1;\n"
        "    int *dst = malloc(n * sizeof *dst);\n"
        "    if (dst == NULL) { free(src); return -1; }\n"
        + _emit_fill("src", n, mul, add, idx) +
        "    stencil_%d(src, dst, n);\n" % idx +
        "    int result = reduce_alt_%d(dst, n);\n" % idx +
        "    free(dst);\n"
        "    free(src);\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        ""
        "f_%d malloc's a bounded source buffer of %d ints (each in [0, %d)) from the seed and a "
        "second heap buffer, then runs a neighbour-averaging stencil through `const int "
        "*restrict src` and `int *restrict dst`. Because src and dst are restrict-qualified the "
        "compiler is guaranteed they do not overlap, so it need not reload src after writing dst "
        "-- the canonical case where restrict unlocks SIMD auto-vectorization of a stencil (ISO "
        "C11 6.7.3.1). A second restrict reduction (reduce_alt) then folds the stencil output "
        "into a scalar. Overflow safety (SEI CERT INT30-C/INT32-C): every source element is in "
        "[0, %d); each stencil output averages three such values (sum < %d, well under INT_MAX) "
        "then takes `%% %d`, so dst[i] in [0, %d); the reduction's only multiply is by the "
        "compile-time constant %d (product < %d) and acc is folded modulo %d at every step, so "
        "no signed-integer overflow can occur for any seed magnitude. Both malloc'd buffers are "
        "freed on every path, including the OOM path, per SEI CERT MEM31-C (no leak)."
        "" % (idx, n, mod, mod, 3 * mod, mod, mod, cw, mod * cw, mod)
    )
    instruction = (
        "Implement int %s(int seed): malloc a buffer of %d ints filled with "
        "((seed%%%d)+i*%d+%d)%%%d, run a 3-tap neighbour-averaging stencil (clamped edges) "
        "through restrict src/dst pointers into a second malloc'd buffer, then return a second "
        "restrict reduction that folds even positions by addition and odd positions by addition "
        "of (value*%d), all modulo %d; free both buffers." %
        (fn, n, mod, mul, add, mod, cw, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "heap restrict stencil double-buffer + second reduction")


def gen_topic_77_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning every restrict-pipeline branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_77(seed, idx, complexity),
            discriminates_because=f"restrict-vector-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_77.gen_tests = gen_topic_77_tests


def gen_topic_77_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one and raw-seed overflow negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_77(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_77(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": lambda code: (
                    _remove_topic_77_seed_normalization(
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


family_topic_77.gen_negatives = gen_topic_77_negatives
