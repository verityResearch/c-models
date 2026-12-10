"""Topic family: signed overflow (INT32-C) vs well-defined unsigned wraparound.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped). Every tier stays squarely ON-TOPIC: all arithmetic
that could overflow a signed int is performed in `uint32_t`, where ISO C11
6.2.5p9 guarantees modulo-2^32 wraparound, instead of on a signed type where
SEI CERT INT32-C says overflow is undefined behavior. Signed inputs are
reduced by bounded signed floored modulo before conversion to `uint32_t`, and
every result is folded into [0, 2^31) before conversion to the `long` return.

  complexity 0 -- compact multi-step routine: build a small uint32 array from the
    seed (each element mapped into [0, mod)), then compute a polynomial rolling
    hash (acc = acc * MULT + elem, all in uint32 wraparound), and fold to a
    non-negative int32. One helper + the entry point; single forward pass.

  complexity 1 -- tier 0 + a filter/transform PRE-pass: first map the raw array
    through a transform (keep only elements passing a predicate, doubling them in
    unsigned), compacting into a second buffer, THEN run the polynomial hash over
    the survivors. Adds a distinct filter stage and a second helper.

  complexity 2 -- richer data structure + a SECOND computed quantity: parse the
    seed into a `struct Cell {uint32_t val; uint32_t run;}` array where `run` is a
    per-element unsigned checksum (a folded running XOR/multiply), then fold BOTH
    the hash of `val` and the accumulated `run` into the scalar result. Two
    quantities computed and combined.

  complexity 3 -- heap/linked-list variant + two passes: parse the seed into one
    malloc'd `struct Node` arena linked as a singly-linked list, traverse once to
    build an unsigned rolling hash, then a SECOND (recursive) traversal mixes in a
    position-weighted unsigned term; the arena is freed on the normal path.

Every level is self-complete warning-clean ISO C11, returns a scalar long from
f_{idx}(int seed), discriminates on seed (>=4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C bit-for-bit in uint32),
is F6-overflow-safe (every signed op is replaced by uint32 wraparound or bounded
into [0, mod) with mod < 256, and the final value is provably < 2^31), and frees
every malloc.
"""

from functools import lru_cache


_TOPIC = ("Type System & Integer Semantics: Signed overflow (INT32-C) vs "
          "well-defined unsigned wraparound")

def family_topic_80(idx, complexity=0):
    """Return a verified strict-C quadruplet for the signed/unsigned-overflow family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 5 + (idx % 4)            # 5..8 elements
    mod = 100 + (idx % 120)      # 100..219  (< 256: each element fits 3 decimal digits)
    mul = 1 + (idx % 7)         # 1..7  (compile-time constant; applied to int (size_t)i)
    add = idx % 13              # 0..12
    hmul = 31 + (idx % 6)       # 31..36  unsigned polynomial multiplier

    if complexity == 0:
        return _level0(idx, fn, n, mod, mul, add, hmul)
    if complexity == 1:
        return _level1(idx, fn, n, mod, mul, add, hmul)
    if complexity == 2:
        return _level2(idx, fn, n, mod, mul, add, hmul)
    return _level3(idx, fn, n, mod, mul, add, hmul)


# --------------------------------------------------------------------------- #
# Shared helpers (oracle + C snippets).                                        #
# --------------------------------------------------------------------------- #

_U32 = 0xFFFFFFFF
_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _elem(seed, i, mod, mul, add):
    """One element value, bounded in [0, mod). Floored modulo so the Python
    oracle matches C's truncated `%` for ANY seed sign (including negatives)."""
    s = ((seed % mod) + mod) % mod          # floored: identical on both sides
    return (s + i * mul + add) % mod         # in [0, mod), mod < 256


def _topic_80_params(idx):
    """Return the bounded element and hash geometry shared by every level."""
    return 5 + idx % 4, 100 + idx % 120, 1 + idx % 7, idx % 13, 31 + idx % 6


def _topic_80_observation(seed, idx):
    """Return all level outputs and their unsigned branch observations."""
    n, mod, mul, add, hmul = _topic_80_params(idx)
    elems = [_elem(seed, i, mod, mul, add) for i in range(n)]
    acc0 = 0
    wrap0 = set()
    for value in elems:
        wrap0.add(acc0 * hmul + value > _U32)
        acc0 = (acc0 * hmul + value) & _U32
    out0 = _fold_to_int31(acc0)

    keep_states = {value % 2 == 0 for value in elems}
    acc1 = 0
    for value in elems:
        if value % 2 == 0:
            acc1 = (acc1 * hmul + value * 2) & _U32
    out1 = _fold_to_int31(acc1)

    checksum = 0
    cells = []
    checksum_change = set()
    for i, value in enumerate(elems):
        before = checksum
        checksum ^= value + i
        checksum_change.add(checksum != before)
        cells.append((value, checksum))
    hacc = 0
    for value, _ in cells:
        hacc = (hacc * hmul + value) & _U32
    sacc = sum(run for _, run in cells) & _U32
    out2 = _fold_to_int31(hacc ^ sacc)

    reversed_elems = list(reversed(elems))
    hacc3 = 0
    wrap3 = set()
    for value in reversed_elems:
        wrap3.add(hacc3 * hmul + value > _U32)
        hacc3 = (hacc3 * hmul + value) & _U32
    wacc = sum(value * (pos + 1) for pos, value in enumerate(reversed_elems)) & _U32
    out3 = _fold_to_int31(hacc3 ^ wacc)
    return (out0, out1, out2, out3), (wrap0, keep_states, checksum_change, wrap3)


def _oracle_topic_80(seed, idx, complexity=0):
    """Mirror the selected signed/unsigned-overflow level exactly."""
    level = max(0, min(int(complexity), 3))
    return _topic_80_observation(seed, idx)[0][level]


def _signed_overflow_witness_oracle(seed, idx, complexity=0):
    """Mark only the signed-scale magnitude defect at ``INT_MIN``."""
    if seed == -2147483648:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_80(seed, idx, complexity)


def _replace_topic_80_unsigned_magnitude_with_signed_scale(source):
    """Replace one total unsigned magnitude with a naïve signed scale."""
    safe_magnitude = "        magnitude = 0u - magnitude;\n"
    if source.count(safe_magnitude) != 1:
        raise ValueError(
            "topic-80 signed-overflow hook requires one unsigned magnitude")
    return source.replace(
        safe_magnitude,
        "        magnitude = (uint32_t)(value * (value < 0 ? -1 : 1));\n",
        1,
    )


def _topic_80_branch_states(seed, idx):
    """Return hash-wrap, keep, checksum-change, and list-wrap states."""
    return _topic_80_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Choose eight signed-boundary witnesses covering all reachable states."""
    candidates = (-2147483648, 2147483647, *range(100))
    observations = [_topic_80_observation(seed, idx) for seed in candidates]
    targets = [set() for _ in range(4)]
    for _, branches in observations:
        for level, states in enumerate(branches):
            targets[level].update(states)
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed, (outputs, branches) in zip(candidates, observations):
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
        if branch_sets == targets and all(len(outputs) >= 2 for outputs in output_sets):
            break
    assert branch_sets == targets
    assert all(len(outputs) >= 2 for outputs in output_sets)
    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    assert len(chosen) == 8
    return tuple(chosen)


def _emit_math_helpers(idx, mod):
    """Emit an INT_MIN-safe floored reducer without division or remainder."""
    return (
        "#define HASH_ELEM_MOD_%d %du\n\n" % (idx, mod)
        + "static uint32_t reduce_seed_%d(uint32_t value) {\n" % idx
        + "    uint32_t rem = 0u;\n"
        + "    uint32_t mask = UINT32_MAX;\n"
        + "    mask -= mask >> 1u;\n"
        + "    while (mask != 0u) {\n"
        + "        uint32_t top = (value & mask) != 0u ? 1u : 0u;\n"
        + "        rem = (rem << 1u) | top;\n"
        + "        if (rem >= HASH_ELEM_MOD_%d) {\n" % idx
        + "            rem -= HASH_ELEM_MOD_%d;\n" % idx
        + "        }\n"
        + "        mask >>= 1u;\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + "static uint32_t norm_seed_%d(int value) {\n" % idx
        + "    uint32_t magnitude = (uint32_t)value;\n"
        + "    if (value < 0) {\n"
        + "        magnitude = 0u - magnitude;\n"
        + "    }\n"
        + "    uint32_t rem = reduce_seed_%d(magnitude);\n" % idx
        + "    if (value < 0 && rem != 0u) {\n"
        + "        rem = HASH_ELEM_MOD_%d - rem;\n" % idx
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
    )


def _emit_elem_state(idx, add):
    """Initialize the bounded element cursor once for the enclosing loop."""
    return (
        "    uint32_t elem_cursor = norm_seed_%d(seed);\n" % idx
        + "    elem_cursor += %du;\n" % add
        + "    if (elem_cursor >= HASH_ELEM_MOD_%d) {\n" % idx
        + "        elem_cursor -= HASH_ELEM_MOD_%d;\n" % idx
        + "    }\n"
    )


def _emit_elem(idx, mul):
    """Consume one bounded element and advance without a product or remainder."""
    return (
        "        uint32_t e = elem_cursor;\n"
        + "        elem_cursor += %du;\n" % mul
        + "        if (elem_cursor >= HASH_ELEM_MOD_%d) {\n" % idx
        + "            elem_cursor -= HASH_ELEM_MOD_%d;\n" % idx
        + "        }\n"
    )


def _quad(fn, seeds, exps, code, reasoning, instruction):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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


def _fold_to_int31(acc):
    """Mirror the C fold of a uint32 hash into [0, 2^31): mask off the sign bit."""
    return acc & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# Level 0 -- build array + polynomial rolling hash in uint32 wraparound.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mod, mul, add, hmul):
    def ref(seed):
        acc = 0
        for i in range(n):
            e = _elem(seed, i, mod, mul, add)
            acc = (acc * hmul + e) & _U32      # unsigned wraparound
        return _fold_to_int31(acc)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_80(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* Polynomial rolling hash of n seed-derived values, computed entirely in\n"
        " * uint32_t where C11 6.2.5p9 guarantees modulo-2^32 wraparound. Using a\n"
        " * signed accumulator here would risk INT32-C signed-overflow UB; unsigned\n"
        " * arithmetic is well defined for every input. */\n"
        "static uint32_t hash_%d(int seed, size_t n) {\n" % idx +
        "    uint32_t acc = 0;\n"
        + _emit_elem_state(idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(idx, mul) +
        "        acc = acc * %du + e;   /* well-defined unsigned wraparound */\n" % hmul +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    uint32_t h = hash_%d(seed, %d);\n" % (idx, n) +
        "    /* Fold into [0, 2^31): masking the sign bit makes the value provably\n"
        "     * representable in a signed 32-bit type, so the return cast is in-range. */\n"
        "    return (long)(h & 0x7FFFFFFFu);\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d seed-derived values, each mapped into [0, %d) by a floored "
        "modular map, and folds them with a polynomial rolling hash acc = acc*%d + e. "
        "Per SEI CERT INT32-C signed integer overflow is undefined behavior, so the "
        "accumulator is a uint32_t: ISO C11 6.2.5p9 guarantees unsigned arithmetic "
        "wraps modulo 2^32 with well-defined semantics, so neither the multiply nor "
        "the add can invoke UB for ANY input. The signed `seed` is reduced by a "
        "floored modulo (operands < %d, far below INT_MAX, so that signed step cannot "
        "overflow) and converted to uint32_t without changing its bounded value. The final "
        "hash is folded with & 0x7FFFFFFF into [0, 2^31), which is provably <= "
        "INT32_MAX, so the return value is always representable. Domain narrowing: "
        "every overflow-capable operation lives in uint32_t (modular, total), and the "
        "only signed arithmetic is bounded below 512. Distinct seeds yield distinct "
        "hashes, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, hmul, mod)
    )
    instruction = (
        "Implement long %s(int seed): derive %d values v_i = ((seed mod %d) + i*%d + %d) "
        "mod %d (floored), fold them with a uint32_t polynomial hash acc = acc*%d + v_i "
        "using well-defined unsigned wraparound (never signed overflow), and return the "
        "hash masked into [0, 2^31)." % (fn, n, mod, mul, add, mod, hmul)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


def gen_topic_80_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning reachable unsigned states."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_80(seed, idx, complexity),
            discriminates_because=f"unsigned-wrap-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_80.gen_tests = gen_topic_80_tests


def gen_topic_80_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and range-narrowing negatives for unsigned semantics."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_80(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_80(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": (
                    _replace_topic_80_unsigned_magnitude_with_signed_scale),
            },
            oracle_mutation_hooks={
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "type_unsafe_cast", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_80.gen_negatives = gen_topic_80_negatives


# --------------------------------------------------------------------------- #
# Level 1 -- filter/transform pre-pass, THEN the polynomial hash.             #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mod, mul, add, hmul):
    def ref(seed):
        # Pre-pass: keep elements with e % 2 == 0, doubled (unsigned, bounded).
        kept = []
        for i in range(n):
            e = _elem(seed, i, mod, mul, add)
            if e % 2 == 0:
                kept.append((e * 2) & _U32)
        acc = 0
        for v in kept:
            acc = (acc * hmul + v) & _U32
        return _fold_to_int31(acc)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_80(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* Pre-pass: keep even elements, doubling each in uint32_t. e < %d so e*2 <\n"
        " * 2^9 -- well within uint32_t -- and the operation is modular regardless. */\n" % mod +
        "static size_t prefilter_%d(int seed, size_t n, uint32_t *out) {\n" % idx +
        "    size_t w = 0;\n"
        + _emit_elem_state(idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(idx, mul) +
        "        if ((e & 1u) == 0u) { out[w++] = e << 1u; } /* unsigned, bounded */\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* Polynomial rolling hash over the survivors, in uint32_t wraparound. */\n"
        "static uint32_t hash_%d(const uint32_t *v, size_t n) {\n" % idx +
        "    uint32_t acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = acc * %du + v[i];   /* well-defined unsigned wraparound */\n" % hmul +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    uint32_t kept[%d];\n" % n +
        "    size_t c = prefilter_%d(seed, %d, kept);\n" % (idx, n) +
        "    uint32_t h = hash_%d(kept, c);\n" % idx +
        "    /* Fold into [0, 2^31): the masked value is representable as int32. */\n"
        "    return (long)(h & 0x7FFFFFFFu);\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a two-stage pipeline. Stage 1 (prefilter) derives %d values, each "
        "bounded in [0, %d) by a floored modular map, KEEPS only the even ones and "
        "doubles each in uint32_t (e < %d so e*2 < 512, and the op is modular anyway). "
        "Stage 2 folds the survivors with a polynomial rolling hash acc = acc*%d + v. "
        "Per SEI CERT INT32-C signed overflow is undefined behavior, so every "
        "overflow-capable op is done in uint32_t, where ISO C11 6.2.5p9 guarantees "
        "well-defined modulo-2^32 wraparound; the signed `seed` reduction is a floored "
        "modulo with operands < 512 (cannot overflow) converted to unsigned. The result "
        "is masked into [0, 2^31), provably <= INT32_MAX. The "
        "`kept` buffer is a fixed [%d] stack array sized for the worst case (all kept). "
        "Distinct seeds yield distinct hashes, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, mod, mod, hmul, n)
    )
    instruction = (
        "Implement long %s(int seed): derive %d values v_i = ((seed mod %d) + i*%d + %d) "
        "mod %d (floored); in a first pass keep the even ones doubled (unsigned), then "
        "fold the survivors with a uint32_t polynomial hash acc = acc*%d + v using "
        "well-defined unsigned wraparound, and return the hash masked into [0, 2^31)." %
        (fn, n, mod, mul, add, mod, hmul)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct array + a SECOND computed quantity, both folded in.        #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mod, mul, add, hmul):
    def ref(seed):
        # Build cells: val + a running unsigned checksum `run`.
        cells = []
        chk = 0
        for i in range(n):
            e = _elem(seed, i, mod, mul, add)
            chk = (chk ^ ((e + i) & _U32)) & _U32   # running XOR checksum
            cells.append((e, chk))
        # Quantity 1: polynomial hash of vals.
        hacc = 0
        for (val, _run) in cells:
            hacc = (hacc * hmul + val) & _U32
        # Quantity 2: sum of the per-cell checksums (unsigned wraparound).
        sacc = 0
        for (_val, run) in cells:
            sacc = (sacc + run) & _U32
        combined = (hacc ^ sacc) & _U32             # combine the two quantities
        return _fold_to_int31(combined)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_80(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "struct Cell_%d {\n" % idx +
        "    uint32_t val;   /* the seed-derived element */\n"
        "    uint32_t run;   /* a running unsigned checksum up to this cell */\n"
        "};\n\n"
        "/* Build the cell array: val in [0, %d), run = running XOR of (val+index). */\n" % mod +
        "static void build_cells_%d(int seed, size_t n, struct Cell_%d *cells) {\n" % (idx, idx) +
        "    uint32_t chk = 0;\n"
        + _emit_elem_state(idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem(idx, mul) +
        "        chk ^= (e + (uint32_t)i);   /* unsigned, well-defined */\n"
        "        cells[i].val = e;\n"
        "        cells[i].run = chk;\n"
        "    }\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Cell_%d cells[%d];\n" % (idx, n) +
        "    build_cells_%d(seed, %d, cells);\n" % (idx, n) +
        "    /* Quantity 1: polynomial hash of the values (uint32 wraparound). */\n"
        "    uint32_t hacc = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        hacc = hacc * %du + cells[i].val;\n" % hmul +
        "    }\n"
        "    /* Quantity 2: unsigned sum of the per-cell checksums. */\n"
        "    uint32_t sacc = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        sacc = sacc + cells[i].run;   /* modulo-2^32, no signed overflow */\n"
        "    }\n"
        "    /* Combine both quantities and fold into [0, 2^31). */\n"
        "    uint32_t combined = hacc ^ sacc;\n"
        "    return (long)(combined & 0x7FFFFFFFu);\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a `struct Cell` array carrying TWO quantities per element: the "
        "seed-derived `val` (in [0, %d) via a floored modular map) and `run`, a running "
        "unsigned XOR checksum of (val+index). It then computes two folded quantities -- "
        "a polynomial hash hacc = hacc*%d + val of the values, and an unsigned sum sacc "
        "of the per-cell checksums -- and combines them with hacc ^ sacc. Per SEI CERT "
        "INT32-C signed overflow is undefined behavior, so every accumulator is uint32_t, "
        "where ISO C11 6.2.5p9 guarantees well-defined modulo-2^32 wraparound; the XOR "
        "and sum are inherently total in unsigned. The signed `seed` reduction is a "
        "floored modulo with operands < 512 (cannot overflow), then converted to unsigned. "
        "The combined hash is masked into [0, 2^31), provably <= INT32_MAX. "
        "The cell array is a fixed [%d] stack buffer (no heap). Distinct seeds yield "
        "distinct combined values, so the testbench discriminates against any "
        "constant-return stub." % (idx, mod, hmul, n)
    )
    instruction = (
        "Implement long %s(int seed): build a struct-array of cells {val, run} where "
        "val = ((seed mod %d) + i*%d + %d) mod %d (floored) and run is a running XOR "
        "checksum of (val+i); compute a uint32_t polynomial hash of the vals and an "
        "unsigned sum of the runs (both modulo 2^32, never signed overflow), combine "
        "them with XOR, and return the result masked into [0, 2^31)." %
        (fn, mod, mul, add, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap/linked-list + two traversals (one recursive), all freed.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mod, mul, add, hmul):
    def ref(seed):
        # Build list by pushing onto head (reverses element order).
        vals = [_elem(seed, i, mod, mul, add) for i in range(n)]
        lst = []
        for v in vals:
            lst.insert(0, v)        # push front
        # Traversal 1: polynomial rolling hash over the list order.
        hacc = 0
        for v in lst:
            hacc = (hacc * hmul + v) & _U32
        # Traversal 2 (recursive in C): position-weighted unsigned mix.
        wacc = 0
        for pos, v in enumerate(lst):
            wacc = (wacc + (v * (pos + 1))) & _U32     # v < mod, pos < n: bounded
        combined = (hacc ^ wacc) & _U32
        return _fold_to_int31(combined)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_80(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "struct Node_%d {\n" % idx +
        "    uint32_t val;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Traversal 1: polynomial rolling hash over the list, uint32 wraparound. */\n"
        "static uint32_t list_hash_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    uint32_t acc = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        acc = acc * %du + cur->val;   /* well-defined unsigned wraparound */\n" % hmul +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): position-weighted unsigned mix.\n"
        " * val < %d and the 1-based position is bounded by the fixed node count, so\n"
        " * val*(pos) stays tiny; the accumulation is modular in uint32_t regardless. */\n" % mod +
        "static uint32_t weighted_%d(const struct Node_%d *head, uint32_t pos) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    uint32_t rest = weighted_%d(head->next, pos + 1u);\n" % idx +
        "    return head->val * pos + rest;   /* uint32 modular */\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Node_%d *nodes = malloc((size_t)%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) return -1L;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        _emit_elem_state(idx, add) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _emit_elem(idx, mul) +
        "        nodes[i].val = e;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    uint32_t hacc = list_hash_%d(head);\n" % idx +
        "    uint32_t wacc = weighted_%d(head, 1u);\n" % idx +
        "    free(nodes);\n"
        "    uint32_t combined = hacc ^ wacc;\n"
        "    /* Fold into [0, 2^31): the masked value is representable as int32. */\n"
        "    return (long)(combined & 0x7FFFFFFFu);\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d seed-derived values (each in [0, %d) via a floored modular map) "
        "into one exact-size malloc'd `struct Node` arena linked as a list, then makes TWO "
        "traversals: traversal 1 builds a polynomial rolling hash hacc = hacc*%d + val "
        "over the list, and a recursive traversal 2 builds a position-weighted unsigned "
        "mix wacc += val*pos; the two are combined with hacc ^ wacc. Per SEI CERT "
        "INT32-C signed overflow is undefined behavior, so every accumulator is uint32_t, "
        "where ISO C11 6.2.5p9 guarantees well-defined modulo-2^32 wraparound; val < %d "
        "and the 1-based position is bounded by the fixed node count, so val*pos is tiny, "
        "and the accumulation is modular regardless. The signed `seed` reduction is a "
        "floored modulo with operands < 512 (cannot overflow), then converted to unsigned. "
        "The combined value is masked into [0, 2^31), provably <= INT32_MAX. The single "
        "node arena is freed on the normal path, and the OOM path owns nothing, per SEI "
        "CERT MEM31-C. Distinct seeds yield distinct combined values, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, n, mod, hmul, mod)
    )
    instruction = (
        "Implement long %s(int seed): push %d values v_i = ((seed mod %d) + i*%d + %d) "
        "mod %d (floored) into one exact-size node arena linked as a list; in one traversal build a uint32_t "
        "polynomial hash acc = acc*%d + val, in a second recursive traversal build a "
        "position-weighted unsigned mix sum(val*pos), combine them with XOR using "
        "well-defined unsigned wraparound (never signed overflow), free the arena, and "
        "return the result masked into [0, 2^31)." % (fn, n, mod, mul, add, mod, hmul)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)
