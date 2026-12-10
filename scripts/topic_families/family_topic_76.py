"""Family: SIMD & Vectorization -- aligned vs unaligned vector loads/stores.

SIMD intrinsics (_mm_load_ps vs _mm_loadu_ps) require non-ISO headers and -march,
so we model the ALIGNMENT SEMANTICS that drive the aligned-vs-unaligned decision
in pure ISO C11: a vectorizer must "peel" leading scalar elements until the access
address is vector-aligned, then process aligned vector-width chunks, then handle a
scalar "remainder" tail. This is exactly the load/store-alignment bookkeeping that
distinguishes aligned (_mm_load) from unaligned (_mm_loadu) access.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped 0..3):

  tier 0 -- baseline: build a small int buffer (values bounded by a modular map),
            compute the peel count from the base misalignment, then in a single
            strided pass accumulate every element that lands in an ALIGNED vector
            lane (one helper + the entry point).

  tier 1 -- tier 0 + a pre-processing PEEL stage helper that scalar-processes the
            misaligned head separately and folds its contribution, then the aligned
            body is summed in a second pass (two helpers, two stages).

  tier 2 -- a {sum,count} accumulator struct folded per aligned vector group plus a
            second computed quantity (the aligned lane-checksum) combined into the
            result -- a richer data structure and a second quantity in the answer.

  tier 3 -- a malloc'd "vector group" descriptor array (one Group record per aligned
            vector store) built in a first pass, then a second pass reduces the
            descriptors (max-lane-sum group select) -- the most elaborate, heap-backed
            two-pass variant with explicit free on every path.

Every tier: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed) returning
a scalar int, discriminates (>=4 asserts, >=2 distinct expected from a Python oracle
that EXACTLY mirrors the C, floored modulo on both sides), F6-overflow-safe (every
element bounded in [0, mod) with mod < ~100, group counts capped by a small fixed span,
no unbounded two-param multiply, all sums modularly reduced or capped), and every
malloc is paired with free on every path (no ASan/analyzer leak).
"""

from functools import lru_cache


_TOPIC = "SIMD & Vectorization: Aligned vs unaligned vector loads and stores"


def family_topic_76(idx, complexity=0):
    """Return a verified strict-C quadruplet for the SIMD-alignment family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    (vlanes, elem_size, valign, base_misalign, peel,
     span, mul, add, mod) = _topic_76_params(idx)

    def elem_val(seed, i):
        return _topic_76_elem(seed, i, mul, add, mod)

    params = (idx, fn, vlanes, elem_size, valign, base_misalign, peel,
              span, mul, add, mod, elem_val)

    if complexity == 0:
        return _tier0(*params)
    if complexity == 1:
        return _tier1(*params)
    if complexity == 2:
        return _tier2(*params)
    return _tier3(*params)


def _topic_76_params(idx):
    """Return the bounded vector geometry shared by all four tiers."""
    vlanes = 1 << (1 + idx % 3)
    elem_size = 4
    valign = vlanes * elem_size
    base_misalign = ((idx * 3) % vlanes) * elem_size
    peel = ((valign - base_misalign) % valign) // elem_size
    return (
        vlanes, elem_size, valign, base_misalign, peel,
        12 + idx % 6, 1 + idx % 7, idx % 11, 40 + idx % 30,
    )


def _topic_76_elem(seed, i, mul, add, mod):
    """Mirror the C floored-modulo element map for every signed int seed."""
    return (seed % mod + i * mul + add) % mod


def _topic_76_observation_from_base(base, idx):
    """Return all tier outputs and branches from one already-bounded base."""
    vlanes, _, _, _, peel, span, mul, add, mod = _topic_76_params(idx)
    raw = [base + i * mul + add for i in range(span)]
    buf = [value % mod for value in raw]
    p = min(peel, span)

    total = 0
    tier0_reduce = set()
    for value in buf[p:]:
        tier0_reduce.add(total + value >= mod)
        total = (total + value) % mod
    out0 = total

    head = sum(buf[:p]) % mod
    body = sum(buf[p:]) % mod
    tier1_subtract = {body >= head}
    out1 = (body - head) % mod

    acc_sum = checksum = count = 0
    tier2_reduce = set()
    i = p
    while i + vlanes <= span:
        for lane in range(vlanes):
            value = buf[i + lane]
            tier2_reduce.add(acc_sum + value >= mod)
            acc_sum = (acc_sum + value) % mod
            weighted = value * (lane + 1)
            tier2_reduce.add(checksum + weighted >= mod)
            checksum = (checksum + weighted) % mod
        count += 1
        i += vlanes
    anchor = buf[p] if p < span else 0
    out2 = (acc_sum + checksum + count + anchor * anchor) % mod

    groups = []
    i = p
    while i + vlanes <= span:
        groups.append((i, sum(buf[i:i + vlanes]) % mod))
        i += vlanes
    tier3_select = set()
    if groups:
        best_start, best_sum = groups[0]
        for start, lane_sum in groups[1:]:
            update = lane_sum > best_sum
            tier3_select.add(update)
            if update:
                best_start, best_sum = start, lane_sum
        out3 = (best_sum + best_start) % mod
    else:
        out3 = 0
    return (out0, out1, out2, out3), (
        tier0_reduce, tier1_subtract, tier2_reduce, tier3_select,
    )


def _topic_76_observation(seed, idx):
    """Return all tier outputs and seed-dependent branch observations."""
    mod = _topic_76_params(idx)[-1]
    return _topic_76_observation_from_base(seed % mod, idx)


def _topic_76_unvalidated_observation(seed, idx):
    """Return outputs after collapsing unsupported negative input to zero."""
    mod = _topic_76_params(idx)[-1]
    base = 0 if seed < 0 else seed % mod
    return _topic_76_observation_from_base(base, idx)[0]


def _oracle_topic_76(seed, idx, complexity=0):
    """Mirror the selected alignment tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_76_observation(seed, idx)[0][tier]


def _oracle_topic_76_unvalidated(seed, idx, complexity=0):
    """Mirror a tier after omitting negative-domain normalization."""
    tier = max(0, min(int(complexity), 3))
    return _topic_76_unvalidated_observation(seed, idx)[tier]


def _topic_76_branch_states(seed, idx):
    """Return reduction, subtraction, checksum, and group-selection states."""
    return _topic_76_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Choose eight signed witnesses covering branches and input validation."""
    candidates = (
        -2147483648, 2147483647,
        *range(100), *range(-1, -513, -1),
    )
    observations = [_topic_76_observation(seed, idx) for seed in candidates]
    branch_targets = [set() for _ in range(4)]
    for _, branches in observations:
        for tier, states in enumerate(branches):
            branch_targets[tier].update(states)

    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    validation_changed = [False] * 4
    for seed, (outputs, branches) in zip(candidates, observations):
        unvalidated = _topic_76_unvalidated_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2 and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
            or any(not validation_changed[tier]
                   and output != unvalidated[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
                validation_changed[tier] = (
                    validation_changed[tier]
                    or outputs[tier] != unvalidated[tier]
                )
        if (branch_sets == branch_targets
                and all(len(values) >= 2 for values in output_sets)
                and all(validation_changed)):
            break
    assert branch_sets == branch_targets
    assert all(len(values) >= 2 for values in output_sets)
    assert all(validation_changed)
    if len(chosen) > 8:
        raise ValueError("topic 76 witness requirements exceed eight inputs")
    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    assert len(chosen) == 8
    return tuple(chosen)


# Shared C helpers keep source-derived arithmetic unsigned and bounded without
# feeding additive expressions directly into division or remainder operators.
def _emit_seed_normalizer(idx, *, normalized=True):
    """Emit the safe signed normalizer or defective negative-input default."""
    if not normalized:
        return (
            "static int simd_norm_%d(int value) {\n" % idx
            + "    if (value < 0) {\n"
            + "        return 0;\n"
            + "    }\n"
            + "    return (int)simd_reduce_full_%d((unsigned)value);\n" % idx
            + "}\n\n"
        )
    return (
        "static int simd_norm_%d(int value) {\n" % idx
        + "    unsigned magnitude = (unsigned)value;\n"
        + "    if (value < 0) {\n"
        + "        magnitude = 0U - magnitude;\n"
        + "    }\n"
        + "    unsigned rem = simd_reduce_full_%d(magnitude);\n" % idx
        + "    if (value < 0 && rem != 0U) {\n"
        + "        rem = SIMD_MOD_%d - rem;\n" % idx
        + "    }\n"
        + "    return (int)rem;\n"
        + "}\n\n"
    )


def _emit_math_helpers(idx, mod):
    return (
        "#define SIMD_MOD_%d %dU\n\n" % (idx, mod)
        + "static unsigned simd_reduce_%d(unsigned value) {\n" % idx
        + "    while (value >= SIMD_MOD_%d) {\n" % idx
        + "        value -= SIMD_MOD_%d;\n" % idx
        + "    }\n"
        + "    return value;\n"
        + "}\n\n"
        + "static unsigned simd_reduce_full_%d(unsigned value) {\n" % idx
        + "    unsigned rem = 0U;\n"
        + "    unsigned mask = ~0U;\n"
        + "    mask -= mask >> 1U;\n"
        + "    while (mask != 0U) {\n"
        + "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        + "        rem = (rem << 1U) | top;\n"
        + "        if (rem >= SIMD_MOD_%d) {\n" % idx
        + "            rem -= SIMD_MOD_%d;\n" % idx
        + "        }\n"
        + "        mask >>= 1U;\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + _emit_seed_normalizer(idx)
        + "/* Elements before the first vector-aligned address are peeled. */\n"
        + "static int peel_count_%d(int valign, int base_misalign, " % idx
        + "int elem_size) {\n"
        + "    if (valign <= 0 || base_misalign < 0 || elem_size <= 0) {\n"
        + "        return 0;\n"
        + "    }\n"
        + "    unsigned align = (unsigned)valign;\n"
        + "    unsigned offset = (unsigned)base_misalign;\n"
        + "    while (offset >= align) {\n"
        + "        offset -= align;\n"
        + "    }\n"
        + "    unsigned bytes = offset == 0U ? 0U : align - offset;\n"
        + "    unsigned elem = (unsigned)elem_size;\n"
        + "    int count = 0;\n"
        + "    while (bytes >= elem) {\n"
        + "        bytes -= elem;\n"
        + "        ++count;\n"
        + "    }\n"
        + "    return count;\n"
        + "}\n\n"
    )


def _remove_topic_76_input_normalization(source, idx):
    """Replace the unique signed normalizer with a negative-input default."""
    safe = _emit_seed_normalizer(idx)
    if source.count(safe) != 1:
        raise ValueError(
            "topic-76 input-validation hook requires one seed normalizer")
    return source.replace(
        safe, _emit_seed_normalizer(idx, normalized=False), 1)


# Fill buf[0..span) with the modular element map. `seed` is in scope at the
# call site. All arithmetic is bounded in [0, mod), mod < 100.
def _emit_fill_buf(idx, span, mul, add):
    return (
        "    int buf[%d];\n" % span +
        "    unsigned base = (unsigned)simd_norm_%d(seed);\n" % idx +
        "    for (int i = 0; i < %d; ++i) {\n" % span +
        "        unsigned mapped = base + (unsigned)i * %dU + %dU;\n"
        % (mul, add) +
        "        buf[i] = (int)simd_reduce_%d(mapped);\n" % idx +
        "    }\n"
    )


def _pack(fn, seeds, exps, code, reasoning, instruction):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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


def _signed_seed_residue_contract(mod: int) -> str:
    """Return the public signed-input normalization contract."""
    return (
        "Map the signed seed to the unique residue r in [0, %d) congruent "
        "to the signed seed modulo %d." % (mod, mod)
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: peel count + single strided aligned-lane accumulation.  #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, vlanes, elem_size, valign, base_misalign, peel,
           span, mul, add, mod, elem_val):
    def ref(seed):
        buf = [elem_val(seed, i) for i in range(span)]
        # Aligned body: elements [peel, span); sum only those, reduced mod `mod`.
        total = 0
        for i in range(peel, span):
            total = (total + buf[i]) % mod
        return total

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_76(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        _emit_fill_buf(idx, span, mul, add) +
        "    int peel = peel_count_%d(%d, %d, %d);\n" % (idx, valign, base_misalign, elem_size) +
        "    /* Aligned body: accumulate elements from the first aligned lane on,\n"
        "       reducing mod %d so the running sum stays in [0, %d). */\n" % (mod, mod) +
        "    unsigned total = 0U;\n"
        "    for (int i = peel; i < %d; ++i) {\n" % span +
        "        total = simd_reduce_%d(total + (unsigned)buf[i]);\n" % idx +
        "    }\n"
        "    return (int)total;\n"
        "}\n"
    )

    reasoning = _signed_seed_residue_contract(mod) + " " + (
        "f_%d models SIMD aligned/unaligned-store bookkeeping. A buffer of %d int32 "
        "elements (each bounded in [0, %d) by a modular map, so per SEI CERT "
        "INT30-C/INT32-C no value can overflow) has its base address %d bytes past a "
        "%d-byte vector boundary (vector width %d lanes of %d bytes). Per ISO C11 6.2.8 "
        "alignment requirements an aligned vector store needs a target address that is a "
        "multiple of the vector alignment, so the vectorizer PEELS "
        "((valign-base_misalign) mod valign)/elem_size leading scalar elements until the "
        "address is aligned; the aligned body is then summed with each partial reduced "
        "mod %d, keeping the accumulator in [0, %d) so per CERT INT30-C the sum cannot "
        "overflow. Distinct seeds yield distinct aligned-body sums, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, span, mod, base_misalign, valign, vlanes, elem_size, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): " % fn
        + _signed_seed_residue_contract(mod)
        + " Build a buffer of %d int32 elements whose element i is "
        "(r+i*%d+%d) modulo %d, compute the peel count for a base address %d bytes "
        "past a %d-byte vector boundary, and return the sum (reduced mod %d) of the "
        "aligned-body elements (those from the first aligned lane onward)."
        % (span, mul, add, mod, base_misalign, valign, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a separate PEEL-head scalar stage helper, then body sum. #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, vlanes, elem_size, valign, base_misalign, peel,
           span, mul, add, mod, elem_val):
    def ref(seed):
        buf = [elem_val(seed, i) for i in range(span)]
        # Stage 1: scalar-process the misaligned head -- sum the peeled prefix.
        head = 0
        for i in range(0, min(peel, span)):
            head = (head + buf[i]) % mod
        # Stage 2: aligned body -- sum elements from the first aligned lane on.
        body = 0
        for i in range(min(peel, span), span):
            body = (body + buf[i]) % mod
        # Combine: aligned body minus the scalar-peel contribution, floored mod.
        return ((body - head) % mod + mod) % mod

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_76(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* Pre-processing stage: scalar-process the misaligned head (peeled prefix),\n"
        "   returning its contribution reduced mod %d. */\n" % mod +
        "static int peel_head_%d(const int *buf, int peel, int n) {\n" % idx +
        "    int limit = (peel < n) ? peel : n;\n"
        "    unsigned acc = 0U;\n"
        "    for (int i = 0; i < limit; ++i) {\n"
        "        acc = simd_reduce_%d(acc + (unsigned)buf[i]);\n" % idx +
        "    }\n"
        "    return (int)acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_fill_buf(idx, span, mul, add) +
        "    int peel = peel_count_%d(%d, %d, %d);\n" % (idx, valign, base_misalign, elem_size) +
        "    int limit = (peel < %d) ? peel : %d;\n" % (span, span) +
        "    /* Stage 1: the unaligned head is handled by scalar peeling. */\n"
        "    int head = peel_head_%d(buf, peel, %d);\n" % (idx, span) +
        "    /* Stage 2: the aligned body is the vectorized region. */\n"
        "    unsigned body = 0U;\n"
        "    for (int i = limit; i < %d; ++i) {\n" % span +
        "        body = simd_reduce_%d(body + (unsigned)buf[i]);\n" % idx +
        "    }\n"
        "    /* Combine, keeping the result in [0, %d) via floored modulo. */\n" % mod +
        "    unsigned bounded_head = (unsigned)head;\n"
        "    unsigned diff = body >= bounded_head\n"
        "        ? body - bounded_head\n"
        "        : body + SIMD_MOD_%d - bounded_head;\n" % idx +
        "    return (int)diff;\n"
        "}\n"
    )

    reasoning = _signed_seed_residue_contract(mod) + " " + (
        "f_%d models SIMD aligned/unaligned access with an explicit two-stage scalar-peel "
        "then vector-body shape. A buffer of %d int32 elements (each bounded in [0, %d) by "
        "a modular map, so per SEI CERT INT30-C/INT32-C no element overflows) has its base "
        "%d bytes past a %d-byte boundary. Per ISO C11 6.2.8, stage 1 (peel_head) scalar-"
        "processes the misaligned head -- the leading elements before the first aligned "
        "lane -- exactly as a vectorizer's scalar prologue handles _mm_storeu before "
        "switching to aligned _mm_store; stage 2 sums the aligned body. Both partials are "
        "reduced mod %d so each stays in [0, %d), and the combination uses FLOORED modulo "
        "((x%%%d)+%d)%%%d on both the C and Python sides so the difference is well-defined "
        "and per CERT INT30-C cannot overflow or wrap into UB. Distinct seeds yield distinct "
        "head/body splits, so the testbench discriminates against any constant-return stub."
        % (idx, span, mod, base_misalign, valign, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): " % fn
        + _signed_seed_residue_contract(mod)
        + " Build a buffer of %d int32 elements whose element i is "
        "(r+i*%d+%d) modulo %d; scalar-process the misaligned peel head (base %d bytes "
        "past a %d-byte boundary) into a sum, sum the aligned body, and return "
        "((body-head) mod %d) with floored modulo."
        % (span, mul, add, mod, base_misalign, valign, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 2 -- {sum,count} group accumulator struct + a second computed quantity #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, vlanes, elem_size, valign, base_misalign, peel,
           span, mul, add, mod, elem_val):
    def ref(seed):
        buf = [elem_val(seed, i) for i in range(span)]
        p = min(peel, span)
        # Aligned body folded per full vector group of `vlanes` lanes.
        acc_sum = 0          # sum of aligned-body elements, reduced mod `mod`
        acc_count = 0        # number of FULL aligned vector groups
        checksum = 0         # second quantity: per-lane weighted checksum, mod `mod`
        i = p
        while i + vlanes <= span:
            for lane in range(vlanes):
                v = buf[i + lane]
                acc_sum = (acc_sum + v) % mod
                checksum = (checksum + v * (lane + 1)) % mod
            acc_count += 1
            i += vlanes
        # Preserve seed sensitivity even when the weighted coefficients cancel
        # modulo `mod` by also folding the first aligned lane as an anchor.
        anchor = buf[p] if p < span else 0
        return ((acc_sum + checksum + acc_count + anchor * anchor) % mod)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_76(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* Accumulator over the aligned vector groups: running sum, full-group\n"
        "   count, and a per-lane weighted checksum (all reduced mod %d). */\n" % mod +
        "struct Accum_%d {\n" % idx +
        "    int sum;\n"
        "    int count;\n"
        "    int checksum;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_fill_buf(idx, span, mul, add) +
        "    int peel = peel_count_%d(%d, %d, %d);\n" % (idx, valign, base_misalign, elem_size) +
        "    int p = (peel < %d) ? peel : %d;\n" % (span, span) +
        "    struct Accum_%d acc;\n" % idx +
        "    acc.sum = 0;\n"
        "    acc.count = 0;\n"
        "    acc.checksum = 0;\n"
        "    /* Fold each FULL aligned vector group of %d lanes. lane weight in\n" % vlanes +
        "       [1, %d] and v in [0, %d) so v*(lane+1) < %d -- no overflow. */\n"
        % (vlanes, mod, mod * (vlanes + 1)) +
        "    for (int i = p; i + %d <= %d; i += %d) {\n" % (vlanes, span, vlanes) +
        "        for (int lane = 0; lane < %d; ++lane) {\n" % vlanes +
        "            int v = buf[i + lane];\n"
        "            acc.sum = (int)simd_reduce_%d(\n" % idx +
        "                (unsigned)acc.sum + (unsigned)v);\n"
        "            unsigned weighted = (unsigned)v * ((unsigned)lane + 1U);\n"
        "            acc.checksum = (int)simd_reduce_%d(\n" % idx +
        "                (unsigned)acc.checksum + weighted);\n"
        "        }\n"
        "        acc.count += 1;\n"
        "    }\n"
        "    /* Fold both quantities, the group count, and the first aligned lane. */\n"
        "    unsigned anchor = p < %d ? (unsigned)buf[p] : 0U;\n" % span +
        "    unsigned result = (unsigned)acc.sum + (unsigned)acc.checksum\n"
        "        + (unsigned)acc.count + anchor * anchor;\n"
        "    return (int)simd_reduce_%d(result);\n" % idx +
        "}\n"
    )

    reasoning = _signed_seed_residue_contract(mod) + " " + (
        "f_%d models aligned SIMD vector stores with a richer accumulator. A buffer of %d "
        "int32 elements (each bounded in [0, %d) by a modular map, so per SEI CERT "
        "INT30-C/INT32-C no element overflows) is peeled to its first %d-byte-aligned lane "
        "(base %d bytes past the boundary) per ISO C11 6.2.8, then the aligned body is "
        "folded per FULL vector group of %d lanes into a struct Accum {sum, count, checksum}. "
        "Beyond the plain aligned-lane sum it computes a SECOND quantity -- a per-lane "
        "weighted checksum sum(v*(lane+1)) -- modelling lane-position-dependent store cost; "
        "each lane weight is in [1, %d] and each v in [0, %d) so v*(lane+1) < %d stays well "
        "within int and per CERT INT30-C cannot overflow, and every partial is reduced mod "
        "%d. The result folds the sum, the checksum, and the full-group count into one "
        "scalar mod %d together with the square of the first aligned lane as an anchor; the "
        "nonlinear anchor prevents "
        "the weighted coefficients from cancelling all seed dependence modulo %d. Distinct "
        "seeds yield distinct folds, so the testbench discriminates "
        "against any constant-return stub."
        % (idx, span, mod, valign, base_misalign, vlanes, vlanes, mod,
           mod * (vlanes + 1), mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): " % fn
        + _signed_seed_residue_contract(mod)
        + " Build a buffer of %d int32 elements whose element i is "
        "(r+i*%d+%d) modulo %d, peel to the first %d-byte-aligned lane, and over each "
        "full aligned vector group of %d lanes accumulate into a {sum,count,checksum} struct "
        "(checksum adds v*(lane+1)); return (sum+checksum+count+the square of the first "
        "aligned lane) mod %d."
        % (span, mul, add, mod, valign, vlanes, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 3 -- malloc'd Group-descriptor array (first pass) + reduce (2nd pass). #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, vlanes, elem_size, valign, base_misalign, peel,
           span, mul, add, mod, elem_val):
    def ref(seed):
        buf = [elem_val(seed, i) for i in range(span)]
        p = min(peel, span)
        # First pass: one descriptor (start_index, lane_sum) per full aligned group.
        groups = []  # list of [start, lane_sum]
        i = p
        while i + vlanes <= span:
            lane_sum = 0
            for lane in range(vlanes):
                lane_sum = (lane_sum + buf[i + lane]) % mod
            groups.append([i, lane_sum])
            i += vlanes
        if not groups:
            return 0
        # Second pass: select the group with the largest lane_sum; ties -> lowest
        # start index (first-wins on strict-greater preserves the earliest group).
        best_sum = groups[0][1]
        best_start = groups[0][0]
        for start, lsum in groups[1:]:
            if lsum > best_sum:
                best_sum = lsum
                best_start = start
        # Fold the winning group's sum with its start index, mod `mod`.
        return ((best_sum + best_start) % mod)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_76(seed, idx, 3) for seed in seeds]

    # Max number of full aligned groups (compile-time upper bound for clarity in
    # the reasoning; the actual array is sized to span/vlanes + 1, always >= it).
    max_groups = span // vlanes + 1

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* One descriptor per FULL aligned vector group: its start lane index and\n"
        "   the lane-sum (reduced mod %d) of that aligned vector store. */\n" % mod +
        "struct Group_%d {\n" % idx +
        "    int start;\n"
        "    int lane_sum;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_fill_buf(idx, span, mul, add) +
        "    int peel = peel_count_%d(%d, %d, %d);\n" % (idx, valign, base_misalign, elem_size) +
        "    int p = (peel < %d) ? peel : %d;\n" % (span, span) +
        "    /* Heap-backed descriptor array: at most %d full aligned groups. */\n" % max_groups +
        "    struct Group_%d *groups = malloc((size_t)%d * sizeof *groups);\n" % (idx, max_groups) +
        "    if (groups == NULL) return -1;\n"
        "    /* First pass: build one descriptor per full aligned vector group. */\n"
        "    int ng = 0;\n"
        "    for (int i = p; i + %d <= %d; i += %d) {\n" % (vlanes, span, vlanes) +
        "        unsigned lane_sum = 0U;\n"
        "        for (int lane = 0; lane < %d; ++lane) {\n" % vlanes +
        "            lane_sum = simd_reduce_%d(\n" % idx +
        "                lane_sum + (unsigned)buf[i + lane]);\n"
        "        }\n"
        "        groups[ng].start = i;\n"
        "        groups[ng].lane_sum = (int)lane_sum;\n"
        "        ++ng;\n"
        "    }\n"
        "    if (ng == 0) {\n"
        "        free(groups);\n"
        "        return 0;\n"
        "    }\n"
        "    /* Second pass: reduce -- select the group with the largest lane_sum,\n"
        "       ties resolved toward the earliest (lowest start) group. */\n"
        "    int best_sum = groups[0].lane_sum;\n"
        "    int best_start = groups[0].start;\n"
        "    for (int g = 1; g < ng; ++g) {\n"
        "        if (groups[g].lane_sum > best_sum) {\n"
        "            best_sum = groups[g].lane_sum;\n"
        "            best_start = groups[g].start;\n"
        "        }\n"
        "    }\n"
        "    free(groups);\n"
        "    /* Fold the winning lane-sum with its start index, mod %d. */\n" % mod +
        "    unsigned result = (unsigned)best_sum + (unsigned)best_start;\n"
        "    return (int)simd_reduce_%d(result);\n" % idx +
        "}\n"
    )

    reasoning = _signed_seed_residue_contract(mod) + " " + (
        "f_%d models aligned SIMD vector stores as a heap-backed two-pass reduction. A "
        "buffer of %d int32 elements (each bounded in [0, %d) by a modular map, so per SEI "
        "CERT INT30-C/INT32-C no element overflows) is peeled to its first %d-byte-aligned "
        "lane (base %d bytes past the boundary) per ISO C11 6.2.8. The FIRST pass allocates "
        "a descriptor array of at most %d struct Group records -- one per FULL aligned vector "
        "store of %d lanes -- recording each group's start lane and its lane-sum (reduced mod "
        "%d). The SECOND pass reduces the descriptors, selecting the aligned group with the "
        "largest lane-sum (ties resolved toward the earliest group via a strict-greater "
        "comparison), and folds the winning lane-sum with its start index mod %d. The malloc'd "
        "array is freed on every return path -- the OOM path, the empty-body path, and the "
        "normal path -- per SEI CERT MEM31-C, so there is no leak. All sums are kept in "
        "[0, %d), so per CERT INT30-C nothing overflows. Distinct seeds yield distinct "
        "winning groups, so the testbench discriminates against any constant-return stub."
        % (idx, span, mod, valign, base_misalign, max_groups, vlanes, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): " % fn
        + _signed_seed_residue_contract(mod)
        + " Build a buffer of %d int32 elements whose element i is "
        "(r+i*%d+%d) modulo %d, peel to the first %d-byte-aligned lane, build a malloc'd "
        "descriptor array of {start, lane_sum} for each full aligned vector group of %d lanes, "
        "select the group with the largest lane_sum (ties -> earliest), free the array, and "
        "return (lane_sum + start) mod %d."
        % (span, mul, add, mod, valign, vlanes, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


def gen_topic_76_tests(idx, complexity=0):
    """Spec-derived signed-boundary witnesses for alignment bookkeeping."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_76(seed, idx, complexity),
            discriminates_because=f"alignment-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_76.gen_tests = gen_topic_76_tests


def gen_topic_76_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified indexing and input-domain negatives for SIMD bookkeeping."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_76(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_76(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_input_validation": lambda code: (
                    _remove_topic_76_input_normalization(code, idx)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_76_unvalidated(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_input_validation"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_76.gen_negatives = gen_topic_76_negatives
