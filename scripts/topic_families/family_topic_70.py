"""Family: Low-Level Kernel/Embedded Logic -- inline assembly integration standards.

Inline-assembly integration standards require the C side to hand the assembler
operands in a fixed, width-bounded layout BEFORE control passes to the
instruction: each field is masked to its declared bit width (so an over-wide
value cannot bleed into a neighbouring field) and shifted into position, then the
fields are OR-ed into one machine control word -- the exact register-packing
logic an `asm` constraint block relies on. No `asm` keyword is emitted (it is a
GNU extension, not ISO C11); only the portable, standards-mandated operand
packing is implemented.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally):

  Level 0 -- baseline: build a small array of operand values from the seed,
    pack each into its bit-field slot of one 32-bit control word, then fold the
    array of packed words into a scalar via a modular running checksum. One
    static packer + the entry point; single forward pass.

  Level 1 -- + a clamp/validate PRE-pass and a parity POST-pass: a second helper
    first saturates each raw operand to its field maximum (a distinct validation
    stage), the words are packed, then a post-pass XOR-folds the low bytes into a
    parity accumulator that is mixed into the checksum. Two extra stages absent
    at level 0.

  Level 2 -- struct-array of register descriptors + a SECOND computed quantity:
    each entry becomes a `struct Reg {word, popcount}` record holding both the
    packed control word AND its set-bit population count; the result folds BOTH
    quantities (checksum, total popcount, and a dense-word count, mixed
    modularly). A record type and a second folded quantity -- a richer shape.

  Level 3 -- heap singly-linked list + two traversals + recursion: pack each
    operand into one bounded `struct Node` arena linked as a list, traverse once
    to derive an integer-mean threshold of the words, then recursively sum (mod)
    only the words at-or-below that threshold before freeing the arena.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed)
returning a scalar int, discriminating (>=4 asserts, >=2 distinct expected from a
Python oracle that EXACTLY mirrors the C bit-for-bit), and F6-overflow-safe --
all operands masked to small bit-field widths, every shift count strictly below
the type width (SEI CERT INT34-C), and all accumulation taken modulo a small
constant so no intermediate can overflow. Frees every malloc (SEI CERT MEM31-C).
"""

from functools import lru_cache

# Bit-field layout of the 32-bit control word (a typical MMIO control register an
# asm store would write). Identical constants drive the C side and this oracle.
_OPCODE_BITS = 0x0F      # bits 0..3   (4-bit opcode)
_SRC_BITS = 0x3F         # bits 4..9   (6-bit source register)
_DST_BITS = 0x3F         # bits 10..15 (6-bit destination register)
_IMM_BITS = 0xFF         # bits 16..23 (8-bit immediate)
_SRC_SH = 4
_DST_SH = 10
_IMM_SH = 16
_ENABLE_SH = 24

_U32 = 0xFFFFFFFF        # 32-bit wrap mask -- keeps the oracle inside uint32_t.


def _pack_word(opcode, src, dst, imm, enable):
    """Mirror the C packer bit-for-bit: mask each field, shift, OR into a word."""
    word = (opcode & _OPCODE_BITS)
    word |= (src & _SRC_BITS) << _SRC_SH
    word |= (dst & _DST_BITS) << _DST_SH
    word |= (imm & _IMM_BITS) << _IMM_SH
    if enable:
        word |= (1 << _ENABLE_SH)
    return word & _U32


def _popcount32(x):
    """Set-bit count of a 32-bit value (mirrors the C popcount loop)."""
    x &= _U32
    c = 0
    while x:
        c += x & 1
        x >>= 1
    return c


def _topic_70_params(idx):
    """Return the bounded operand geometry shared by every tier."""
    return (
        4 + (idx % 4), 1 + (idx % 5), 1 + (idx % 6),
        1 + (idx % 7), 1 + (idx % 9), idx % 11,
        251 + (idx % 5),
    )


def _raw_operand(seed, i, idx):
    """Return the unmasked fields used to prove the tier-1 clamp matters."""
    _n, op_mul, sr_mul, ds_mul, im_mul, op_add, _mod = _topic_70_params(idx)
    s = seed & 0xFF
    return (
        s + i * op_mul + op_add,
        s + i * sr_mul,
        s + i * ds_mul,
        s + i * im_mul,
        (s + i) & 1,
    )


def _topic_70_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n, _om, _sm, _dm, _im, _oa, mod = _topic_70_params(idx)
    raw = [_raw_operand(seed, i, idx) for i in range(n)]
    words = [_pack_word(*fields) for fields in raw]
    enable_states = {bool(fields[4]) for fields in raw}
    checksum = 0
    for word in words:
        checksum = (checksum + word % mod) % mod
    out0 = checksum

    saturated_words = []
    saturation_states = set()
    for fields in raw:
        clamped = []
        for value, limit in zip(fields[:4], (15, 63, 63, 255)):
            saturation_states.add(value > limit)
            clamped.append(min(value, limit))
        saturated_words.append(_pack_word(*clamped, fields[4]))
    parity = 0
    saturated_checksum = 0
    for word in saturated_words:
        parity ^= word & 0xFF
        saturated_checksum = (saturated_checksum + word % mod) % mod
    out1 = (saturated_checksum + parity % mod) % mod

    popcounts = [_popcount32(word) for word in words]
    dense_states = {popcount >= 12 for popcount in popcounts}
    dense_count = sum(popcount >= 12 for popcount in popcounts)
    out2 = (checksum + sum(popcounts) % mod + dense_count * 3) % mod

    values = [word % mod for word in words]
    threshold = sum(values) // len(values)
    mean_states = {value <= threshold for value in values}
    out3 = 0
    for value in values:
        if value <= threshold:
            out3 = (out3 + value) % mod
    return (
        (out0, out1, out2, out3),
        (enable_states, saturation_states, dense_states, mean_states),
    )


def _oracle_topic_70(seed, idx, complexity=0):
    """Mirror the selected operand-integration tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_70_observation(seed, idx)[0][tier]


def _oracle_topic_70_missing_bounds_check(seed, idx):
    """Tier-1 result when the raw-field saturation stage is omitted."""
    n, _om, _sm, _dm, _im, _oa, mod = _topic_70_params(idx)
    words = [_pack_word(*_raw_operand(seed, i, idx)) for i in range(n)]
    parity = 0
    checksum = 0
    for word in words:
        parity ^= word & 0xFF
        checksum = (checksum + word % mod) % mod
    return (checksum + parity % mod) % mod


def _remove_topic_70_bounds_check(source, idx):
    """Remove exactly the tier-1 raw-field clamp stage and invocation."""
    del idx
    statement = _emit_clamp_fields()
    if source.count(statement) != 1:
        raise ValueError(
            "topic-70 missing-bounds hook requires exactly one inline clamp")
    return source.replace(statement, "", 1)


def _topic_70_branch_states(seed, idx):
    """Return enable, saturation, density, and mean-filter states."""
    return _topic_70_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every branch."""
    candidates = (-2147483648, 2147483647, *range(256))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_70_observation(seed, idx)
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
        if (all(states == {False, True} for states in branch_sets)
                and all(len(outputs_for_tier) >= 2
                        for outputs_for_tier in output_sets)):
            break
    else:
        raise ValueError("topic 70 could not construct complete witnesses")

    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    if len(chosen) != 8:
        raise ValueError("topic 70 requires exactly eight witnesses")
    return tuple(chosen)


def family_topic_70(idx, complexity=0):
    """Return a verified strict-C quadruplet for the inline-asm-integration family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the per-operand
        constants so every body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct code
        skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    # Per-idx parameters. n operands; each operand's fields are derived from the
    # seed via a bounded modular map so they are always within field width.
    n = 4 + (idx % 4)                # 4..7 operands
    op_mul = 1 + (idx % 5)          # 1..5
    sr_mul = 1 + (idx % 6)         # 1..6
    ds_mul = 1 + (idx % 7)        # 1..7
    im_mul = 1 + (idx % 9)       # 1..9
    op_add = idx % 11
    mod = 251 + (idx % 5)           # 251..255 (prime-ish, keeps checksum < 256)
    params = (idx, fn, n, op_mul, sr_mul, ds_mul, im_mul, op_add, mod)
    if complexity == 0:
        return _level0(*params)
    if complexity == 1:
        return _level1(*params)
    if complexity == 2:
        return _level2(*params)
    return _level3(*params)


# Shared C snippet: compute the five operand fields for index i from `seed`.
# Emitted identically into every level's build loop so generation/verification
# cannot drift from the Python `operand()` oracle above.
def _emit_operand_fields(idx, op_mul, sr_mul, ds_mul, im_mul, op_add):
    del idx, op_mul, sr_mul, ds_mul, im_mul, op_add
    return (
        "        unsigned opcode = opcode_cursor & 0x0Fu;\n"
        "        unsigned src = src_cursor & 0x3Fu;\n"
        "        unsigned dst = dst_cursor & 0x3Fu;\n"
        "        unsigned imm = imm_cursor & 0xFFu;\n"
        "        unsigned enable = enable_cursor;\n"
    )


def _emit_raw_operand_fields(idx, op_mul, sr_mul, ds_mul, im_mul, op_add):
    """Emit deliberately over-wide raw fields for tier-1 saturation."""
    del idx, op_mul, sr_mul, ds_mul, im_mul, op_add
    return (
        "        unsigned opcode = opcode_cursor;\n"
        "        unsigned src = src_cursor;\n"
        "        unsigned dst = dst_cursor;\n"
        "        unsigned imm = imm_cursor;\n"
        "        unsigned enable = enable_cursor;\n"
    )


def _emit_operand_state(op_add):
    """Initialize the bounded unsigned operand cursors once per entry."""
    return (
        "    unsigned s = (unsigned)seed & 0xFFu;\n"
        "    unsigned opcode_cursor = s + %du;\n" % op_add
        + "    unsigned src_cursor = s;\n"
        "    unsigned dst_cursor = s;\n"
        "    unsigned imm_cursor = s;\n"
        "    unsigned enable_cursor = s & 1u;\n"
    )


def _emit_operand_advance(op_mul, sr_mul, ds_mul, im_mul):
    """Advance every field without a parameter-derived product."""
    return (
        "        opcode_cursor += %du;\n" % op_mul
        + "        src_cursor += %du;\n" % sr_mul
        + "        dst_cursor += %du;\n" % ds_mul
        + "        imm_cursor += %du;\n" % im_mul
        + "        enable_cursor ^= 1u;\n"
    )


def _emit_clamp_fields():
    """Emit the tier-1 load-bearing saturation stage inline."""
    return (
        "        if (opcode > 0x0Fu) opcode = 0x0Fu;\n"
        "        if (src > 0x3Fu) src = 0x3Fu;\n"
        "        if (dst > 0x3Fu) dst = 0x3Fu;\n"
        "        if (imm > 0xFFu) imm = 0xFFu;\n"
    )


# C snippet for the packer helper, suffixed with idx so samples co-compile.
def _emit_packer(idx):
    return (
        "/* Pack operand fields into one 32-bit MMIO control word, exactly as an\n"
        " * inline-asm constraint block would lay out its operands before the\n"
        " * instruction runs. Each field is masked to its declared bit width and\n"
        " * shifted into position; every shift count (<24) is below the 32-bit type\n"
        " * width per SEI CERT INT34-C, so no shift is undefined. */\n"
        "static unsigned long pack_word_%d(unsigned opcode, unsigned src,\n" % idx +
        "                                  unsigned dst, unsigned imm, unsigned enable) {\n"
        "    unsigned long word = (unsigned long)(opcode & 0x0Fu);\n"
        "    word |= (unsigned long)(src & 0x3Fu) << 4;\n"
        "    word |= (unsigned long)(dst & 0x3Fu) << 10;\n"
        "    word |= (unsigned long)(imm & 0xFFu) << 16;\n"
        "    if (enable) { word |= (1UL << 24); }\n"
        "    return word;\n"
        "}\n\n"
    )


def _emit_word_reducer(idx, modulus):
    """Reduce a 25-bit packed word without division or remainder."""
    return (
        "static unsigned long reduce_word_%d(unsigned long word) {\n" % idx
        + "    unsigned long rem = 0UL;\n"
        + "    unsigned long weight = 1UL;\n"
        + "    for (unsigned bit = 0u; bit < 25u; ++bit) {\n"
        + "        if ((word & 1UL) != 0UL) {\n"
        + "            rem += weight;\n"
        + "            if (rem >= %dUL) rem -= %dUL;\n" % (modulus, modulus)
        + "        }\n"
        + "        word >>= 1;\n"
        + "        weight += weight;\n"
        + "        if (weight >= %dUL) weight -= %dUL;\n" % (modulus, modulus)
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: pack each operand, fold the words into a modular checksum.#
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, op_mul, sr_mul, ds_mul, im_mul, op_add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_70(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_packer(idx) +
        _emit_word_reducer(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        _emit_operand_state(op_add) +
        "    unsigned long checksum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_operand_fields(idx, op_mul, sr_mul, ds_mul, im_mul, op_add) +
        "        unsigned long word = pack_word_%d(opcode, src, dst, imm, enable);\n" % idx +
        "        unsigned long word_part = reduce_word_%d(word);\n" % idx +
        "        checksum += word_part;\n"
        "        if (checksum >= %dUL) checksum -= %dUL;\n" % (mod, mod) +
        _emit_operand_advance(op_mul, sr_mul, ds_mul, im_mul) +
        "    }\n"
        "    return (int)checksum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models inline-assembly operand-integration: it derives %d operands from the seed "
        "(each field masked to its bit-field width via a bounded modular map), packs each into one "
        "32-bit MMIO control word with pack_word (opcode bits 0-3, src 4-9, dst 10-15, immediate "
        "16-23, enable bit 24), and folds the words into a running checksum taken modulo %d. Per "
        "SEI CERT INT34-C every shift count (4,10,16,24) is strictly below the 32-bit type width so "
        "no shift is undefined (ISO/IEC 9899:2011 6.5.7); per SEI CERT INT32-C the checksum stays in "
        "[0, %d) so no signed overflow can occur (6.5.5 modular arithmetic). No `asm` keyword is "
        "emitted (it is a non-ISO GNU extension); only the standards-mandated packing is implemented. "
        "Distinct seeds yield distinct checksums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11 modelling inline-assembly operand integration: "
        "derive %d operands from the seed, pack each into a 32-bit control word (opcode bits 0-3, src "
        "4-9, dst 10-15, immediate 16-23, enable bit 24, every field masked to its width), and return "
        "the running checksum of those words taken modulo %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Inline assembly integration standards")


# --------------------------------------------------------------------------- #
# Level 1 -- + clamp/validate PRE-pass and XOR-parity POST-pass.               #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, op_mul, sr_mul, ds_mul, im_mul, op_add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_70(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_packer(idx) +
        _emit_word_reducer(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned long words[%d];\n" % n +
        _emit_operand_state(op_add) +
        "    /* Stage 1: clamp then pack each operand. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_raw_operand_fields(idx, op_mul, sr_mul, ds_mul, im_mul, op_add) +
        _emit_clamp_fields() +
        "        words[i] = pack_word_%d(opcode, src, dst, imm, enable);\n" % idx +
        _emit_operand_advance(op_mul, sr_mul, ds_mul, im_mul) +
        "    }\n"
        "    /* Stage 2 (POST-pass): XOR-fold the low byte of each word for parity. */\n"
        "    unsigned long parity = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        parity ^= (words[i] & 0xFFu);\n"
        "    }\n"
        "    /* Stage 3: modular checksum of the words, then mix in the parity. */\n"
        "    unsigned long checksum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned long word_part = reduce_word_%d(words[i]);\n" % idx +
        "        checksum += word_part;\n"
        "        if (checksum >= %dUL) checksum -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    unsigned long parity_part = parity;\n"
        "    if (parity_part >= %dUL) parity_part -= %dUL;\n" % (mod, mod) +
        "    checksum += parity_part;\n"
        "    if (checksum >= %dUL) checksum -= %dUL;\n" % (mod, mod) +
        "    return (int)checksum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the operand-integration packing with two extra stages. A PRE-pass clamp_fields "
        "validates each raw operand by saturating it to its declared maximum (so an over-wide value cannot "
        "bleed into an adjacent field), then pack_word lays the %d operands into 32-bit control words "
        "(opcode 0-3, src 4-9, dst 10-15, imm 16-23, enable bit 24). A POST-pass XOR-folds the low "
        "byte of every word into a parity value, which is then mixed into the modular word checksum. "
        "Per SEI CERT INT34-C every shift count (<24) is below the 32-bit width so no shift is "
        "undefined (ISO/IEC 9899:2011 6.5.7); per SEI CERT INT32-C the checksum and parity stay in "
        "[0, %d) and [0,256) respectively so no overflow can occur (6.5.5 modular arithmetic, 6.5.11 "
        "bitwise XOR). No `asm` keyword is emitted (non-ISO GNU extension). Distinct seeds yield "
        "distinct mixed checksums, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11 for inline-assembly operand integration: saturate "
        "each of %d operands to its field width, pack them into 32-bit control words, XOR-fold the low "
        "byte of each word into a parity value, and return (modular word checksum + parity) modulo %d."
        % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Inline assembly integration standards")


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of register descriptors + a SECOND computed quantity. #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, op_mul, sr_mul, ds_mul, im_mul, op_add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_70(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* A register-write descriptor: the packed control word plus its set-bit\n"
        " * population count (a second computed quantity carried per operand). */\n"
        "struct Reg_%d {\n" % idx +
        "    unsigned long word;\n"
        "    int popcount;\n"
        "};\n\n"
        + _emit_packer(idx) +
        _emit_word_reducer(idx, mod) +
        "/* Count the set bits of a 32-bit-range control word (ISO C11 6.5.7/6.5.10). */\n"
        "static int popcount_%d(unsigned long word) {\n" % idx +
        "    int c = 0;\n"
        "    unsigned long x = word & 0xFFFFFFFFUL;\n"
        "    while (x != 0) {\n"
        "        c += (int)(x & 1UL);\n"
        "        x >>= 1;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Reg_%d regs[%d];\n" % (idx, n) +
        _emit_operand_state(op_add) +
        "    /* Build a descriptor per operand: packed word AND its popcount. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_operand_fields(idx, op_mul, sr_mul, ds_mul, im_mul, op_add) +
        "        unsigned long word = pack_word_%d(opcode, src, dst, imm, enable);\n" % idx +
        "        regs[i].word = word;\n"
        "        regs[i].popcount = popcount_%d(word);\n" % idx +
        _emit_operand_advance(op_mul, sr_mul, ds_mul, im_mul) +
        "    }\n"
        "    /* Fold TWO quantities: a modular word checksum and the total popcount. */\n"
        "    unsigned long checksum = 0;\n"
        "    unsigned long popsum = 0;\n"
        "    unsigned long dense_count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned long word_part = reduce_word_%d(regs[i].word);\n" % idx +
        "        checksum += word_part;\n"
        "        if (checksum >= %dUL) checksum -= %dUL;\n" % (mod, mod) +
        "        popsum += (unsigned long)regs[i].popcount;\n"
        "        if (regs[i].popcount >= 12) ++dense_count;\n"
        "    }\n"
        "    unsigned long result = checksum + popsum + dense_count * 3u;\n"
        "    while (result >= %dUL) result -= %dUL;\n" % (mod, mod) +
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models inline-assembly register integration with a richer data shape: each of %d "
        "operands becomes a `struct Reg` descriptor carrying BOTH the packed 32-bit control word "
        "(opcode 0-3, src 4-9, dst 10-15, imm 16-23, enable bit 24) AND its set-bit population count. "
        "The result folds two computed quantities -- a modular checksum of the words and the modular "
        "total popcount -- plus three times the count of dense words with at least 12 set bits, modulo %d. Per SEI CERT INT34-C every shift count (<24) and "
        "the popcount's per-bit right shifts stay below the 32-bit type width so no shift is undefined "
        "(ISO/IEC 9899:2011 6.5.7); per SEI CERT INT32-C every accumulator stays in [0, %d) so no "
        "signed overflow can occur (6.5.5 modular arithmetic, 6.5.10 bitwise AND). No `asm` keyword is "
        "emitted (non-ISO GNU extension). Distinct seeds yield distinct folded results, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11 for inline-assembly register integration: build "
        "a struct-array of %d descriptors, each holding a packed 32-bit control word and its set-bit "
        "population count, then return (word checksum + total popcount + three times the count of "
        "words with at least 12 set bits) modulo %d."
        % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Inline assembly integration standards")


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two traversals + recursive accumulator.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, op_mul, sr_mul, ds_mul, im_mul, op_add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_70(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* A queued register-write descriptor in a heap linked list: the packed\n"
        " * control word (reduced mod a small constant so the list mean is bounded). */\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _emit_packer(idx) +
        _emit_word_reducer(idx, mod) +
        "/* Traversal 2 (recursive): sum (mod) nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) {\n"
        "        int result = head->value + rest;\n"
        "        if (result >= %d) result -= %d;\n" % (mod, mod) +
        "        return result;\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        _emit_operand_state(op_add) +
        "    /* Pack each operand, reduce mod a small constant, push onto the list. */\n"
        "    struct Node_%d *arena = malloc(sizeof(struct Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (arena == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_operand_fields(idx, op_mul, sr_mul, ds_mul, im_mul, op_add) +
        "        unsigned long word = pack_word_%d(opcode, src, dst, imm, enable);\n" % idx +
        "        unsigned long word_part = reduce_word_%d(word);\n" % idx +
        "        int value = (int)word_part;\n"
        "        struct Node_%d *node = &arena[i];\n" % idx +
        "        node->value = value;\n"
        "        node->next = head;\n"
        "        head = node;\n"
        + _emit_operand_advance(op_mul, sr_mul, ds_mul, im_mul) +
        "    }\n"
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    int thresh = 0;\n"
        "    while (sum >= count) {\n"
        "        sum -= count;\n"
        "        ++thresh;\n"
        "    }\n"
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free(arena);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d queues inline-assembly register writes in a heap singly-linked list: it packs each of %d "
        "operands into a 32-bit control word (opcode 0-3, src 4-9, dst 10-15, imm 16-23, enable bit "
        "24), reduces it mod %d so node values are small, and links one bounded arena of `struct Node` records as a "
        "list. Two traversals follow: traversal 1 totals the node values (each in [0, %d), count "
        "bounded by the fixed operand total, so the sum and the derived integer mean cannot overflow "
        "per SEI CERT INT32-C) to derive a threshold, and a RECURSIVE traversal 2 sums modulo %d every "
        "node value at or below that threshold. Per SEI CERT INT34-C every pack shift count (<24) is "
        "below the 32-bit type width (ISO/IEC 9899:2011 6.5.7). The arena is freed on success and "
        "allocation failure returns before ownership per SEI CERT MEM31-C. No `asm` "
        "keyword is emitted (non-ISO GNU extension). Distinct seeds yield distinct lists, thresholds "
        "and sums, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11 for inline-assembly register integration: pack "
        "each of %d operands into a 32-bit control word reduced mod %d, link it within one heap arena "
        "list, compute the integer mean of the node values, then return the sum modulo %d of every "
        "node value that is at most that mean." % (fn, n, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Inline assembly integration standards")


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps, topic):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 70 witnesses do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (
            fn, "(-2147483647 - 1)" if s == -2147483648 else str(s), e,
        ) for s, e in zip(seeds, exps)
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
        "topic": topic,
    }


def gen_topic_70_tests(idx, complexity=0):
    """Spec-derived int-boundary witnesses spanning every packing branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_70(seed, idx, complexity),
            discriminates_because=f"operand-pack-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_70.gen_tests = gen_topic_70_tests


def gen_topic_70_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and missing-range-check negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_70(idx, complexity)
    bounds_hooks = ({
        "missing_bounds_check": (
            lambda code: _remove_topic_70_bounds_check(code, idx))
    } if complexity == 1 else {})
    bounds_oracles = ({
        "missing_bounds_check": (
            lambda seed: _oracle_topic_70_missing_bounds_check(seed, idx))
    } if complexity == 1 else {})
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_70(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks=bounds_hooks,
            oracle_mutation_hooks=bounds_oracles,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=(
            ["off_by_one", "missing_bounds_check"]
            if complexity == 1 else ["off_by_one"]),
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_70.gen_negatives = gen_topic_70_negatives
