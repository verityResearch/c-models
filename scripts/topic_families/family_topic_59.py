"""Bit-level hacks family: compact structs & bitfields, complexity-tiered.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped internally). Every tier packs seed-derived data into
C11 bit-fields (ISO C11 6.7.2.1), reads it back through named members (never the
implementation-defined storage order), and folds it into a scalar with portable
bit-twiddling. The entry function is f_{idx}(int seed) returning int.

  complexity 0 -- compact bitfield record + popcount fold: pack four seed-derived
                  fields (1+3+4+8 = 16 bits) into one bitfield struct, reconstruct
                  the conceptual packed word with shifts/masks, popcount it with the
                  Kernighan w&=w-1 hack, and fold that with a weighted field sum.

  complexity 1 -- + a SECOND nibble-reverse pre/post stage: tier 0 plus a helper
                  that bit-reverses each 4-bit nibble of the packed word and a
                  predicate pass; the result folds the reversed word's popcount and
                  a parity filter over the nibbles (extra helper + extra pass).

  complexity 2 -- ARRAY of compact records + a second computed quantity: build a
                  small array of bitfield records (one per element), accumulate two
                  folded quantities -- a masked running XOR of the packed words and a
                  bounded popcount total -- and combine them (richer structure,
                  two computed quantities folded into the result).

  complexity 3 -- one-arena linked list of compact records + two-pass traversal:
                  heap-allocate one node arena for bitfield records, traverse
                  once to derive a selective alternating-lane mask from their OR, then
                  a recursive second pass sums the popcounts of records whose packed
                  word shares a selected bit with that mask. The arena is freed.

Every level: self-complete ISO C11 (bare <angle-bracket> includes, own helpers),
scalar return from f_{idx}(int seed), discriminating (>=4 asserts, >=2 distinct
expected from a Python oracle that EXACTLY mirrors the C bit-for-bit), and
F6-overflow-safe -- every field is masked to its declared width, every packed word
is <= 0xFFFF, popcounts are <= 16, and the only multiplies are by small compile-time
constants, so all intermediates stay far inside 32-bit int range. All malloc is freed.
"""

from functools import lru_cache


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def family_topic_59(idx, complexity=0):
    """Return a verified strict-C quadruplet for the compact-bitfield family.

    Args:
      idx: sample index; parameterizes the entry-fn name and per-idx constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    # Per-idx weights (kept small so a weighted sum of masked fields stays tiny).
    w_flag = 1 + (idx % 3)        # 1..3
    w_mode = 2 + (idx % 4)        # 2..5
    w_level = 3 + (idx % 5)       # 3..7
    w_channel = 1 + (idx % 6)     # 1..6
    n = 3 + (idx % 4)             # 3..6 records (tiers 2,3)
    kbits = 1                     # require one shared bit in the selector lanes
    if complexity == 0:
        return _level0(idx, fn, w_flag, w_mode, w_level, w_channel)
    if complexity == 1:
        return _level1(idx, fn, w_flag, w_mode, w_level, w_channel)
    if complexity == 2:
        return _level2(idx, fn, w_flag, w_mode, w_level, w_channel, n)
    return _level3(idx, fn, w_flag, w_mode, w_level, w_channel, n, kbits)


# --------------------------------------------------------------------------- #
# Shared bit primitives mirrored EXACTLY by the emitted C.                     #
# --------------------------------------------------------------------------- #
def _fields(seed, k):
    """Derive the four bitfield values for record k from seed (matches C)."""
    # Use a non-negative seed map so behaviour is identical regardless of sign.
    s = ((seed % 251) + 251) % 251        # small prime, keeps spread; in [0,250]
    base = (s + k * 37) & 0xFFFF
    flag = (base >> 0) & 0x1              # 1 bit
    mode = (base >> 1) & 0x7             # 3 bits
    level = (base >> 4) & 0xF            # 4 bits
    channel = (base >> 8) & 0xFF        # 8 bits
    return flag, mode, level, channel


def _packed(flag, mode, level, channel):
    """Reconstruct the conceptual 16-bit packed word (matches C)."""
    return ((flag & 0x1)
            | ((mode & 0x7) << 1)
            | ((level & 0xF) << 4)
            | ((channel & 0xFF) << 8)) & 0xFFFF


def _popcount(w):
    """Kernighan popcount over a 16-bit word (matches the C loop)."""
    w &= 0xFFFF
    c = 0
    while w != 0:
        w &= (w - 1)
        c += 1
    return c


def _weighted(flag, mode, level, channel, w_flag, w_mode, w_level, w_channel):
    return (flag * w_flag + mode * w_mode + level * w_level + channel * w_channel)


def _reverse_nibble(value):
    value &= 0xF
    result = 0
    for bit in range(4):
        result |= ((value >> bit) & 1) << (3 - bit)
    return result


def _reverse_nibbles_word(word):
    return sum(
        _reverse_nibble((word >> (nibble * 4)) & 0xF) << (nibble * 4)
        for nibble in range(4)
    ) & 0xFFFF


def _topic_59_selector_mask():
    return 0x5555


def _oracle_topic_59(seed, idx, complexity=0):
    """Mirror the selected compact-bitfield tier exactly."""
    tier = max(0, min(int(complexity), 3))
    weights = (1 + idx % 3, 2 + idx % 4, 3 + idx % 5, 1 + idx % 6)
    n = 3 + idx % 4
    kbits = 1
    records = [_fields(seed, k) for k in range(n)]
    words = [_packed(*record) for record in records]
    weighted = [_weighted(*record, *weights) for record in records]
    if tier == 0:
        return 4096 + (weighted[0] << 5) + _popcount(words[0]) * 131
    if tier == 1:
        reversed_word = _reverse_nibbles_word(words[0])
        odd_nibbles = sum(
            _popcount((words[0] >> (nibble * 4)) & 0xF) % 2 == 1
            for nibble in range(4)
        )
        reverse_fold = (reversed_word ^ (reversed_word >> 8)) & 0xFF
        return (
            8192 + (weighted[0] << 4) + _popcount(reversed_word) * 97
            + odd_nibbles * 37 + reverse_fold * 43
        )
    if tier == 2:
        xor_acc = 0
        for word in words:
            xor_acc ^= word
        return (
            16384 + (sum(weighted) << 3) + _popcount(xor_acc) * 211
            + sum(_popcount(word) for word in words) * 53
        )
    or_mask = 0
    for word in words:
        or_mask |= word
    selector = or_mask & _topic_59_selector_mask()
    total = sum(
        _popcount(word)
        for word in words
        if _popcount(word & selector) >= kbits
    )
    return 32768 + total * 17 + _popcount(selector) * 257


def _signed_overflow_witness_oracle(seed, idx, complexity=0):
    """Mark only the signed-scale magnitude defect at ``INT_MIN``."""
    if seed == -2147483648:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_59(seed, idx, complexity)


def _replace_topic_59_unsigned_magnitude_with_signed_scale(source):
    """Replace one total unsigned magnitude with a naïve signed scale."""
    safe_magnitude = (
        "    unsigned int magnitude = 0u - (unsigned int)value;\n")
    if source.count(safe_magnitude) != 1:
        raise ValueError(
            "topic-59 signed-overflow hook requires one unsigned magnitude")
    return source.replace(
        safe_magnitude,
        "    unsigned int magnitude = (unsigned int)"
        "(value * (value < 0 ? -1 : 1));\n",
        1,
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses spanning the recursive selector filter."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(range(-24, 25))

    def selector_partition(seed):
        words = [_packed(*_fields(seed, k)) for k in range(3 + idx % 4)]
        or_mask = 0
        for word in words:
            or_mask |= word
        selector = or_mask & _topic_59_selector_mask()
        kbits = 1
        return tuple(_popcount(word & selector) >= kbits for word in words)

    for wanted in (True, False):
        if not any(wanted in selector_partition(seed) for seed in selected):
            selected.append(next(seed for seed in candidates if wanted in selector_partition(seed)))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8 or {
        outcome for seed in selected for outcome in selector_partition(seed)
    } != {False, True}:
        raise ValueError("topic 59 seeds do not span selector branches")
    if any(
        len({_oracle_topic_59(seed, idx, tier) for seed in selected}) < 2
        for tier in range(4)
    ):
        raise ValueError("topic 59 seeds do not discriminate")
    return tuple(selected)


# Reusable C fragments emitted by every tier. ------------------------------- #
def _c_floor_mod(idx):
    """Emit an unsigned, INT_MIN-safe floor-mod helper for modulus 251."""
    return (
        "static unsigned int floor_mod_%d(int value) {\n" % idx
        + "    if (value >= 0) return (unsigned int)value % 251u;\n"
        + "    unsigned int magnitude = 0u - (unsigned int)value;\n"
        + "    unsigned int rem = magnitude % 251u;\n"
        + "    return rem == 0u ? 0u : 251u - rem;\n"
        + "}\n\n"
    )


def _c_struct_and_helpers(idx):
    """Bitfield struct typedef + popcount16 + field-derivation helper (C)."""
    return (
        _c_floor_mod(idx) +
        "typedef struct Packed_%d {\n" % idx +
        "    uint16_t flag    : 1;\n"
        "    uint16_t mode    : 3;\n"
        "    uint16_t level   : 4;\n"
        "    uint16_t channel : 8;\n"
        "} Packed_%d;\n\n" % idx +
        "/* Population count of a 16-bit word via the Kernighan w &= w-1 hack. */\n"
        "static int popcount16_%d(uint16_t w) {\n" % idx +
        "    int c = 0;\n"
        "    while (w != 0u) {\n"
        "        w &= (uint16_t)(w - 1u);\n"
        "        c += 1;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "/* Derive record k's fields from seed and store them in *p (named members). */\n"
        "static void fill_%d(Packed_%d *p, int seed, int k) {\n" % (idx, idx) +
        "    unsigned int s = floor_mod_%d(seed);\n" % idx +
        "    uint16_t base = (uint16_t)((s + (unsigned int)k * 37u) & 0xFFFFu);\n"
        "    p->flag    = (uint16_t)((base >> 0) & 0x1u);\n"
        "    p->mode    = (uint16_t)((base >> 1) & 0x7u);\n"
        "    p->level   = (uint16_t)((base >> 4) & 0xFu);\n"
        "    p->channel = (uint16_t)((base >> 8) & 0xFFu);\n"
        "}\n\n"
        "/* Reconstruct the conceptual packed 16-bit word from the named members. */\n"
        "static uint16_t pack_word_%d(const Packed_%d *p) {\n" % (idx, idx) +
        "    return (uint16_t)(\n"
        "        ((uint16_t)p->flag & 0x1u)\n"
        "        | (((uint16_t)p->mode & 0x7u) << 1)\n"
        "        | (((uint16_t)p->level & 0xFu) << 4)\n"
        "        | (((uint16_t)p->channel & 0xFFu) << 8));\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- single compact record + popcount fold.                            #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, w_flag, w_mode, w_level, w_channel):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_59(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _c_struct_and_helpers(idx) +
        "int %s(int seed) {\n" % fn +
        "    Packed_%d p;\n" % idx +
        "    fill_%d(&p, seed, 0);\n" % idx +
        "    uint16_t packed = pack_word_%d(&p);\n" % idx +
        "    int pc = popcount16_%d(packed);\n" % idx +
        "    unsigned int weighted = (unsigned int)p.flag * %du "
        "+ (unsigned int)p.mode * %du + (unsigned int)p.level * %du "
        "+ (unsigned int)p.channel * %du;\n"
        % (w_flag, w_mode, w_level, w_channel) +
        "    /* Base 4096 keeps the result strictly positive; all terms are\n"
        "     * bounded (weighted < 2^14, pc <= 16) so no overflow per INT32-C. */\n"
        "    return (int)(4096u + (weighted << 5) "
        "+ (unsigned int)pc * 131u);\n"
        "}\n"
    )
    reasoning = (
        "f_%d packs four seed-derived fields (1-bit flag, 3-bit mode, 4-bit level, "
        "8-bit channel = 16 bits) into a single ISO C11 bit-field struct (6.7.2.1), "
        "reads them back through the named members so it never depends on the "
        "implementation-defined bit ORDER, reconstructs the conceptual packed word "
        "with explicit shifts/masks, and counts its set bits with the Kernighan "
        "w &= w-1 hack on an UNSIGNED operand (SEI CERT INT13-C: no sign-bit hazard). "
        "Every field is masked to its declared width, so the packed word is <= 0xFFFF, "
        "popcount <= 16, and the weighted field sum is bounded (each weight <= 7, "
        "channel <= 255), so weighted << 5 and pc*131 stay far inside 32-bit int range "
        "and no signed overflow can occur per SEI CERT INT30-C/INT32-C (ISO C11 6.5). "
        "Distinct seeds give distinct folds, so the testbench discriminates against "
        "any constant-return stub." % idx
    )
    instruction = (
        "Implement int %s(int seed): pack four seed-derived fields (1-bit flag, 3-bit "
        "mode, 4-bit level, 8-bit channel) into a 16-bit bit-field struct, reconstruct "
        "the packed word via shifts/masks, popcount it, and return a deterministic fold "
        "of a weighted field sum with that popcount." % fn
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Compact Structs & Bitfields")


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + nibble-reverse stage + parity filter pass.              #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, w_flag, w_mode, w_level, w_channel):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_59(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _c_struct_and_helpers(idx) +
        "/* Reverse the 4 bits of one nibble. */\n"
        "static uint16_t rev_nibble_%d(uint16_t x) {\n" % idx +
        "    x &= 0xFu;\n"
        "    uint16_t r = 0u;\n"
        "    for (unsigned int b = 0u; b < 4u; ++b) {\n"
        "        r = (uint16_t)(r | (((x >> b) & 1u) << (3u - b)));\n"
        "    }\n"
        "    return (uint16_t)(r & 0xFu);\n"
        "}\n\n"
        "/* Reverse the bits within each of the four nibbles of a 16-bit word. */\n"
        "static uint16_t rev_nibbles_word_%d(uint16_t w) {\n" % idx +
        "    uint16_t out = 0u;\n"
        "    for (unsigned int nib = 0u; nib < 4u; ++nib) {\n"
        "        uint16_t n4 = (uint16_t)((w >> (nib * 4u)) & 0xFu);\n"
        "        out = (uint16_t)(out | (rev_nibble_%d(n4) << (nib * 4u)));\n" % idx +
        "    }\n"
        "    return out;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Packed_%d p;\n" % idx +
        "    fill_%d(&p, seed, 0);\n" % idx +
        "    uint16_t packed = pack_word_%d(&p);\n" % idx +
        "    /* Pre/post stage: bit-reverse each nibble, then popcount the result. */\n"
        "    uint16_t rev = rev_nibbles_word_%d(packed);\n" % idx +
        "    unsigned int pc_rev = (unsigned int)popcount16_%d(rev);\n" % idx +
        "    unsigned int reverse_fold = "
        "(unsigned int)((rev ^ (rev >> 8)) & 0xFFu);\n"
        "    /* Parity filter pass: count nibbles of `packed` with odd popcount. */\n"
        "    unsigned int odd_nibbles = 0u;\n"
        "    for (unsigned int nib = 0u; nib < 4u; ++nib) {\n"
        "        uint16_t n4 = (uint16_t)((packed >> (nib * 4u)) & 0xFu);\n"
        "        if ((popcount16_%d(n4) & 1) != 0) odd_nibbles += 1u;\n" % idx +
        "    }\n"
        "    unsigned int weighted = (unsigned int)p.flag * %du "
        "+ (unsigned int)p.mode * %du + (unsigned int)p.level * %du "
        "+ (unsigned int)p.channel * %du;\n"
        % (w_flag, w_mode, w_level, w_channel) +
        "    /* All terms bounded (weighted < 2^14, pc_rev <= 16, odd_nibbles <= 4,\n"
        "     * reverse_fold <= 255)\n"
        "     * so no overflow per INT32-C. */\n"
        "    return (int)(8192u + (weighted << 4) + pc_rev * 97u "
        "+ odd_nibbles * 37u\n"
        "        + reverse_fold * 43u);\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the compact-bitfield fold with a second processing stage. It "
        "packs four seed-derived fields into an ISO C11 bit-field struct (6.7.2.1), "
        "reconstructs the packed word from the named members (independent of the "
        "implementation-defined bit order), then runs a pre/post stage -- "
        "rev_nibbles_word bit-reverses each 4-bit nibble of the word -- and popcounts "
        "the reversed word with the Kernighan hack on unsigned operands (SEI CERT "
        "INT13-C). A second filter pass counts the nibbles of the original word whose "
        "popcount is odd. A byte fold of the reversed value makes the reversal itself "
        "load-bearing rather than relying on its invariant popcount. Every field is masked to width so the words are <= 0xFFFF, "
        "popcounts <= 16 and odd_nibbles <= 4, and the weighted sum is bounded (weights "
        "<= 7, channel <= 255); all shifts/multiplies are by small constants, so per "
        "SEI CERT INT30-C/INT32-C (ISO C11 6.5) no signed overflow can occur. Distinct "
        "seeds give distinct folds, so the testbench discriminates against any "
        "constant-return stub." % idx
    )
    instruction = (
        "Implement int %s(int seed): pack four seed-derived fields into a 16-bit "
        "bit-field struct, bit-reverse each nibble of the reconstructed packed word and "
        "popcount the result, also count the nibbles with odd popcount, and return a "
        "fold of the weighted field sum with both quantities and a byte fold of the reversed word." % fn
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Compact Structs & Bitfields")


# --------------------------------------------------------------------------- #
# Level 2 -- array of compact records + two folded quantities.                #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, w_flag, w_mode, w_level, w_channel, n):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_59(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _c_struct_and_helpers(idx) +
        "int %s(int seed) {\n" % fn +
        "    Packed_%d recs[%d];\n" % (idx, n) +
        "    uint16_t xor_acc = 0u;\n"
        "    unsigned int pc_total = 0u;\n"
        "    unsigned int weighted_total = 0u;\n"
        "    /* Build an array of compact records and fold TWO quantities over it:\n"
        "     * a running XOR of the packed words and a popcount/weighted total. */\n"
        "    for (int k = 0; k < %d; ++k) {\n" % n +
        "        fill_%d(&recs[k], seed, k);\n" % idx +
        "        uint16_t packed = pack_word_%d(&recs[k]);\n" % idx +
        "        xor_acc = (uint16_t)(xor_acc ^ packed);\n"
        "        pc_total += (unsigned int)popcount16_%d(packed);\n" % idx +
        "        weighted_total += (unsigned int)recs[k].flag * %du "
        "+ (unsigned int)recs[k].mode * %du "
        "+ (unsigned int)recs[k].level * %du "
        "+ (unsigned int)recs[k].channel * %du;\n"
        % (w_flag, w_mode, w_level, w_channel) +
        "    }\n"
        "    unsigned int xor_pc = (unsigned int)popcount16_%d(xor_acc);\n" % idx +
        "    /* n <= 6, each weighted term < 2^14 so weighted_total < 2^17, and\n"
        "     * pc_total <= 6*16 = 96, xor_pc <= 16 -- all far inside int (INT32-C). */\n"
        "    return (int)(16384u + (weighted_total << 3) "
        "+ xor_pc * 211u + pc_total * 53u);\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array of %d compact ISO C11 bit-field records (6.7.2.1), one "
        "per seed-derived element, then folds TWO computed quantities over the array in "
        "a single pass: a running XOR of the reconstructed packed words (whose set bits "
        "are then popcounted with the Kernighan hack on unsigned operands, SEI CERT "
        "INT13-C) and a popcount/weighted-field total. Each packed word is reconstructed "
        "from the named members so it is independent of the implementation-defined bit "
        "order. Every field is masked to its declared width, so each packed word is "
        "<= 0xFFFF, xor_pc <= 16, and with at most 6 records each weighted term < 2^14 "
        "the weighted total < 2^17 and pc_total <= 96 -- all multiplies are by small "
        "constants, so per SEI CERT INT30-C/INT32-C (ISO C11 6.5) no signed overflow "
        "can occur. Distinct seeds give distinct folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d compact bit-field records "
        "from the seed, fold a running XOR of their packed words and a popcount/weighted "
        "total over the array, and return a combination of the XOR word's popcount, the "
        "popcount total, and the weighted total." % (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Compact Structs & Bitfields")


# --------------------------------------------------------------------------- #
# Level 3 -- one-arena linked list of compact records + recursive 2nd pass.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, w_flag, w_mode, w_level, w_channel, n, kbits):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_59(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_floor_mod(idx) +
        "typedef struct Packed_%d {\n" % idx +
        "    uint16_t flag    : 1;\n"
        "    uint16_t mode    : 3;\n"
        "    uint16_t level   : 4;\n"
        "    uint16_t channel : 8;\n"
        "} Packed_%d;\n\n" % idx +
        "typedef struct Node_%d {\n" % idx +
        "    Packed_%d rec;\n" % idx +
        "    struct Node_%d *next;\n" % idx +
        "} Node_%d;\n\n" % idx +
        "static int popcount16_%d(uint16_t w) {\n" % idx +
        "    int c = 0;\n"
        "    while (w != 0u) {\n"
        "        w &= (uint16_t)(w - 1u);\n"
        "        c += 1;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "static void fill_%d(Packed_%d *p, int seed, int k) {\n" % (idx, idx) +
        "    unsigned int s = floor_mod_%d(seed);\n" % idx +
        "    uint16_t base = (uint16_t)((s + (unsigned int)k * 37u) & 0xFFFFu);\n"
        "    p->flag    = (uint16_t)((base >> 0) & 0x1u);\n"
        "    p->mode    = (uint16_t)((base >> 1) & 0x7u);\n"
        "    p->level   = (uint16_t)((base >> 4) & 0xFu);\n"
        "    p->channel = (uint16_t)((base >> 8) & 0xFFu);\n"
        "}\n\n"
        "static uint16_t pack_word_%d(const Packed_%d *p) {\n" % (idx, idx) +
        "    return (uint16_t)(\n"
        "        ((uint16_t)p->flag & 0x1u)\n"
        "        | (((uint16_t)p->mode & 0x7u) << 1)\n"
        "        | (((uint16_t)p->level & 0xFu) << 4)\n"
        "        | (((uint16_t)p->channel & 0xFFu) << 8));\n"
        "}\n\n"
        "/* Recursive pass: sum popcounts of records sharing >= kbits with mask. */\n"
        "static int sum_shared_%d(const Node_%d *head, uint16_t mask, int kbits) {\n"
        % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_shared_%d(head->next, mask, kbits);\n" % idx +
        "    uint16_t w = pack_word_%d(&head->rec);\n" % idx +
        "    int shared = popcount16_%d((uint16_t)(w & mask));\n" % idx +
        "    if (shared >= kbits) return popcount16_%d(w) + rest;\n" % idx +
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *nodes = malloc(sizeof(Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    Node_%d *head = NULL;\n" % idx +
        "    for (int k = 0; k < %d; ++k) {\n" % n +
        "        fill_%d(&nodes[k].rec, seed, k);\n" % idx +
        "        nodes[k].next = head;\n"
        "        head = &nodes[k];\n"
        "    }\n"
        "    /* Pass 1: OR of every packed word forms the threshold mask. */\n"
        "    uint16_t mask = 0u;\n"
        "    for (const Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        mask = (uint16_t)(mask | pack_word_%d(&p->rec));\n" % idx +
        "    }\n"
        "    /* Retain alternating bit lanes so intersection is selective. */\n"
        "    mask = (uint16_t)(mask & 0x5555u);\n"
        "    /* Pass 2 (recursive): sum popcounts of records sharing >= %d bits. */\n" % kbits +
        "    unsigned int total = "
        "(unsigned int)sum_shared_%d(head, mask, %d);\n" % (idx, kbits) +
        "    unsigned int mask_pc = "
        "(unsigned int)popcount16_%d(mask);\n" % idx +
        "    free(nodes);\n"
        "    /* total <= n*16 = 96, mask_pc <= 16; only small constant multiplies\n"
        "     * so no overflow per INT32-C. */\n"
        "    return (int)(32768u + total * 17u + mask_pc * 257u);\n"
        "}\n"
    )
    reasoning = (
        "f_%d heap-allocates a singly-linked list of %d compact ISO C11 bit-field "
        "records (6.7.2.1) in one exact arena and makes two traversals. Pass 1 ORs every reconstructed "
        "packed word and retains alternating lanes from that aggregate as a selective threshold mask; a recursive pass 2 sums the popcounts of the "
        "records whose packed word shares at least %d set bits with that mask (shared "
        "bits computed as popcount(w & mask)). Each packed word is reconstructed from the "
        "named members so it is independent of the implementation-defined bit order, and "
        "every popcount uses the Kernighan hack on unsigned operands (SEI CERT INT13-C). "
        "Every field is masked to width, so each packed word and the mask are <= 0xFFFF, "
        "popcounts <= 16, and with at most 6 records the summed total <= 96 -- only small "
        "constant multiplies remain, so per SEI CERT INT30-C/INT32-C (ISO C11 6.5) no "
        "signed overflow can occur. The arena is freed on success and allocation failure "
        "returns -1 per SEI CERT MEM31-C, so there is no leak. Distinct seeds give distinct "
        "masks and totals, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, kbits)
    )
    instruction = (
        "Implement int %s(int seed): allocate one arena for a singly-linked list of %d compact "
        "bit-field records from the seed, OR all their packed words and retain alternating lanes as a threshold mask, "
        "then recursively sum the popcounts of the records whose packed word shares at "
        "least %d bits with the mask, and return a fold of that total with the mask's "
        "popcount (free the arena)." % (fn, n, kbits)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Compact Structs & Bitfields")


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps, topic):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 59 oracle seeds do not discriminate")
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
        "topic": topic,
    }


def gen_topic_59_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every compact-bitfield tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_59(seed, idx, complexity),
            discriminates_because=f"compact-bitfield-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_59.gen_tests = gen_topic_59_tests


def gen_topic_59_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified arithmetic, cast, and overflow negatives for bitfields."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_59(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_59(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: (
                    scale_entry_return_expressions(code, "f_%d" % idx)),
                "signed_overflow": (
                    _replace_topic_59_unsigned_magnitude_with_signed_scale),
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
            "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast",
            "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_59.gen_negatives = gen_topic_59_negatives
