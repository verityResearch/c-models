"""Topic family: Low-Level Kernel/Embedded Logic -- DMA descriptor management.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped to 0..3). Each models managing a small ring of DMA transfer
descriptors -- a packed control word per descriptor giving a transfer length, a
buffer offset within a fixed DMA window, an interrupt-on-complete flag, a chain
flag and a channel id -- and returns a scalar int summarizing the ring.

  tier 0 -- baseline ring scan: synthesize a small array of descriptor control
            words from the seed, decode each (mask out length/offset/flags/
            channel), VALIDATE it against the DMA window, and return the total
            transfer length of the valid descriptors. One decode helper + the
            entry point; single forward pass.

  tier 1 -- + a coalesce pre-pass: tier 0 plus a SECOND helper that, before
            totalling, walks the decoded records and marks the chain-run
            TERMINATOR descriptors (the last descriptor of each contiguous chain
            run -- a real DMA fix-up point). The total then sums only the transfer
            length of the valid descriptors flagged as terminators, i.e. a filter
            driven by the pre-processed state.

  tier 2 -- per-channel accounting struct: decode into a record array, then fold a
            SECOND computed quantity -- per-channel byte counts in a small
            fixed-size accounting table (struct {channel, bytes}) -- and return a
            blended result combining the busiest channel's byte count with the
            count of valid descriptors. A richer data structure + a second
            reduction folded into the scalar.

  tier 3 -- heap-backed descriptor list + two passes: place every valid
            descriptor in one bounded arena linked as `struct Desc` nodes,
            traverse once to derive the mean transfer length, then recursively
            sum nodes at or below that mean before freeing the arena.

Every tier is self-complete warning-clean ISO C11 (only bare <angle-bracket>
system includes in code.c), entry fn f_{idx}(int seed) returning a scalar int,
discriminates on seed (>=4 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C bit-for-bit), is F6-overflow-safe (the seed is
immediately reduced by a floored modulo into a tiny domain, every field is a
masked sub-value, ring length and all sums are bounded by small fixed constants),
and frees every malloc.
"""

from functools import lru_cache


def family_topic_69(idx, complexity=0):
    """Return a verified strict-C quadruplet for the DMA-descriptor family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Ring/derivation constants, varied by idx so bodies are globally unique.
    n = 5 + (idx % 4)            # 5..8 descriptors in the ring
    lmul = 1 + (idx % 7)        # length stride 1..7
    ladd = idx % 11             # length offset 0..10
    omul = 2 + (idx % 5)        # offset stride 2..6
    oadd = idx % 9              # offset offset 0..8
    if complexity == 0:
        return _level0(idx, fn, n, lmul, ladd, omul, oadd)
    if complexity == 1:
        return _level1(idx, fn, n, lmul, ladd, omul, oadd)
    if complexity == 2:
        return _level2(idx, fn, n, lmul, ladd, omul, oadd)
    return _level3(idx, fn, n, lmul, ladd, omul, oadd)


# --------------------------------------------------------------------------- #
# Shared descriptor model. A descriptor control word is built so EVERY field is #
# a masked, bounded sub-value:                                                  #
#   length  : 12 bits, bounded to [0, 512) via a modular map                    #
#   offset  : 12 bits, 256-byte aligned, bounded to [0, 4096) by a modular map  #
#   irq     : bit 24                                                            #
#   chain   : bit 25                                                            #
#   channel : bits 26-31, bounded to [0, 4)                                     #
# The DMA window is 4096 bytes; a descriptor is valid iff length != 0 and       #
# offset + length <= 4096. Length is capped well under the window so the sum     #
# offset+length (<= 4095 + 511) cannot wrap uint32_t.                           #
# --------------------------------------------------------------------------- #
_WINDOW = 4096


def _make_word(seed, i, lmul, ladd, omul, oadd):
    """Build descriptor i's control word. Mirrors the C _desc_word_{idx} exactly.

    All sub-values are produced by floored modulo so the Python oracle matches
    C's truncated `%` for ANY seed sign (identical to `seed % m` for the family's
    positive seeds); F6-safe because every field lands in a small bounded range.
    """
    s = ((seed % 251) + 251) % 251           # base seed in [0, 251)
    length = (s * 2 + i * lmul + ladd) % 512  # [0, 512)
    offset = (((s + i * omul + oadd) % 16) * 256) % _WINDOW  # 256-aligned, [0,4096)
    irq = (s + i) % 2                          # 0/1
    chain = (s + i // 2) % 2                   # 0/1, two-descriptor runs
    channel = (s + i) % 4                      # [0, 4)
    word = (length & 0xFFF)
    word |= (offset & 0xFFF) << 12
    word |= (irq & 0x1) << 24
    word |= (chain & 0x1) << 25
    word |= (channel & 0x3F) << 26
    return word & 0xFFFFFFFF


def _decode(word):
    """Decode a control word into (length, offset, irq, chain, channel, valid)."""
    length = word & 0xFFF
    offset = (word >> 12) & 0xFFF
    irq = (word >> 24) & 0x1
    chain = (word >> 25) & 0x1
    channel = (word >> 26) & 0x3F
    valid = 1 if (length != 0 and (offset + length) <= _WINDOW) else 0
    return length, offset, irq, chain, channel, valid


def _topic_69_params(idx):
    """Return the bounded ring constants shared by every tier."""
    return (
        5 + (idx % 4), 1 + (idx % 7), idx % 11,
        2 + (idx % 5), idx % 9,
    )


def _topic_69_observation(seed, idx, *, validate_window=True):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n, lmul, ladd, omul, oadd = _topic_69_params(idx)
    records = [
        _decode(_make_word(seed, i, lmul, ladd, omul, oadd))
        for i in range(n)
    ]
    if not validate_window:
        records = [
            (*record[:5], int(record[0] != 0))
            for record in records
        ]
    valid_states = {bool(record[5]) for record in records}
    out0 = sum(record[0] for record in records if record[5])

    terminators = []
    coalesce_states = set()
    for i, record in enumerate(records):
        chain = bool(record[3])
        terminator = chain and (i + 1 >= n or not records[i + 1][3])
        terminators.append(terminator)
        if chain:
            coalesce_states.add(terminator)
    out1 = sum(record[0] for record, term in zip(records, terminators)
               if record[5] and term)

    bytes_by_channel = [0] * 4
    valid_count = 0
    for record in records:
        if record[5]:
            valid_count += 1
            bytes_by_channel[record[4] % 4] += record[0]
    busiest = 0
    busiest_states = set()
    for channel in range(1, 4):
        update = bytes_by_channel[channel] > bytes_by_channel[busiest]
        busiest_states.add(update)
        if update:
            busiest = channel
    out2 = bytes_by_channel[busiest] + valid_count * 7

    lengths = [record[0] for record in records if record[5]]
    mean = sum(lengths) // len(lengths) if lengths else 0
    mean_states = {length <= mean for length in lengths}
    out3 = sum(length for length in lengths if length <= mean)
    return (
        (out0, out1, out2, out3),
        (valid_states, coalesce_states, busiest_states, mean_states),
    )


def _oracle_topic_69(seed, idx, complexity=0):
    """Mirror the selected DMA-descriptor tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_69_observation(seed, idx)[0][tier]


def _oracle_topic_69_without_window_validation(seed, idx, complexity=0):
    """Mirror a decoder that admits nonzero descriptors outside the DMA window."""
    tier = max(0, min(int(complexity), 3))
    return _topic_69_observation(seed, idx, validate_window=False)[0][tier]


def _topic_69_branch_states(seed, idx):
    """Return validity, coalesce, busiest, and mean-filter states."""
    return _topic_69_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every DMA branch."""
    n, lmul, ladd, omul, oadd = _topic_69_params(idx)
    candidates = (-2147483648, 2147483647, *range(251))

    def has_out_of_window_descriptor(seed):
        return any(
            record[0] != 0 and record[1] + record[0] > _WINDOW
            for record in (
                _decode(_make_word(seed, i, lmul, ladd, omul, oadd))
                for i in range(n)
            )
        )

    window_witness = next(
        seed for seed in candidates
        if has_out_of_window_descriptor(seed)
        and all(
            _oracle_topic_69(seed, idx, tier)
            != _oracle_topic_69_without_window_validation(seed, idx, tier)
            for tier in range(4)
        )
    )
    chosen = [-2147483648, 2147483647]
    if window_witness not in chosen:
        chosen.append(window_witness)
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in chosen:
        outputs, branches = _topic_69_observation(seed, idx)
        for tier in range(4):
            branch_sets[tier].update(branches[tier])
            output_sets[tier].add(outputs[tier])
    for seed in candidates:
        if seed in chosen:
            continue
        outputs, branches = _topic_69_observation(seed, idx)
        useful = (
            any(not states <= branch_sets[tier]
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
        raise ValueError("topic 69 could not construct complete witnesses")

    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    if len(chosen) != 8:
        raise ValueError("topic 69 requires exactly eight witnesses")
    return tuple(chosen)


def _remove_topic_69_window_validation(source):
    """Remove exactly the DMA-window gate while retaining zero-length rejection."""
    replacements = (
        (
            "if (length == 0u || (offset + length) > 4096u) return 0;",
            "if (length == 0u) return 0;",
        ),
        (
            "length != 0u && (offset + length) <= 4096u",
            "length != 0u",
        ),
    )
    matches = sum(source.count(old) for old, _new in replacements)
    if matches != 1:
        raise ValueError("topic 69 expected exactly one DMA-window validation gate")
    for old, new in replacements:
        source = source.replace(old, new)
    offset_lines = [
        line for line in source.splitlines(keepends=True)
        if " ".join(line.strip().split())
        == "uint32_t offset = (word >> 12) & 0xFFFu;"
    ]
    if len(offset_lines) != 1:
        raise ValueError("topic 69 expected exactly one now-unused offset decode")
    source = source.replace(offset_lines[0], "", 1)
    return source


def _narrow_topic_69_public_result(source, complexity):
    """Narrow only the tier's successful DMA aggregate through one byte."""
    tier = max(0, min(int(complexity), 3))
    result_name = ("total", "total", "result", "acc")[tier]
    needle = "    return %s;\n" % result_name
    if source.count(needle) != 1:
        raise ValueError("topic 69 successful return is not unique")
    return source.replace(
        needle,
        "    return (int)(unsigned char)%s;\n" % result_name,
        1,
    )


def _c_seed_init(modulus=251):
    """Emit an entry-local INT_MIN-safe floor-mod map."""
    return (
        "    unsigned int s;\n"
        + "    if (seed >= 0) {\n"
        + "        s = (unsigned int)seed %% %du;\n" % modulus
        + "    } else {\n"
        + "        unsigned int magnitude = 0u - (unsigned int)seed;\n"
        + "        unsigned int rem = magnitude %% %du;\n" % modulus
        + "        s = rem == 0u ? 0u : %du - rem;\n" % modulus
        + "    }\n"
    )


def _c_descriptor_state_init(ladd, oadd):
    """Initialize proof-friendly descriptor-field cursors."""
    return (
        "    uint32_t next_length = s + s;\n"
        "    next_length += %du;\n" % ladd
        + "    while (next_length >= 512u) next_length -= 512u;\n"
        "    uint32_t offset_slot = s + %du;\n" % oadd
        + "    while (offset_slot >= 16u) offset_slot -= 16u;\n"
    )


def _c_descriptor_word(idx):
    """Pack the current cursor state and index-derived flag bits."""
    return (
        "        uint32_t word = _desc_word_%d(\n" % idx
        + "            next_length, offset_slot, (s + i) & 1u,\n"
        + "            (s + (i >> 1)) & 1u, (s + i) & 3u);\n"
    )


def _c_descriptor_state_advance(lmul, omul):
    """Advance the two bounded cursors without a product or remainder."""
    return (
        "        next_length += %du;\n" % lmul
        + "        if (next_length >= 512u) next_length -= 512u;\n"
        + "        offset_slot += %du;\n" % omul
        + "        if (offset_slot >= 16u) offset_slot -= 16u;\n"
    )


def _c_word_builder(idx, lmul, ladd, omul, oadd):
    """Emit a pack-only helper; field arithmetic stays in the entry point."""
    del lmul, ladd, omul, oadd
    return (
        "/* Build descriptor i's packed control word; every field is a bounded mask. */\n"
        "static uint32_t _desc_word_%d(uint32_t length, uint32_t offset_slot,\n"
        "                             uint32_t irq, uint32_t chain,\n"
        "                             uint32_t channel) {\n"
        "    uint32_t offset = offset_slot << 8;\n"
        "    uint32_t word = (length & 0xFFFu);\n"
        "    word |= (offset & 0xFFFu) << 12;\n"
        "    word |= (irq & 0x1u) << 24;\n"
        "    word |= (chain & 0x1u) << 25;\n"
        "    word |= (channel & 0x3Fu) << 26;\n"
        "    return word;\n"
        "}\n\n"
    ) % idx


# --------------------------------------------------------------------------- #
# Level 0 -- baseline ring scan: decode + validate + total valid length.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, lmul, ladd, omul, oadd):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_69(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "\n"
        + _c_word_builder(idx, lmul, ladd, omul, oadd) +
        "/* Decode + validate one word; return its transfer length if valid, else 0. */\n"
        "static int _valid_len_%d(uint32_t word) {\n" % idx +
        "    uint32_t length = word & 0xFFFu;\n"
        "    uint32_t offset = (word >> 12) & 0xFFFu;\n"
        "    if (length == 0u || (offset + length) > 4096u) return 0;\n"
        "    return (int)length;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned n = %du;\n" % n +
        _c_seed_init() +
        _c_descriptor_state_init(ladd, oadd) +
        "    int total = 0;\n"
        "    for (unsigned i = 0; i < n; ++i) {\n"
        + _c_descriptor_word(idx) +
        "        total += _valid_len_%d(word);\n" % idx +
        _c_descriptor_state_advance(lmul, omul) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models a DMA descriptor ring: it synthesizes %d packed 32-bit control words from the "
        "seed, each field produced by a modular map so length is bounded in [0, 512), offset is "
        "256-byte aligned in [0, 4096), and channel in [0, 4) -- per SEI CERT INT30-C/INT32-C no "
        "sub-value and no accumulated total (at most %d*511) can overflow int. Each word is decoded "
        "by masking every bit-field with its exact width on unsigned operands (no signed-shift UB, "
        "ISO C11 6.5.7) and validated against the 4096-byte DMA window: a descriptor is valid iff its "
        "length is non-zero and offset+length <= 4096 (the sum is at most 4095+511, far below "
        "UINT32_MAX, so the check cannot wrap, SEI CERT INT30-C). The function returns the total "
        "transfer length of the valid descriptors. Distinct seeds yield distinct totals, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): synthesize a ring of %d packed DMA descriptor control words from "
        "the seed (length, 256-aligned offset within a 4096-byte window, irq/chain flags, channel), "
        "validate each (length != 0 and offset+length <= 4096), and return the total transfer length "
        "of the valid descriptors." % (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a coalesce pre-pass that clears trailing chain flags, then a    #
# filtered total over descriptors still chain-linked.                          #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, lmul, ladd, omul, oadd):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_69(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "\n"
        + _c_word_builder(idx, lmul, ladd, omul, oadd) +
        "struct Rec_%d {\n" % idx +
        "    int length;\n"
        "    int chain;\n"
        "    int valid;\n"
        "    int term;\n"
        "};\n\n"
        "/* Coalesce pre-pass: flag the last descriptor of each contiguous chain run. */\n"
        "static void _coalesce_%d(struct Rec_%d *recs, unsigned n) {\n" % (idx, idx) +
        "    for (unsigned i = 0; i < n; ++i) {\n"
        "        if (recs[i].chain == 1) {\n"
        "            if (i + 1u >= n || recs[i + 1u].chain == 0) {\n"
        "                recs[i].term = 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned n = %du;\n" % n +
        _c_seed_init() +
        _c_descriptor_state_init(ladd, oadd) +
        "    struct Rec_%d recs[%d];\n" % (idx, n) +
        "    for (unsigned i = 0; i < n; ++i) {\n"
        + _c_descriptor_word(idx) +
        "        uint32_t length = word & 0xFFFu;\n"
        "        uint32_t offset = (word >> 12) & 0xFFFu;\n"
        "        uint32_t chain  = (word >> 25) & 0x1u;\n"
        "        recs[i].length = (int)length;\n"
        "        recs[i].chain  = (int)chain;\n"
        "        recs[i].valid  = (length != 0u && (offset + length) <= 4096u) ? 1 : 0;\n"
        "        recs[i].term   = 0;\n"
        + _c_descriptor_state_advance(lmul, omul) +
        "    }\n"
        "    _coalesce_%d(recs, n);\n" % idx +
        "    int total = 0;\n"
        "    for (unsigned i = 0; i < n; ++i) {\n"
        "        if (recs[i].valid && recs[i].term) total += recs[i].length;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d decodes a DMA descriptor ring of %d packed words into a `struct Rec` array (length, chain "
        "flag, validity), each field a bounded modular sub-value so per SEI CERT INT30-C/INT32-C no "
        "value and no total (at most %d*511) overflows int, then runs a two-stage pipeline. Stage 1 is "
        "a coalesce pre-pass that flags the chain-run TERMINATOR -- the last descriptor of every "
        "contiguous chain run (a chained descriptor not followed by another chained descriptor). "
        "Stage 2 totals the transfer length of only the valid descriptors flagged as terminators "
        "-- a filter driven by the pre-processed state. All masks are on unsigned "
        "operands (ISO C11 6.5.7, no signed-shift UB) and the window check offset+length <= 4096 "
        "cannot wrap. Distinct seeds yield distinct totals, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): decode a ring of %d DMA descriptors into records, run a coalesce "
        "pre-pass that flags the last descriptor of each contiguous chain run as a terminator, then "
        "return the total transfer length of the valid terminator descriptors." %
        (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- per-channel accounting table + a blended second quantity.         #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, lmul, ladd, omul, oadd):
    n_chan = 4  # channels in [0, 4)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_69(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "\n"
        + _c_word_builder(idx, lmul, ladd, omul, oadd) +
        "struct ChanAcct_%d {\n" % idx +
        "    int channel;\n"
        "    int bytes;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned n = %du;\n" % n +
        _c_seed_init() +
        _c_descriptor_state_init(ladd, oadd) +
        "    struct ChanAcct_%d acct[%d];\n" % (idx, n_chan) +
        "    for (int c = 0; c < %d; ++c) {\n" % n_chan +
        "        acct[c].channel = c;\n"
        "        acct[c].bytes = 0;\n"
        "    }\n"
        "    int valid_count = 0;\n"
        "    for (unsigned i = 0; i < n; ++i) {\n"
        + _c_descriptor_word(idx) +
        "        uint32_t length  = word & 0xFFFu;\n"
        "        uint32_t offset  = (word >> 12) & 0xFFFu;\n"
        "        uint32_t channel = (word >> 26) & 0x3Fu;\n"
        "        if (length != 0u && (offset + length) <= 4096u) {\n"
        "            ++valid_count;\n"
        "            acct[channel & 3u].bytes += (int)length;\n"
        "        }\n"
        + _c_descriptor_state_advance(lmul, omul) +
        "    }\n"
        "    int busiest = 0;\n"
        "    for (int c = 1; c < %d; ++c) {\n" % n_chan +
        "        if (acct[c].bytes > acct[busiest].bytes) busiest = c;\n"
        "    }\n"
        "    int result = acct[busiest].bytes;\n"
        "    for (int k = 0; k < 7; ++k) result += valid_count;\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d decodes a DMA descriptor ring of %d packed words and folds a SECOND computed quantity "
        "into the result via a per-channel accounting table -- a fixed array of `struct ChanAcct` "
        "{channel, bytes} over the %d channels. Each valid descriptor's transfer length is added to "
        "its channel's byte count and a valid-descriptor counter is incremented; every field is a "
        "bounded modular sub-value (length in [0, 512), channel in [0, 4)) so per SEI CERT "
        "INT30-C/INT32-C no per-channel total (at most %d*511) and no blended result can overflow int. "
        "It then selects the busiest channel (largest byte count, ties to the lowest index) and "
        "returns its byte count blended with seven times the valid count. Masks are on unsigned "
        "operands (ISO C11 6.5.7, no signed-shift UB) and the window check cannot wrap. Distinct seeds "
        "yield distinct blended results, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, n_chan, n)
    )
    instruction = (
        "Implement int %s(int seed): decode a ring of %d DMA descriptors, accumulate per-channel "
        "transfer-byte totals in a small accounting table over %d channels while counting valid "
        "descriptors, then return the busiest channel's byte total plus seven times the valid count." %
        (fn, n, n_chan)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap descriptor list + mean pass + recursive sum-at-or-below.     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, lmul, ladd, omul, oadd):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_69(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "\n"
        + _c_word_builder(idx, lmul, ladd, omul, oadd) +
        "struct Desc_%d {\n" % idx +
        "    int length;\n"
        "    struct Desc_%d *next;\n" % idx +
        "};\n\n"
        "/* Pass 2 (recursive): sum lengths that are at or below thresh. */\n"
        "static int _sum_le_%d(const struct Desc_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = _sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->length <= thresh) return head->length + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned n = %du;\n" % n +
        _c_seed_init() +
        _c_descriptor_state_init(ladd, oadd) +
        "    struct Desc_%d *arena = malloc(sizeof(struct Desc_%d[%d]));\n" % (idx, idx, n) +
        "    if (arena == NULL) return -1;\n"
        "    struct Desc_%d *head = NULL;\n" % idx +
        "    size_t used = 0U;\n"
        "    for (unsigned i = 0; i < n; ++i) {\n"
        + _c_descriptor_word(idx) +
        "        uint32_t length = word & 0xFFFu;\n"
        "        uint32_t offset = (word >> 12) & 0xFFFu;\n"
        "        if (length != 0u && (offset + length) <= 4096u) {\n"
        "            struct Desc_%d *node = &arena[used++];\n" % idx +
        "            node->length = (int)length;\n"
        "            node->next = head;\n"
        "            head = node;\n"
        "        }\n"
        + _c_descriptor_state_advance(lmul, omul) +
        "    }\n"
        "    if (head == NULL) { free(arena); return 0; }\n"
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Desc_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->length;\n"
        "        ++count;\n"
        "    }\n"
        "    int mean = 0;\n"
        "    while (sum >= count) {\n"
        "        sum -= count;\n"
        "        ++mean;\n"
        "    }\n"
        "    int acc = _sum_le_%d(head, mean);\n" % idx +
        "    free(arena);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d decodes a DMA descriptor ring of %d packed words and heap-allocates each VALID "
        "descriptor's transfer length into one bounded arena linked as `struct Desc` nodes (front insert). Every "
        "field is a bounded modular sub-value (length in [0, 512)) so per SEI CERT INT30-C/INT32-C "
        "neither a length, the bounded sum (at most %d*511), the mean, nor the final accumulator can "
        "overflow int. Pass 1 traverses the list totalling lengths to derive the integer mean (ISO "
        "C11 6.5.6 additive ops); a recursive Pass 2 sums every node whose length is at or below that "
        "mean. The arena is freed before return and allocation failure returns before ownership per "
        "SEI CERT MEM31-C. Masks are on unsigned operands (ISO C11 "
        "6.5.7, no signed-shift UB) and the window check cannot wrap. Distinct seeds yield distinct "
        "lists, means and sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): decode a ring of %d DMA descriptors, push each valid "
        "descriptor's transfer length into one heap arena linked as a list, compute the integer mean of "
        "the lengths, then return the sum of all lengths that are at or below that mean (freeing every "
        "node)." % (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #

def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 69 witnesses do not discriminate")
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
        "topic": "Low-Level Kernel/Embedded Logic: Direct Memory Access (DMA) descriptor management",
    }


def gen_topic_69_tests(idx, complexity=0):
    """Spec-derived int-boundary witnesses spanning every DMA branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_69(seed, idx, complexity),
            discriminates_because=f"dma-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_69.gen_tests = gen_topic_69_tests


def gen_topic_69_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified index, validation, and result-width DMA negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_69(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_69(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_input_validation": _remove_topic_69_window_validation,
                "type_unsafe_cast": lambda code: (
                    _narrow_topic_69_public_result(code, complexity)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_69_without_window_validation(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "missing_input_validation", "type_unsafe_cast"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_69.gen_negatives = gen_topic_69_negatives
