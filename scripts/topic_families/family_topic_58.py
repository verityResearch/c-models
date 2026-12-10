"""Bit-level Hacks: Endianness Detection & Conversion -- COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped internally). Every tier is on-topic: it builds a
small array of 32-bit words from the seed, byte-swaps them (little<->big endian
byte-layout conversion via shifts and masks -- a pure value transform, host
endianness independent), and folds the result into a scalar.

  tier 0 -- baseline: build an array of `n` 32-bit words from the seed, byte-swap
    each word (endianness conversion), and return the XOR-fold of the swapped
    words masked to a small modulus. One helper (bswap) + the entry point.

  tier 1 -- + a pre-pass detector + a post-pass filter: first classify each word
    as "palindromic under byte-swap" (a word equal to its own byte-swap), then
    byte-swap, then in a SECOND pass sum (mod) only the swapped words whose
    ORIGINAL was NOT a swap-palindrome. Adds a detector helper and a two-stage
    filter->fold shape absent at tier 0.

  tier 2 -- richer record + a second computed quantity: parse each word into a
    `struct Word {uint32_t orig, swapped; int hi_byte;}` record array, then fold
    TWO quantities -- the XOR of the swapped words AND the sum (mod) of the
    high-order bytes of the swapped words -- and combine them. A record type plus
    a second accumulator folded into the result.

  tier 3 -- one heap-allocated node arena + two traversals: link one
    `struct Node` per swapped word into a list, traverse once to total the low
    bytes (mod) deriving a threshold, then a recursive traversal sums (mod) the
    swapped words whose low byte is <= that threshold. A pointer-linked structure,
    a recursive accumulator, and one exact-arena free.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit), and F6-overflow-safe: the seed is mapped through a
floored modulo into [0, mod) (mod < 1000) before any arithmetic, byte-swap uses
only shifts/masks on uint32_t (no signed overflow, ISO C11 6.5.7), and every
fold is taken modulo a small constant so no accumulator can overflow. Every
malloc is paired with free on every path (tier 3). Deterministic in idx; the
word generator's multiplier/addend/modulus and the array length vary by idx so
bodies are globally unique.
"""

from functools import lru_cache


def family_topic_58(idx, complexity=0):
    """Return a verified strict-C quadruplet for the endianness-conversion family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 4 + (idx % 4)          # 4..7 words
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 11             # 0..10
    mod = 256                  # byte-width input ring; maskable without signed arithmetic
    fold_mod = 8192            # power-of-two fold ring; exact mask is 0x1FFF
    ctx = (idx, fn, n, mul, add, mod, fold_mod)
    if complexity == 0:
        return _level0(*ctx)
    if complexity == 1:
        return _level1(*ctx)
    if complexity == 2:
        return _level2(*ctx)
    return _level3(*ctx)


def _topic_58_word(seed, idx, position):
    """Build one word, including reachable swap-palindrome cases."""
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 256
    base = (((seed % mod) + mod) % mod + position * mul + add) % mod
    b0 = base % 256
    b1 = (base + 1) % 256
    b2 = (base + 2 + position) % 256
    b3 = (base + 3) % 256
    if base % 17 == 0:
        b2 = b1
        b3 = b0
    return ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0) & 0xFFFFFFFF


def _topic_58_bswap(value):
    value &= 0xFFFFFFFF
    return (
        ((value & 0x000000FF) << 24)
        | ((value & 0x0000FF00) << 8)
        | ((value & 0x00FF0000) >> 8)
        | ((value & 0xFF000000) >> 24)
    ) & 0xFFFFFFFF


def _topic_58_words(seed, idx):
    return tuple(_topic_58_word(seed, idx, i) for i in range(4 + (idx % 4)))


def _oracle_topic_58(seed, idx, complexity=0):
    """Mirror the selected endianness-conversion tier exactly."""
    tier = max(0, min(int(complexity), 3))
    fold_mod = 8192
    words = _topic_58_words(seed, idx)
    swapped = tuple(_topic_58_bswap(word) for word in words)
    if tier == 0:
        acc = 0
        for value in swapped:
            acc = (acc ^ (value % fold_mod)) % fold_mod
        return acc
    if tier == 1:
        acc = 0
        for word, value in zip(words, swapped):
            if word != value:
                acc = (acc + (value % fold_mod)) % fold_mod
        return acc
    if tier == 2:
        xacc = 0
        hacc = 0
        for value in swapped:
            xacc = (xacc ^ (value % fold_mod)) % fold_mod
            hacc = (hacc + ((value >> 24) & 0xFF)) % fold_mod
        return (xacc + hacc) % fold_mod
    low_bytes = tuple(value & 0xFF for value in reversed(swapped))
    threshold = sum(low_bytes) // len(low_bytes)
    acc = 0
    for value in reversed(swapped):
        if (value & 0xFF) <= threshold:
            acc = (acc + (value % fold_mod)) % fold_mod
    return acc


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses spanning palindrome and threshold branches."""
    selected = [-2147483648, 2147483647, -(idx % 11)]
    for seed in range(-17, 18):
        if seed not in selected and len(selected) < 8:
            selected.append(seed)

    def palindrome_partition(seed):
        return tuple(word == _topic_58_bswap(word) for word in _topic_58_words(seed, idx))

    def threshold_partition(seed):
        swapped = tuple(_topic_58_bswap(word) for word in _topic_58_words(seed, idx))
        threshold = sum(value & 0xFF for value in swapped) // len(swapped)
        return tuple((value & 0xFF) <= threshold for value in swapped)

    if not all(
        {outcome for seed in selected for outcome in partition(seed)} == {False, True}
        for partition in (palindrome_partition, threshold_partition)
    ):
        raise ValueError("topic 58 seeds do not span required branches")
    if any(
        len({_oracle_topic_58(seed, idx, tier) for seed in selected}) < 2
        for tier in range(4)
    ):
        raise ValueError("topic 58 seeds do not discriminate")
    return tuple(selected)


def _emit_word_to_array(mul, add, mod):
    """Shared C snippet: compute word i from seed into `w` (uint32_t).

    Mirrors word_val: a base byte in [0, mod) packed across all four byte lanes
    via shifts/masks (uint32_t, ISO C11 6.5.7 -- no signed overflow)."""
    if mod != 256:
        raise ValueError("topic 58 requires the byte-width input ring")
    return (
        "        unsigned int base = ((unsigned int)seed + "
        "(unsigned int)i * %du + %du) & 0xFFu;\n" % (mul, add) +
        "        uint32_t b0 = (uint32_t)base;\n"
        "        uint32_t b1 = (uint32_t)((base + 1u) & 0xFFu);\n"
        "        uint32_t b2 = (uint32_t)((base + 2u + "
        "(unsigned int)i) & 0xFFu);\n"
        "        uint32_t b3 = (uint32_t)((base + 3u) & 0xFFu);\n"
        "        unsigned int phase17 = base;\n"
        "        while (phase17 >= 17u) phase17 -= 17u;\n"
        "        if (phase17 == 0u) { b2 = b1; b3 = b0; }\n"
        "        uint32_t w = (b3 << 24) | (b2 << 16) | (b1 << 8) | b0;\n"
    )


def _bswap_c(idx):
    """Shared C helper: byte-swap a uint32_t (endianness conversion, value form)."""
    return (
        "/* Reverse the byte order of a 32-bit value (little<->big endian byte\n"
        "   layout) using only shifts and masks -- a pure value transform that is\n"
        "   identical on every host regardless of native endianness. */\n"
        "static uint32_t bswap_%d(uint32_t v) {\n" % idx +
        "    uint32_t b0 = (v & 0x000000FFu) << 24;\n"
        "    uint32_t b1 = (v & 0x0000FF00u) << 8;\n"
        "    uint32_t b2 = (v & 0x00FF0000u) >> 8;\n"
        "    uint32_t b3 = (v & 0xFF000000u) >> 24;\n"
        "    return b0 | b1 | b2 | b3;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: build words, byte-swap each, XOR-fold (mod). One pass.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, fold_mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_58(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _bswap_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    uint32_t acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_word_to_array(mul, add, mod) +
        "        uint32_t sw = bswap_%d(w);\n" % idx +
        "        acc = (acc ^ (sw & %du)) & %du;\n"
        % (fold_mod - 1, fold_mod - 1) +
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit words from the seed (the seed is reduced to [0, %d) by a floored modular map, "
        "mod < 1000, so every derived byte is in [0,256) and packs cleanly into the four byte lanes), reverses "
        "each word's byte order with bswap (shifts/masks on a uint32_t, a pure value transform that is host-"
        "endianness independent per ISO C11 6.5.7 -- no UB, no signed overflow), then XOR-folds the swapped "
        "words each reduced modulo %d. Per SEI CERT INT30-C/INT32-C the modular fold keeps the accumulator in "
        "[0, %d) so no overflow can occur. Distinct seeds yield distinct swapped folds, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, fold_mod, fold_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d 32-bit words from the seed, reverse each word's byte order "
        "(little<->big endian conversion via shifts/masks), and return the XOR-fold of the swapped words, "
        "each reduced modulo %d." % (fn, n, fold_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Endianness Detection & Conversion")


# --------------------------------------------------------------------------- #
# Level 1 -- detector pre-pass + filter post-pass (two-stage pipeline).        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, fold_mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_58(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _bswap_c(idx) +
        "/* Detector: a word is a swap-palindrome iff it equals its own byte-swap\n"
        "   (the same bytes on a little- and a big-endian host). */\n"
        "static int is_swap_palindrome_%d(uint32_t v) {\n" % idx +
        "    return v == bswap_%d(v);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    uint32_t words[%d];\n" % n +
        "    int palin[%d];\n" % n +
        "    /* Stage 1: build the words and run the swap-palindrome detector. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_word_to_array(mul, add, mod) +
        "        words[i] = w;\n"
        "        palin[i] = is_swap_palindrome_%d(w);\n" % idx +
        "    }\n"
        "    /* Stage 2: sum (mod) the swapped words whose original is NOT a palindrome. */\n"
        "    uint32_t acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (!palin[i]) {\n"
        "            uint32_t sw = bswap_%d(words[i]);\n" % idx +
        "            acc = (acc + (sw & %du)) & %du;\n"
        % (fold_mod - 1, fold_mod - 1) +
        "        }\n"
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a two-stage endianness pipeline. Stage 1 builds %d 32-bit words from the seed (reduced to "
        "[0, %d) by a floored modular map, mod < 1000, so every byte lane is in [0,256)) and a detector marks "
        "each word that is a swap-palindrome -- a word equal to its own byte-swap, i.e. byte-identical on a "
        "little- and a big-endian host. Stage 2 byte-swaps and sums (modulo %d) only the words whose original "
        "was NOT a palindrome. bswap is shifts/masks on a uint32_t (ISO C11 6.5.7 -- host-endianness independent, "
        "no UB), and the modular fold keeps the accumulator in [0, %d) so per SEI CERT INT30-C/INT32-C no "
        "overflow occurs. Both fixed-size arrays have automatic storage, so no allocation can fail or leak. Distinct seeds "
        "yield distinct filtered folds, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, fold_mod, fold_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d 32-bit words from the seed, detect which equal their own "
        "byte-swap (swap-palindromes), then return the sum modulo %d of the byte-swapped non-palindromic "
        "words." % (fn, n, fold_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Endianness Detection & Conversion")


# --------------------------------------------------------------------------- #
# Level 2 -- struct record + a SECOND computed quantity folded in.             #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, fold_mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_58(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _bswap_c(idx) +
        "struct Word_%d {\n" % idx +
        "    uint32_t orig;\n"
        "    uint32_t swapped;\n"
        "    int hi_byte;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Word_%d *recs = "
        "malloc(sizeof(struct Word_%d[%d]));\n" % (idx, idx, n) +
        "    if (recs == NULL) return -1;\n"
        "    /* Build the record array: original word, its byte-swap, and the swap's high byte. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_word_to_array(mul, add, mod) +
        "        recs[i].orig = w;\n"
        "        recs[i].swapped = bswap_%d(w);\n" % idx +
        "        recs[i].hi_byte = (int)((recs[i].swapped >> 24) & 0xFFu);\n"
        "    }\n"
        "    /* Quantity A: XOR-fold of the swapped words (mod). */\n"
        "    uint32_t xacc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        xacc = (xacc ^ (recs[i].swapped & %du)) & %du;\n"
        % (fold_mod - 1, fold_mod - 1) +
        "    }\n"
        "    /* Quantity B: sum (mod) of the high bytes of the swapped words. */\n"
        "    uint32_t hacc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        hacc = (hacc + (uint32_t)recs[i].hi_byte) & %du;\n"
        % (fold_mod - 1) +
        "    }\n"
        "    free(recs);\n"
        "    /* Combine the two folded quantities. */\n"
        "    uint32_t result = (xacc + hacc) & %du;\n"
        % (fold_mod - 1) +
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit words from the seed (reduced to [0, %d) by a floored modular map, mod < 1000, "
        "so every byte lane is in [0,256)) into a `struct Word` record array holding each word's original "
        "value, its byte-swap, and the high byte of the swap. It then folds TWO quantities: quantity A is the "
        "XOR-fold of the swapped words (each reduced modulo %d) and quantity B is the sum (modulo %d) of the "
        "swapped words' high bytes; the two are combined modulo %d. bswap is shifts/masks on a uint32_t (ISO "
        "C11 6.5.7 -- host-endianness independent, no UB) and every accumulator stays in [0, %d) so per SEI "
        "CERT INT30-C/INT32-C no overflow occurs. The malloc'd record array is freed before return per SEI "
        "CERT MEM31-C. Distinct seeds yield distinct combined folds, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, mod, fold_mod, fold_mod, fold_mod, fold_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d 32-bit words from the seed into a struct array recording each "
        "word, its byte-swap, and the swap's high byte; return (modulo %d) the XOR-fold of the swapped words "
        "combined with the sum of their high bytes." % (fn, n, fold_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Endianness Detection & Conversion")


# --------------------------------------------------------------------------- #
# Level 3 -- one node arena + two traversals + recursive accumulator.         #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, fold_mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_58(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _bswap_c(idx) +
        "struct Node_%d {\n" % idx +
        "    uint32_t value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Traversal 1: mean of the nodes' low bytes mod %d (0 for an empty list). */\n" % fold_mod +
        "static int low_byte_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    uint32_t sum = 0;\n"
        "    size_t count = 0u;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum = (sum + (cur->value & 0xFFu)) & %du;\n"
        % (fold_mod - 1) +
        "        ++count;\n"
        "    }\n"
        "    if (count == 0u) return 0;\n"
        "    return (int)(sum / (uint32_t)count);\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum (mod) values whose low byte is <= thresh. */\n"
        "static uint32_t sum_low_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    uint32_t rest = sum_low_le_%d(head->next, thresh);\n" % idx +
        "    if ((int)(head->value & 0xFFu) <= thresh) {\n"
        "        return (rest + (head->value & %du)) & %du;\n"
        % (fold_mod - 1, fold_mod - 1) +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *nodes = "
        "malloc(sizeof(struct Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_word_to_array(mul, add, mod) +
        "        uint32_t sw = bswap_%d(w);\n" % idx +
        "        nodes[i].value = sw;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    int thresh = low_byte_mean_%d(head);\n" % idx +
        "    uint32_t total = sum_low_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return (int)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit words from the seed (reduced to [0, %d) by a floored modular map, mod < 1000, "
        "so every byte lane is in [0,256)), byte-swaps each (bswap: shifts/masks on a uint32_t, ISO C11 6.5.7 "
        "-- host-endianness independent, no UB) and links the swapped value into one exact node arena "
        "list. It then makes two traversals: traversal 1 totals the nodes' low bytes modulo %d (so the sum "
        "stays in [0, %d)) and derives the integer mean as a threshold, and a recursive traversal 2 sums "
        "modulo %d the swapped values whose low byte is at most that threshold. Every accumulator is reduced "
        "modulo %d so per SEI CERT INT30-C/INT32-C no overflow occurs. The arena is freed on the normal path "
        "and allocation failure returns -1 per SEI CERT MEM31-C. Distinct seeds yield distinct lists and thresholds and thus "
        "distinct sums, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, fold_mod, fold_mod, fold_mod, fold_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d 32-bit words from the seed, byte-swap each and push it onto a "
        "linked list, compute the integer mean (mod %d) of the nodes' low bytes, then return the sum (mod %d) "
        "of the swapped values whose low byte is at most that mean." % (fn, n, fold_mod, fold_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Bit-level Hacks: Endianness Detection & Conversion")


def _pack(idx, fn, code, reasoning, instruction, seeds, exps, topic):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 58 oracle seeds do not discriminate")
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
        "topic": topic,
    }


def gen_topic_58_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every endianness tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_58(seed, idx, complexity),
            discriminates_because=f"endianness-conversion-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_58.gen_tests = gen_topic_58_tests


def gen_topic_58_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified arithmetic and narrowing negatives for endianness conversion."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_58(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_58(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={"wrong_arithmetic_op": lambda code: scale_entry_return_expressions(code, "f_%d" % idx)},
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_58.gen_negatives = gen_topic_58_negatives
