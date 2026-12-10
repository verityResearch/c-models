"""Topic family: Bit-level Hacks: Masking and Flags, complexity-tiered.

Four structurally DISTINCT skeletons (not just different constants), selected by
``complexity`` (0..3, clamped). Every tier stays squarely on the topic -- it is
all bitwise masking / flag manipulation over small unsigned flag-words built from
the seed -- but the CODE SHAPE escalates:

  complexity 0 -- compact multi-step routine: build a fixed array of flag-words
    from the seed, apply SET/CLEAR/TOGGLE masks to each word, then sum the
    population counts (Kernighan's clear-lowest-bit loop) of the masked words.
    Returns that scalar total. One helper + the entry point; single forward pass.

  complexity 1 -- tier 0 + a pre/post filter stage: a SECOND helper marks each
    masked word "kept" iff its low nibble has odd parity, and the popcounts of
    only the kept words are summed (filter -> reduce). Adds a predicate helper
    and a two-stage shape absent at tier 0.

  complexity 2 -- a richer per-word record + a second computed quantity folded
    into the result: for each masked word compute BOTH its popcount AND the
    length of its longest run of consecutive set bits, store them in a struct
    array, then return (sum of popcounts) XOR (max run length scaled). Two
    bit-level analyses composed into one struct-array reduction.

  complexity 3 -- heap / singly-linked list + two traversals (one recursive):
    allocate one node arena for the masked words, traverse once to XOR them into
    a combined parity mask, then recursively sum each word's Hamming distance
    from that combined mask. A pointer-linked structure, recursive accumulator,
    and one exact-arena free.

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(unsigned seed) returning a scalar int,
discriminating (>=4 asserts, >=2 distinct expected from a Python oracle that
EXACTLY mirrors the C bit-for-bit), and F6-overflow-safe: every flag-word is a
uint32_t (bitwise ops on unsigned are fully defined, never overflow -- ISO C11
6.2.5p9 / 6.5p4), the word count is a small fixed constant, popcounts are bounded
by 32, and all accumulators stay tiny. malloc (tier 3) is freed on every path.
"""

from functools import lru_cache

TOPIC = "Bit-level Hacks: Masking and Flags"


def family_topic_61(idx, complexity=0):
    """Return a verified strict-C quadruplet for the bit-masking/flags family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct code
        skeletons, progressively more complex.

    Returns:
      A dict {instruction, reasoning, code, testbench, topic}.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx constants. All masks/values stay in 32-bit unsigned range; the word
    # count is small and fixed, so every intermediate is provably bounded.
    n = 4 + (idx % 4)                 # 4..7 flag-words
    set_mask = (((1 + (idx % 13)) & ~0x8) | 0x100) & 0xFFFFFFFF
    clr_mask = (((1 + (idx * 7) % 17) & ~0x8) | 0x200) & 0xFFFFFFFF
    tog_mask = (1 + (idx * 5) % 11) & 0xFFFFFFFF   # bits to XOR
    base = (idx * 2654435761) & 0xFFFFFFFF         # Knuth multiplicative hash seed mix
    step = (1 + (idx % 9)) & 0xFFFFFFFF
    params = dict(idx=idx, fn=fn, n=n, set_mask=set_mask, clr_mask=clr_mask,
                  tog_mask=tog_mask, base=base, step=step)

    if complexity == 0:
        return _level0(**params)
    if complexity == 1:
        return _level1(**params)
    if complexity == 2:
        return _level2(**params)
    return _level3(**params)


# --------------------------------------------------------------------------- #
# Shared oracle helpers -- mirror the C bit-for-bit (everything mod 2**32).    #
# --------------------------------------------------------------------------- #
M32 = 0xFFFFFFFF


def _word_of(seed, i, base, step):
    """Build flag-word i from the seed, exactly as the C does (uint32_t math)."""
    return (((seed & M32) + base + (i & M32) * step) & M32)


def _masked(w, set_mask, clr_mask, tog_mask):
    """Apply SET (OR), CLEAR (AND ~), TOGGLE (XOR) masks, mirroring the C."""
    w = (w | set_mask) & M32
    w = (w & ((~clr_mask) & M32)) & M32
    w = (w ^ tog_mask) & M32
    return w


def _popcount(w):
    """Kernighan population count of a 32-bit word (mirrors the C loop)."""
    w &= M32
    c = 0
    while w != 0:
        w &= (w - 1)
        c += 1
    return c


def _max_run(w):
    """Length of the longest run of consecutive set bits (mirrors the C)."""
    w &= M32
    best = 0
    cur = 0
    for _ in range(32):
        if w & 1:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
        w >>= 1
    return best


def _topic_61_params(idx):
    return (
        4 + idx % 4,
        (((1 + idx % 13) & ~0x8) | 0x100) & M32,
        (((1 + (idx * 7) % 17) & ~0x8) | 0x200) & M32,
        (1 + (idx * 5) % 11) & M32,
        (idx * 2654435761) & M32,
        (1 + idx % 9) & M32,
    )


def _topic_61_words(seed, idx):
    n, set_mask, clr_mask, tog_mask, base, step = _topic_61_params(idx)
    return tuple(
        _masked(_word_of(seed, i, base, step), set_mask, clr_mask, tog_mask)
        for i in range(n)
    )


def _oracle_topic_61(seed, idx, complexity=0):
    """Mirror the selected masking-and-flags tier exactly."""
    tier = max(0, min(int(complexity), 3))
    words = _topic_61_words(seed, idx)
    if tier == 0:
        return sum(_popcount(word) for word in words)
    if tier == 1:
        return sum(
            _popcount(word) for word in words
            if _popcount(word & 0xF) % 2 == 1
        )
    if tier == 2:
        return sum(_popcount(word) for word in words) ^ (
            max(_max_run(word) for word in words) * 3
        )
    combined = 0
    for word in words:
        combined = (combined ^ word) & M32
    return sum(_popcount((word ^ combined) & M32) for word in words)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight full-width unsigned witnesses spanning parity filtering."""
    selected = [0, M32]
    candidates = tuple(range(1, 65)) + tuple(M32 - value for value in range(1, 33))

    def parity_partition(seed):
        return tuple(_popcount(word & 0xF) % 2 == 1 for word in _topic_61_words(seed, idx))

    output_cache = {}

    def outputs(seed):
        if seed not in output_cache:
            output_cache[seed] = tuple(
                _oracle_topic_61(seed, idx, tier) for tier in range(4)
            )
        return output_cache[seed]

    for wanted in (True, False):
        if not any(wanted in parity_partition(seed) for seed in selected):
            selected.append(next(seed for seed in candidates if wanted in parity_partition(seed)))
    unresolved = {
        tier for tier in range(4)
        if len({outputs(seed)[tier] for seed in selected}) < 2
    }
    while unresolved:
        existing = {
            tier: {outputs(seed)[tier] for seed in selected}
            for tier in unresolved
        }
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                outputs(seed)[tier] not in existing[tier]
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({outputs(seed)[tier] for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8 or {
        outcome for seed in selected for outcome in parity_partition(seed)
    } != {False, True}:
        raise ValueError("topic 61 seeds do not span parity branches")
    if any(
        len({outputs(seed)[tier] for seed in selected}) < 2
        for tier in range(4)
    ):
        raise ValueError("topic 61 seeds do not discriminate")
    return tuple(selected)


# Shared C snippet: a Kernighan popcount helper named uniquely per idx.
def _c_popcount_helper(idx):
    return (
        "/* Population count via Kernighan's clear-lowest-set-bit loop. */\n"
        "static int popcount_%d(uint32_t w) {\n" % idx +
        "    int c = 0;\n"
        "    while (w != 0u) {\n"
        "        w &= (w - 1u);\n"
        "        ++c;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
    )


# Shared C snippet: build masked word i into a local `uint32_t w`.
def _c_build_masked(set_mask, clr_mask, tog_mask, base, step):
    return (
        "        uint32_t w = (seed + %uu + (uint32_t)i * %uu);\n" % (base, step) +
        "        w |= %uu;            /* SET   */\n" % set_mask +
        "        w &= ~%uu;           /* CLEAR */\n" % clr_mask +
        "        w ^= %uu;            /* TOGGLE */\n" % tog_mask
    )


# --------------------------------------------------------------------------- #
# Level 0 -- build words, mask each, sum popcounts. Single forward pass.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, set_mask, clr_mask, tog_mask, base, step):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_61(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _c_popcount_helper(idx) +
        "int %s(unsigned seed_in) {\n" % fn +
        "    uint32_t seed = (uint32_t)seed_in;\n"
        "    int total = 0;\n"
        "    for (uint32_t i = 0u; i < %uu; ++i) {\n" % n +
        _c_build_masked(set_mask, clr_mask, tog_mask, base, step) +
        "        total += popcount_%d(w);\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit flag-words from the seed via a uint32_t hash mix, then to each word "
        "applies a SET (OR mask 0x%x), a CLEAR (AND with the complement of 0x%x) and a TOGGLE "
        "(XOR mask 0x%x) -- the canonical bit-masking idioms (ISO C11 6.5.10-6.5.12 bitwise AND/XOR/OR). "
        "All operands are unsigned, so per ISO C11 6.2.5p9 the operations wrap modulo 2^32 and can never "
        "exhibit signed-overflow UB (SEI CERT INT30-C is satisfied vacuously; no signed arithmetic occurs). "
        "It then sums the population counts (Kernighan's flags &= flags-1 clear-lowest-bit loop) of the "
        "masked words; each popcount is in [0,32] and the total over a fixed %d words is <= %d, far below "
        "INT_MAX (SEI CERT INT32-C). Distinct seeds yield distinct popcount totals, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, set_mask, clr_mask, tog_mask, n, 32 * n)
    )
    instruction = (
        "Implement int %s(unsigned seed): build %d 32-bit flag-words ((seed + 0x%x + i*%d) as uint32_t), "
        "apply SET (|=0x%x), CLEAR (&=~0x%x) and TOGGLE (^=0x%x) masks to each, then return the sum of "
        "their population counts." % (fn, n, base, step, set_mask, clr_mask, tog_mask)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + a parity-filter stage (predicate helper + two passes).   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, set_mask, clr_mask, tog_mask, base, step):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_61(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _c_popcount_helper(idx) +
        "/* Predicate: low-nibble has ODD parity (an odd number of set bits in bits 0..3). */\n"
        "static int keep_%d(uint32_t w) {\n" % idx +
        "    return (popcount_%d(w & 0xFu) & 1) != 0;\n" % idx +
        "}\n\n"
        "int %s(unsigned seed_in) {\n" % fn +
        "    uint32_t seed = (uint32_t)seed_in;\n"
        "    uint32_t words[%u];\n" % n +
        "    for (uint32_t i = 0u; i < %uu; ++i) {\n" % n +
        _c_build_masked(set_mask, clr_mask, tog_mask, base, step) +
        "        words[i] = w;\n"
        "    }\n"
        "    /* Filter -> reduce: sum popcounts of only the odd-parity-nibble words. */\n"
        "    int total = 0;\n"
        "    for (uint32_t i = 0u; i < %uu; ++i) {\n" % n +
        "        if (keep_%d(words[i])) {\n" % idx +
        "            total += popcount_%d(words[i]);\n" % idx +
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit flag-words from the seed and masks each with a SET (|0x%x), CLEAR "
        "(&~0x%x) and TOGGLE (^0x%x), all on unsigned operands so per ISO C11 6.2.5p9 the bitwise ops "
        "(6.5.10-6.5.12) wrap modulo 2^32 with no signed-overflow UB. It then runs a two-stage pipeline: "
        "stage 1 stores the masked words in an array; stage 2 applies a keep-predicate -- the low nibble "
        "(w & 0xF) must have ODD parity, computed as popcount(nibble) %% 2 -- and sums the population "
        "counts of only the kept words. Each popcount is in [0,32] and the kept-total over <= %d words is "
        "<= %d, far below INT_MAX (SEI CERT INT32-C; INT30-C vacuous, no signed arithmetic). Distinct "
        "seeds select different kept subsets and yield distinct totals, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, set_mask, clr_mask, tog_mask, n, 32 * n)
    )
    instruction = (
        "Implement int %s(unsigned seed): build %d masked 32-bit flag-words (SET |0x%x, CLEAR &~0x%x, "
        "TOGGLE ^0x%x), keep only the words whose low nibble has odd parity, and return the sum of the "
        "population counts of the kept words." % (fn, n, set_mask, clr_mask, tog_mask)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of (popcount, max_run); fold a second quantity in.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, set_mask, clr_mask, tog_mask, base, step):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_61(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _c_popcount_helper(idx) +
        "/* Longest run of consecutive set bits in a 32-bit word. */\n"
        "static int max_run_%d(uint32_t w) {\n" % idx +
        "    int best = 0;\n"
        "    int cur = 0;\n"
        "    for (int b = 0; b < 32; ++b) {\n"
        "        if (w & 1u) {\n"
        "            ++cur;\n"
        "            if (cur > best) best = cur;\n"
        "        } else {\n"
        "            cur = 0;\n"
        "        }\n"
        "        w >>= 1;\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "struct Stat_%d {\n" % idx +
        "    int pop;\n"
        "    int run;\n"
        "};\n\n"
        "int %s(unsigned seed_in) {\n" % fn +
        "    uint32_t seed = (uint32_t)seed_in;\n"
        "    struct Stat_%d stats[%u];\n" % (idx, n) +
        "    for (uint32_t i = 0u; i < %uu; ++i) {\n" % n +
        _c_build_masked(set_mask, clr_mask, tog_mask, base, step) +
        "        stats[i].pop = popcount_%d(w);\n" % idx +
        "        stats[i].run = max_run_%d(w);\n" % idx +
        "    }\n"
        "    /* Fold two bit-level quantities: sum of popcounts and the max run length. */\n"
        "    int pop_sum = 0;\n"
        "    int max_run = 0;\n"
        "    for (uint32_t i = 0u; i < %uu; ++i) {\n" % n +
        "        pop_sum += stats[i].pop;\n"
        "        if (stats[i].run > max_run) max_run = stats[i].run;\n"
        "    }\n"
        "    return pop_sum ^ (int)((unsigned int)max_run * 3u);\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit flag-words from the seed and masks each with a SET (|0x%x), CLEAR "
        "(&~0x%x) and TOGGLE (^0x%x) on unsigned operands, so per ISO C11 6.2.5p9 the bitwise ops "
        "(6.5.10-6.5.12) and the right shifts (6.5.7, well-defined on unsigned) never invoke UB. For each "
        "masked word it computes TWO bit-level analyses into a `struct Stat` record: the population count "
        "(Kernighan loop) and the longest run of consecutive set bits (a 32-iteration scan). It then folds "
        "both quantities -- (sum of popcounts) XOR (max run length * 3). pop_sum is in [0, %d] (32 per word "
        "over %d words) and max_run is in [0,32], so max_run*3 <= 96 and the XOR result fits easily in int "
        "(SEI CERT INT32-C; the only multiply is by the compile-time constant 3 with a value <= 32, so "
        "INT32-C cannot be violated; INT30-C vacuous, the bitwise math is unsigned). Distinct seeds yield "
        "distinct folds, so the testbench discriminates against any constant-return stub."
        % (idx, n, set_mask, clr_mask, tog_mask, 32 * n, n)
    )
    instruction = (
        "Implement int %s(unsigned seed): build %d masked 32-bit flag-words (SET |0x%x, CLEAR &~0x%x, "
        "TOGGLE ^0x%x), for each record its population count and its longest run of consecutive set bits, "
        "then return (sum of popcounts) XOR (max run length * 3)." % (fn, n, set_mask, clr_mask, tog_mask)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- one-arena linked list + two traversals (one recursive).           #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, set_mask, clr_mask, tog_mask, base, step):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_61(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_popcount_helper(idx) +
        "struct Node_%d {\n" % idx +
        "    uint32_t word;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Traversal 2 (recursive): sum popcount(word ^ combined) over all nodes. */\n"
        "static int sum_xor_%d(const struct Node_%d *head, uint32_t combined) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_xor_%d(head->next, combined);\n" % idx +
        "    return popcount_%d(head->word ^ combined) + rest;\n" % idx +
        "}\n\n"
        "int %s(unsigned seed_in) {\n" % fn +
        "    uint32_t seed = (uint32_t)seed_in;\n"
        "    struct Node_%d *nodes = "
        "malloc(sizeof(struct Node_%d[%u]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (uint32_t i = 0u; i < %uu; ++i) {\n" % n +
        _c_build_masked(set_mask, clr_mask, tog_mask, base, step) +
        "        nodes[i].word = w;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    /* Traversal 1: XOR every word into a combined parity mask. */\n"
        "    uint32_t combined = 0u;\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        combined ^= p->word;\n"
        "    }\n"
        "    /* Traversal 2 (recursive): sum popcount(word ^ combined) over the list. */\n"
        "    int total = sum_xor_%d(head, combined);\n" % idx +
        "    free(nodes);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 32-bit flag-words from the seed, masks each with a SET (|0x%x), CLEAR (&~0x%x) "
        "and TOGGLE (^0x%x) on unsigned operands -- so per ISO C11 6.2.5p9 the bitwise ops (6.5.10-6.5.12) "
        "wrap modulo 2^32 with no UB -- and links each masked word into one exact `struct Node` arena. "
        "It then makes two traversals: traversal 1 XORs every node's word into one combined "
        "parity mask; a RECURSIVE traversal 2 sums, over all nodes, the Hamming distance popcount(word ^ "
        "combined) -- how each word differs bit-for-bit from the XOR-fold. Each popcount is in [0,32] and "
        "the total over a fixed %d nodes is <= %d, far below INT_MAX (SEI CERT INT32-C; INT30-C vacuous, "
        "the bitwise math is unsigned). The arena is freed on success and allocation failure returns -1 "
        "per SEI CERT MEM31-C, so there is no leak. Distinct seeds yield distinct XOR-folds and "
        "distinct Hamming-distance totals, so the testbench discriminates against any constant-return stub."
        % (idx, n, set_mask, clr_mask, tog_mask, n, 32 * n)
    )
    instruction = (
        "Implement int %s(unsigned seed): build %d masked 32-bit flag-words (SET |0x%x, CLEAR &~0x%x, "
        "TOGGLE ^0x%x) into a one-arena singly-linked list, XOR them into a combined parity mask, then return the "
        "sum over all nodes of popcount(word ^ combined) (the Hamming distance of each word to the "
        "XOR-fold)." % (fn, n, set_mask, clr_mask, tog_mask)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 61 oracle seeds do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%uu) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(unsigned seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": TOPIC,
    }


def gen_topic_61_tests(idx, complexity=0):
    """Spec-derived unsigned seeds spanning every masking-and-flags tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_61(seed, idx, complexity),
            discriminates_because=f"masking-flags-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_61.gen_tests = gen_topic_61_tests


def gen_topic_61_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for masking and flags."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_61(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(unsigned seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_61(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={"wrong_arithmetic_op": lambda code: scale_entry_return_expressions(code, "f_%d" % idx)},
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_61.gen_negatives = gen_topic_61_negatives
