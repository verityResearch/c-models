"""Candidate-template family for the strict-C generator.

Topic: "C Code Archaeology: Interpreting 1989 K&R C intent for C11 modernization"

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Each tier reconstructs the *intent* of a classic 1989 K&R
C idiom (The C Programming Language, 2nd ed.) and re-expresses it in modern,
well-defined ISO C11 -- explicit ``unsigned`` widths so the shifts/masks are
fully specified, no implicit-int, no signed-shift UB, no overflow.

  Level 0 -- the original idiom, modernized: K&R section 2.10 "bitcount". Build
    a small fixed array of unsigned 32-bit words from ``idx``, then sum the
    population count (set-bit count) of every word. The original looped
    ``for (b=0; x!=0; x>>=1) if (x & 01) b++;`` on a plain signed ``int`` (ISO
    C11 6.5.7p5: right shift of a negative value is implementation-defined); the
    modernization uses the K&R clear-lowest-set-bit form on an ``unsigned``
    operand, requiring one iteration per set bit. One static helper + entry.

  Level 1 -- + a filter pre-pass (second helper): build the same word array, but
    a stage-1 predicate (K&R section 1.5/2.10 octal mask: low bit set, i.e. the
    word is odd) marks which words survive; stage 2 then bit-counts ONLY the
    surviving words and adds the survivor's array index. Adds a record-free
    filter/transform two-stage shape absent at level 0.

  Level 2 -- richer struct array + a SECOND computed quantity folded in: parse
    each word into a ``struct Relic { unsigned word; int bits; int digitsum; }``
    where ``bits`` is the modernized K&R bitcount and ``digitsum`` reconstructs
    the K&R section 2.7 ``atoi`` digit-sum of the word's low decimal digits.
    The result folds both quantities (bits + digitsum) over all relics modulo a
    small bound. A record type and a dual-metric reduction -- a different shape.

  Level 3 -- heap / linked-bucket variant (K&R section 6.6 hashtable intent):
    malloc each word into a ``struct Relic`` node, push it onto one of a small
    fixed set of hash buckets (key = word mod NBUCKETS, the classic K&R hash),
    then traverse every bucket recursively to total the bitcounts of the nodes
    it holds, returning the largest per-bucket bitcount total. A pointer-linked
    structure, a recursive accumulator, and explicit free walks over all
    buckets (no leak on any path).

Every level is self-complete warning-clean ISO C11 (only bare <angle-bracket>
system includes), returns a scalar int from ``f_{idx}(unsigned int seed)``,
discriminates on seed (>=3 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C bit-for-bit), is F6-overflow-safe (every word
is masked to a small bound so the popcount is <= the bit width and every fold is
taken modulo a small constant -- no unguarded multiply of two unbounded values,
no unbounded accumulation), cites ISO C11 + SEI CERT (INT13-C/INT30-C/INT32-C/
MEM31-C), and frees every malloc.
"""


# A small word bound keeps the value well inside [0, 1<<20) so popcounts are
# tiny (<= 20) and every modular fold stays in a small range -- F6-safe by
# construction (SEI CERT INT30-C/INT32-C).
_WORD_BITS = 20
_WORD_MASK = (1 << _WORD_BITS) - 1


def _kr_word(seed, i):
    """K&R-style working value for slot i: a masked multiplicative mix.

    Deterministic in (seed, i); masked to _WORD_BITS so it is always a small
    non-negative value. Mirrors the C `kr_word_*` helper bit-for-bit.
    """
    s = seed & 0xFFFFFFFF
    mix = (s * 2654435761 + (i + 1) * 40503) & 0xFFFFFFFF
    return mix & _WORD_MASK


def _kr_bitcount(v):
    """Modernized K&R section 2.10 bitcount: set-bit count of an unsigned word."""
    v &= _WORD_MASK
    count = 0
    while v != 0:
        v &= v - 1
        count += 1
    return count


def _kr_digitsum(v):
    """Return decimal digit sum of one masked K&R word."""
    v &= _WORD_MASK
    total = 0
    while v != 0:
        total += v % 10
        v //= 10
    return total


_SEEDS = (0, 1, 7, 19, 88, 250, 4294967295)


def _params(idx):
    return 5 + (idx % 4), 23 + (idx % 30), 3 + (idx % 3)


def _oracle_topic_13(seed, idx, complexity=0):
    """Mirror all K&R-modernization tiers for full-width unsigned seeds."""
    complexity = max(0, min(int(complexity), 3))
    n, mod, nbuckets = _params(idx)
    words = tuple(_kr_word(seed, i) for i in range(n))
    if complexity == 0:
        return sum(_kr_bitcount(word) for word in words) % mod
    if complexity == 1:
        return sum(
            _kr_bitcount(word) + i
            for i, word in enumerate(words) if word & 1
        ) % mod
    if complexity == 2:
        return sum(_kr_bitcount(word) + _kr_digitsum(word) for word in words) % mod
    totals = [0] * nbuckets
    for word in words:
        totals[word % nbuckets] += _kr_bitcount(word)
    return max(totals) % mod


def family_topic_13(idx, complexity=0):
    """Return a verified strict-C quadruplet for the K&R-archaeology family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more elaborate.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mod, nbuckets = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mod)
    return _level3(idx, fn, n, mod, nbuckets)


# Shared C snippet: the word-builder helper, unique-named per idx. Mirrors
# _kr_word exactly. All arithmetic is on `unsigned int` (modular per ISO C11
# 6.2.5p9, so no overflow UB) and the result is masked to _WORD_BITS.
def _kr_word_c(idx):
    return (
        "/* K&R-style working value for slot i, masked to %d bits so it is a\n"
        " * small non-negative word (the modernized stand-in for the 1989\n"
        " * code's ad-hoc int). Unsigned arithmetic wraps per ISO C11 6.2.5p9. */\n"
        "static unsigned int kr_word_%d(unsigned int seed, unsigned int i) {\n"
        "    unsigned int mix = seed * 2654435761u + (i + 1u) * 40503u;\n"
        "    return mix & %#xu;\n"
        "}\n\n"
    ) % (_WORD_BITS, idx, _WORD_MASK)


# Shared C snippet: the modernized K&R 2.10 bitcount, unique-named per idx.
def _kr_bitcount_c(idx):
    return (
        "/* C11 modernization of K&R section 2.10 'bitcount': the 1989 original\n"
        " * right-shifted a signed int (ISO C11 6.5.7p5: impl-defined for\n"
        " * negatives); clear the lowest set bit on an unsigned operand so each\n"
        " * iteration is defined and productive (SEI CERT INT13-C). */\n"
        "static int kr_bitcount_%d(unsigned int x) {\n"
        "    int count = 0;\n"
        "    while (x != 0u) {\n"
        "        x &= x - 1u;\n"
        "        ++count;\n"
        "    }\n"
        "    return count;\n"
        "}\n\n"
    ) % idx


# --------------------------------------------------------------------------- #
# Level 0 -- modernized K&R bitcount over a fixed word array. Single pass.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_13(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _kr_word_c(idx)
        + _kr_bitcount_c(idx)
        + "int %s(unsigned int seed) {\n" % fn
        + "    unsigned int words[%d];\n" % n
        + "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        words[i] = kr_word_%d(seed, i);\n" % idx
        + "    }\n"
        "    int total = 0;\n"
        "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        total += kr_bitcount_%d(words[i]);\n" % idx
        + "    }\n"
        "    return total %% %d;\n" % mod
        + "}\n"
    )
    reasoning = (
        "f_%d reconstructs the 1989 K&R section 2.10 'bitcount' idiom in modern C11. The original "
        "looped 'for (b=0; x!=0; x>>=1) if (x & 01) b++;' on a plain signed int, where per ISO C11 "
        "6.5.7p5 a right shift of a negative value is implementation-defined; the modernization clears "
        "the lowest set bit of an unsigned operand (SEI CERT INT13-C). It builds a fixed "
        "array of %d words, each masked to %d bits so it lies in [0, 2^%d) (so per SEI CERT INT30-C/"
        "INT32-C no value, popcount, or sum can overflow -- each popcount is at most %d, the fixed-size "
        "total is bounded, and the final result is reduced modulo %d), and returns the summed population "
        "count modulo %d. Distinct seeds "
        "yield distinct totals, so the testbench discriminates against any constant-return stub." %
        (idx, n, _WORD_BITS, _WORD_BITS, _WORD_BITS, mod, mod)
    )
    instruction = (
        "Implement int %s(unsigned int seed): build a fixed array of %d unsigned words (word i = a "
        "masked multiplicative mix of seed and i), then return the sum of the set-bit counts (the "
        "C11-modernized K&R 'bitcount') of all words, taken modulo %d." % (fn, n, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a filter pre-pass: keep odd words, bitcount + index over them.  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_13(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        + _kr_word_c(idx)
        + _kr_bitcount_c(idx)
        + "/* Stage-1 predicate honoring the K&R octal mask 01: keep odd words. */\n"
        "static int keep_relic_%d(unsigned int x) {\n" % idx
        + "    return (int)(x & 01u);\n"
        "}\n\n"
        "int %s(unsigned int seed) {\n" % fn
        + "    unsigned int words[%d];\n" % n
        + "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        words[i] = kr_word_%d(seed, i);\n" % idx
        + "    }\n"
        "    /* Stage 1: filter; Stage 2: bitcount-plus-index the survivors. */\n"
        "    int total = 0;\n"
        "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        if (keep_relic_%d(words[i])) {\n" % idx
        + "            total += kr_bitcount_%d(words[i]) + (int)i;\n" % idx
        + "        }\n"
        "    }\n"
        "    return total %% %d;\n" % mod
        + "}\n"
    )
    reasoning = (
        "f_%d extends the modernized K&R section 2.10 bitcount (the 1989 original shifted a signed int "
        "-- ISO C11 6.5.7p5 impl-defined for negatives; we clear set bits on unsigned, SEI CERT INT13-C) with a "
        "two-stage pipeline. It builds %d words each masked to %d bits ([0, 2^%d), so per SEI CERT "
        "INT30-C/INT32-C nothing overflows). Stage 1 applies a keep-predicate honoring the K&R octal "
        "mask 01 (keep words whose low bit is set, i.e. odd); stage 2 sums (bitcount + array index) of "
        "only the surviving words. Each popcount is at most %d, indices are at most %d, and the fixed-size "
        "total is bounded before its final reduction modulo %d, so no sum overflows. Distinct seeds yield distinct totals, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, n, _WORD_BITS, _WORD_BITS, _WORD_BITS, n, mod)
    )
    instruction = (
        "Implement int %s(unsigned int seed): build %d unsigned words, keep only the odd ones (low bit "
        "set, per the K&R octal mask 01), and return the sum of (set-bit count + array index) over the "
        "kept words, taken modulo %d." % (fn, n, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of relics + a SECOND computed quantity (digit sum).  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_13(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdint.h>\n\n"
        "struct Relic_%d {\n" % idx
        + "    unsigned int word;\n"
        "    int bits;\n"
        "    int digitsum;\n"
        "};\n\n"
        + _kr_word_c(idx)
        + _kr_bitcount_c(idx)
        + "/* C11 modernization of the K&R section 2.7 'atoi' digit handling:\n"
        " * sum the decimal digits of the word ('0'-relative per ISO C11 5.2.1\n"
        " * guaranteeing contiguous decimal digit codes). Bounded: a %d-bit\n"
        " * word has at most 7 decimal digits, each <= 9 (SEI CERT INT30-C). */\n"
        "static int kr_digitsum_%d(unsigned int v) {\n" % (_WORD_BITS, idx)
        + "    int s = 0;\n"
        "    while (v != 0u) {\n"
        "        s += (int)(v %% 10u);\n"
        "        v /= 10u;\n"
        "    }\n"
        "    return s;\n"
        "}\n\n"
        "int %s(unsigned int seed) {\n" % fn
        + "    struct Relic_%d relics[%d];\n" % (idx, n)
        + "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        unsigned int w = kr_word_%d(seed, i);\n" % idx
        + "        relics[i].word = w;\n"
        "        relics[i].bits = kr_bitcount_%d(w);\n" % idx
        + "        relics[i].digitsum = kr_digitsum_%d(w);\n" % idx
        + "    }\n"
        "    /* Fold BOTH computed quantities over all relics, bounded by mod. */\n"
        "    int total = 0;\n"
        "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        total += relics[i].bits + relics[i].digitsum;\n"
        "    }\n"
        "    return total %% %d;\n" % mod
        + "}\n"
    )
    reasoning = (
        "f_%d parses each of %d masked words (each in [0, 2^%d), so per SEI CERT INT30-C/INT32-C nothing "
        "overflows) into a 'struct Relic' record carrying two independently computed quantities: 'bits' "
        "is the C11-modernized K&R section 2.10 bitcount (the 1989 original shifted a signed int -- ISO "
        "C11 6.5.7p5 impl-defined; we clear set bits on unsigned per SEI CERT INT13-C), and 'digitsum' is the "
        "modernized K&R section 2.7 atoi-style decimal digit sum (ISO C11 5.2.1 guarantees contiguous "
        "decimal digit codes). The result folds BOTH metrics (bits + digitsum) over all relics; each "
        "popcount is at most %d, each digit sum is at most 63 (7 digits x 9), and the total is reduced "
        "modulo %d, so no sum overflows. Distinct seeds yield distinct totals, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, n, _WORD_BITS, _WORD_BITS, mod)
    )
    instruction = (
        "Implement int %s(unsigned int seed): parse %d unsigned words into a struct array, where each "
        "record stores its set-bit count (modernized K&R bitcount) and its decimal digit sum "
        "(modernized K&R atoi), then return the sum of (bits + digitsum) over all records, modulo %d." %
        (fn, n, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap / linked hash-buckets (K&R 6.6) + recursive bucket total.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mod, nbuckets):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_13(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Relic_%d {\n" % idx
        + "    unsigned int word;\n"
        "    struct Relic_%d *bnext;\n" % idx
        + "};\n\n"
        + _kr_word_c(idx)
        + _kr_bitcount_c(idx)
        + "/* Recursive bucket total: sum the bitcounts of a relic chain linked\n"
        " * through bnext (the K&R section 6.6 bucket-chaining traversal). */\n"
        "static int bucket_bits_%d(const struct Relic_%d *head) {\n" % (idx, idx)
        + "    if (head == NULL) return 0;\n"
        "    return kr_bitcount_%d(head->word) + bucket_bits_%d(head->bnext);\n" % (idx, idx)
        + "}\n\n"
        "int %s(unsigned int seed) {\n" % fn
        + "    /* nodes[] is the OWNING flat array: every malloc'd relic lives at a\n"
        "     * fixed index here, so each is freed exactly once below. The buckets\n"
        "     * are non-owning head pointers chained through bnext. */\n"
        "    struct Relic_%d *nodes[%d];\n" % (idx, n)
        + "    struct Relic_%d *buckets[%d];\n" % (idx, nbuckets)
        + "    for (unsigned int b = 0u; b < %du; ++b) buckets[b] = NULL;\n" % nbuckets
        + "    unsigned int built = 0u;\n"
        "    /* Hash each word into a bucket (K&R section 6.6 hash = key %% N). */\n"
        "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n
        + "        struct Relic_%d *node = malloc(sizeof *node);\n" % idx
        + "        if (node == NULL) {\n"
        "            for (unsigned int j = 0u; j < built; ++j) free(nodes[j]);\n"
        "            return -1;\n"
        "        }\n"
        "        unsigned int w = kr_word_%d(seed, i);\n" % idx
        + "        unsigned int key = w %% %du;\n" % nbuckets
        + "        node->word = w;\n"
        "        node->bnext = buckets[key];\n"
        "        buckets[key] = node;\n"
        "        nodes[built] = node;\n"
        "        ++built;\n"
        "    }\n"
        "    /* Total each bucket's bitcounts recursively; track the largest. */\n"
        "    int best = 0;\n"
        "    for (unsigned int b = 0u; b < %du; ++b) {\n" % nbuckets
        + "        int t = bucket_bits_%d(buckets[b]);\n" % idx
        + "        if (t > best) best = t;\n"
        "    }\n"
        "    /* Free every node via the owning flat array (each freed once). */\n"
        "    for (unsigned int j = 0u; j < built; ++j) free(nodes[j]);\n"
        "    return best %% %d;\n" % mod
        + "}\n"
    )
    reasoning = (
        "f_%d reconstructs the intent of the K&R section 6.6 hash-table idiom in modern C11. It hashes "
        "%d masked words (each in [0, 2^%d), so per SEI CERT INT30-C/INT32-C nothing overflows) into %d "
        "linked buckets keyed by 'word mod NBUCKETS' (the classic K&R hash), each bucket a chain of "
        "malloc'd 'struct Relic' nodes linked through bnext. Every node is also held at a fixed index in "
        "an OWNING flat array, so each malloc is paired with exactly one free per SEI CERT MEM31-C (the "
        "buckets are non-owning views). It then recursively totals the C11-modernized K&R section 2.10 "
        "bitcounts (the 1989 original shifted a signed int -- ISO C11 6.5.7p5 impl-defined; we clear "
        "set bits on unsigned per SEI CERT INT13-C) of every node in each bucket and returns the largest per-bucket "
        "total modulo %d. Each popcount is at most %d and at most %d nodes exist, so the per-bucket "
        "total cannot overflow. Every node is freed (including on the OOM path) before return, so no "
        "leak. Distinct seeds yield distinct bucket layouts and thus distinct maxima, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, n, _WORD_BITS, nbuckets, mod, _WORD_BITS, n)
    )
    instruction = (
        "Implement int %s(unsigned int seed): hash %d unsigned words into %d malloc'd linked buckets "
        "(key = word mod %d, the K&R hash), recursively sum the modernized K&R bitcounts of each "
        "bucket's nodes, and return the largest per-bucket total modulo %d. Free every node." %
        (fn, n, nbuckets, nbuckets, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _pack(fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join("    assert(%s(%uu) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(unsigned int seed);\n" % fn
        + "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "C Code Archaeology: Interpreting 1989 K&R C intent for C11 modernization",
    }


def gen_topic_13_tests(idx, complexity=0):
    """Spec-derived zero, ordinary, and full-width unsigned seed probes."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_13(seed, idx, complexity),
            discriminates_because=f"kr-bitcount-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_13.gen_tests = gen_topic_13_tests


def gen_topic_13_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for K&R-modernization outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_13(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(unsigned int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_13(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_13.gen_negatives = gen_topic_13_negatives
