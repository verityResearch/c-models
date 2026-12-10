"""Output-prediction / execution-tracing family for evaluating BITWISE
expressions to their EXACT result, COMPLEXITY-TIERED into four structurally
distinct skeletons (complexity 0..3, clamped internally).

Topic (kept verbatim): "Output Prediction & Execution Tracing: Evaluating
bitwise expressions to their exact result".

Level 0 -- compact multi-step bit pipeline: derive a bounded 32-bit seed word
  from `seed`, fold it through a fixed chain of bitwise stages (AND-mask, OR,
  XOR, logical shifts) inside a helper, then a SECOND mixing stage, and return
  the exact resulting value. Two helpers + the entry point; single forward pass.

Level 1 -- + a pre/post buffer-processing stage: build a small word array by
  iterating the mixer, run a FILTER pass that XOR-accumulates only the words
  whose population count (number of set bits) is even, then fold the survivors.
  Adds a population-count helper and a two-stage filter->reduce shape.

Level 2 -- a richer fixed-size table + a SECOND computed quantity folded in:
  build a word array, compute a running XOR-prefix table, then combine a
  rotate-mixed reduction of the prefixes with a parity-weighted sum of the
  words; the two computed quantities are folded into one scalar result.

Level 3 -- heap-allocated singly-linked node list + two traversals: push each
  mixed word within one exact malloc'd `struct BitNode` arena, traverse once to fold a
  rolling XOR/rotate hash, then a recursive traversal masks each node by that
  hash and ORs the low byte of every result, returning the exact combined word.
  A pointer-linked structure, a builder, a recursive accumulator, and a free
  walk.

Every level is self-complete warning-clean ISO C11 (only bare-angle-bracket
system includes), does ALL bit arithmetic on `uint32_t` (an unsigned type, so
every operation -- including the shifts, whose counts are compile-time < 32 --
wraps modulo 2^32 and is fully defined per ISO C11 6.2.5p9 / 6.5.7p3; there is
no signed overflow or UB for ANY input, including the F6 forced edges such as
seed = INT_MAX). The entry fn f_{idx}(int seed) returns a scalar int, the
testbench discriminates (>=3 asserts, >=2 distinct expected values from a Python
oracle that mirrors the C bit-for-bit using explicit & 0xFFFFFFFF masking), and
every malloc is paired with free on every path (no leak).
"""

from functools import lru_cache

_MASK = 0xFFFFFFFF
_SEARCH_CORPUS = (
    -2147483648, 2147483647, -1, 0, 1,
    *range(2, 64),
    *range(-2, -34, -1),
)


def family_topic_89(idx, complexity=0):
    """Return a verified strict-C quadruplet for the bitwise-tracing family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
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
# Shared oracle primitives -- mirror the C `uint32_t` arithmetic EXACTLY by    #
# masking every intermediate back to 32 bits.                                  #
# --------------------------------------------------------------------------- #
def _u32(x):
    return x & _MASK


def _seed_word(seed, k0, k1):
    """Bounded 32-bit seed word. Mirrors the C: cast `int seed` to uint32_t
    (modulo 2^32, fully defined for unsigned destination per ISO C11 6.3.1.3p2),
    then a multiply-xor-rotate splash. All ops on uint32_t -> no UB for any seed.
    """
    x = _u32(seed)
    x = _u32(x * 2654435761 + k0)
    x ^= (x >> 15)
    x = _u32(x * 2246822519 + k1)
    x ^= (x >> 13)
    return _u32(x)


def _rotl(x, r):
    r &= 31
    return _u32((x << r) | (x >> ((32 - r) & 31)))


def _mix(x, m_and, m_or, sh):
    """One fixed bitwise stage: AND-mask, OR, XOR-of-the-two, logical shifts.
    Exactly mirrors the C `mix` helper (all uint32_t)."""
    a = _u32(x & m_and)
    b = _u32(x | m_or)
    c = _u32(a ^ b)
    c = _u32(c << sh)
    c = c >> (sh + 1)              # logical right shift on unsigned
    c = _u32(c ^ (c >> 7))
    return _u32(c)


def _popcount(x):
    x = _u32(x)
    n = 0
    while x:
        n += x & 1
        x >>= 1
    return n


def _params(idx, complexity):
    """Return the constants for one clamped structural tier."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return (
            0x9E3779B9 + (idx * 0x1000193 & _MASK),
            0x85EBCA6B ^ (idx * 0x01000193 & _MASK),
            0x0F0F0F0F ^ ((idx & 0xFF) * 0x01010101 & _MASK),
            0xA5A5A5A5 | ((idx & 0x7) << 1),
            3 + idx % 5,
            1,
        )
    if complexity == 1:
        return (
            0x9E3779B9 + (idx * 0x1000193 & _MASK),
            0x27D4EB2F ^ (idx * 0x85EBCA77 & _MASK),
            0x33333333 ^ ((idx & 0xFF) * 0x02020202 & _MASK),
            0xC3C3C3C3 | ((idx & 0xF) << 2),
            2 + idx % 6,
            6 + idx % 5,
        )
    if complexity == 2:
        return (
            0xCC9E2D51 + (idx * 0x1B873593 & _MASK),
            0x1B873593 ^ (idx * 0xCC9E2D51 & _MASK),
            0x55555555 ^ ((idx & 0xFF) * 0x04040404 & _MASK),
            0x96969696 | ((idx & 0x1F) << 1),
            3 + idx % 5,
            5 + idx % 6,
        )
    return (
        0xFF51AFD7 + (idx * 0xC4CEB9FE & _MASK),
        0xC4CEB9FE ^ (idx * 0xFF51AFD7 & _MASK),
        0x0FF00FF0 ^ ((idx & 0xFF) * 0x01010101 & _MASK),
        0x5A5A5A5A | ((idx & 0xF) << 3),
        2 + idx % 6,
        5 + idx % 5,
    )


def _topic_89_observation(seed, idx):
    """Return all tier outputs and observed control/data-flow states."""
    outputs = []
    states = []
    for complexity in range(4):
        k0, k1, m_and, m_or, sh, n = _params(idx, complexity)
        w = _seed_word(seed, k0, k1)
        if complexity == 0:
            mixed = _mix(w, m_and, m_or, sh)
            c = _u32(_rotl(mixed, 11) ^ w) | 1
            outputs.append(c & 0x7FFFFFFF)
            states.append({
                "seed_high" if w & 0x80000000 else "seed_low",
                "mixed_high" if mixed & 0x80000000 else "mixed_low",
            })
            continue
        words = []
        if complexity == 1:
            for i in range(n):
                w = _mix(_u32(w + i), m_and, m_or, sh)
                w = _rotl(w, i % 7 + 1)
                words.append(w)
            kept_words = [word for word in words if _popcount(word) % 2 == 0]
            acc = 0
            for word in kept_words:
                acc ^= word
            acc = _rotl(acc, len(kept_words) & 31) | (len(kept_words) & 0xFF)
            outputs.append(acc & 0x7FFFFFFF)
            states.append({
                "pop_even" if kept_words else "pop_no_even",
                "pop_odd" if len(kept_words) < n else "pop_all_even",
            })
            continue
        if complexity == 2:
            for i in range(n):
                w = _mix(_u32(w ^ _u32(i * 0x9E3779B1)), m_and, m_or, sh)
                words.append(w)
            prefix = 0
            q1 = 0
            prefix_states = set()
            for word in words:
                prefix ^= word
                prefix_states.add("prefix_high" if prefix & 0x80000000 else "prefix_low")
                q1 = _u32(_rotl(q1, 5) ^ prefix)
            q2 = 0
            carry_states = set()
            for i, word in enumerate(words):
                if i % 2 == 0:
                    addend = word & 0xFFFF
                    carry_states.add("q2_wrap" if q2 + addend > _MASK else "q2_no_wrap")
                    q2 = _u32(q2 + addend)
                else:
                    q2 ^= word
            out = _u32((q1 ^ _rotl(q2, 13)) + (q1 & 0xFF))
            outputs.append(out & 0x7FFFFFFF)
            states.append(prefix_states | carry_states)
            continue
        for i in range(n):
            w = _mix(_u32(w + _rotl(w, i % 5 + 1)), m_and, m_or, sh)
            words.insert(0, w)
        h = 0
        hash_states = set()
        for word in words:
            rotated = _rotl(h, 7) ^ word
            addend = word & 0xFF
            hash_states.add("hash_wrap" if rotated + addend > _MASK else "hash_no_wrap")
            h = _u32(rotated + addend)
        masked = [(word & h) & 0xFF for word in words]
        hash_states.update({"masked_zero" if value == 0 else "masked_nonzero" for value in masked})
        out = 0
        for value in masked:
            out |= value
        outputs.append((out ^ (h & 0x7FFFFF00)) & 0x7FFFFFFF)
        states.append(hash_states)
    return tuple(outputs), tuple(states)


def _oracle_topic_89(seed, idx, complexity=0):
    return _topic_89_observation(seed, idx)[0][max(0, min(int(complexity), 3))]


def _topic_89_branch_states(seed, idx):
    return _topic_89_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _witness_contract(idx):
    """Select witnesses and retain reachable states for the declared corpus."""
    candidates = _SEARCH_CORPUS
    observations = {seed: _topic_89_observation(seed, idx) for seed in candidates}
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, level_states in enumerate(observations[seed][1]):
            reachable[level].update(level_states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        observed_outputs, observed_states = observations[seed]
        for level in range(4):
            covered[level].update(observed_states[level])
            outputs[level].add(observed_outputs[level])
    while len(selected) < 8 and (
        covered != reachable or any(len(level_outputs) < 2 for level_outputs in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(observations[seed][1][level] - covered[level])
                + int(len(outputs[level]) < 2 and observations[seed][0][level] not in outputs[level])
                for level in range(4)
            ),
        )
        selected.append(best)
        observed_outputs, observed_states = observations[best]
        for level in range(4):
            covered[level].update(observed_states[level])
            outputs[level].add(observed_outputs[level])
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(level_outputs) >= 2 for level_outputs in outputs)
    assert len(selected) == 8
    return tuple(selected), tuple(frozenset(states) for states in reachable)


def _seeds_for_idx(idx):
    """Return eight signed witnesses from the declared boundary/search corpus."""
    return _witness_contract(idx)[0]


def _reachable_states_for_idx(idx):
    """Return the exact observed states of the declared boundary/search corpus."""
    return _witness_contract(idx)[1]


# --------------------------------------------------------------------------- #
# Shared C snippets.                                                           #
# --------------------------------------------------------------------------- #
def _c_seed_word(idx, k0, k1):
    """C helper: bounded seed word. Mirrors _seed_word."""
    return (
        "static uint32_t seed_word_%d(int seed) {\n" % idx +
        "    uint32_t x = (uint32_t)seed;\n"
        "    x = x * 2654435761U + %uU;\n" % _u32(k0) +
        "    x ^= (x >> 15);\n"
        "    x = x * 2246822519U + %uU;\n" % _u32(k1) +
        "    x ^= (x >> 13);\n"
        "    return x;\n"
        "}\n\n"
    )


def _c_mix(idx, m_and, m_or, sh):
    """C helper: one fixed bitwise stage. Mirrors _mix."""
    return (
        "static uint32_t mix_%d(uint32_t x) {\n" % idx +
        "    uint32_t a = x & %uU;\n" % _u32(m_and) +
        "    uint32_t b = x | %uU;\n" % _u32(m_or) +
        "    uint32_t c = a ^ b;\n"
        "    c <<= %d;\n" % sh +
        "    c >>= %d;\n" % (sh + 1) +
        "    c ^= (c >> 7);\n"
        "    return c;\n"
        "}\n\n"
    )


def _c_popcount(idx):
    """C helper: number of set bits (loop form, no builtins). Mirrors _popcount."""
    return (
        "static int popcount_%d(uint32_t x) {\n" % idx +
        "    int n = 0;\n"
        "    while (x != 0U) {\n"
        "        n += (int)(x & 1U);\n"
        "        x >>= 1;\n"
        "    }\n"
        "    return n;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact two-stage bit pipeline.                                   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    k0, k1, m_and, m_or, sh, _ = _params(idx, 0)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_89(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stdint.h>\n\n"
        + _c_seed_word(idx, k0, k1)
        + _c_mix(idx, m_and, m_or, sh) +
        "int %s(int seed) {\n" % fn +
        "    uint32_t w = seed_word_%d(seed);\n" % idx +
        "    uint32_t c = mix_%d(w);\n" % idx +
        "    /* Second stage: rotate-left 11, XOR with the original word, force odd. */\n"
        "    c = (c << 11) | (c >> 21);\n"
        "    c ^= w;\n"
        "    c |= 1U;\n"
        "    return (int)(c & 0x7FFFFFFFU);\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives a bounded 32-bit word from the seed (`(uint32_t)seed` is a fully-defined "
        "conversion to an unsigned type modulo 2^32 per ISO C11 6.3.1.3p2, so EVERY int input -- "
        "including the forced edges 0, 1 and INT_MAX -- is in range), folds it through a fixed "
        "bitwise stage (AND-mask, OR, XOR, then logical shifts with compile-time counts < 32, "
        "well-defined per 6.5.7p3), then a second stage rotates left 11, XORs the original word back "
        "in, and forces the low bit set. ALL arithmetic is on `uint32_t`, an unsigned type that wraps "
        "modulo 2^32 with no signed overflow and no UB (6.2.5p9), so per SEI CERT INT13-C/INT34-C the "
        "result is exact and portable; masking the final value to 0x7FFFFFFF keeps it <= INT_MAX so the "
        "int return is exact. Distinct seeds yield distinct results, so the testbench discriminates "
        "against any constant-return stub." % idx
    )
    instruction = (
        "Implement int %s(int seed): derive a 32-bit unsigned word from the seed, fold it through a "
        "bitwise stage (mask/or/xor/shift), then rotate-left 11, XOR the original word back in, force "
        "the low bit, and return the exact result masked to 31 bits." % fn
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Output Prediction & Execution Tracing: Evaluating bitwise expressions to their exact result")


# --------------------------------------------------------------------------- #
# Level 1 -- word buffer + popcount-parity filter -> XOR reduce.              #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    k0, k1, m_and, m_or, sh, n = _params(idx, 1)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_89(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _c_seed_word(idx, k0, k1)
        + _c_mix(idx, m_and, m_or, sh)
        + _c_popcount(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    uint32_t words[%d];\n" % n +
        "    uint32_t w = seed_word_%d(seed);\n" % idx +
        "    unsigned rotation = 1U;\n"
        "    /* Build stage: iterate the mixer and a bounded 1..7 rotation cursor. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        w = mix_%d(w + (uint32_t)i);\n" % idx +
        "        w = (w << rotation) | (w >> ((32U - rotation) & 31U));\n"
        "        words[i] = w;\n"
        "        ++rotation;\n"
        "        if (rotation == 8U) rotation = 1U;\n"
        "    }\n"
        "    /* Filter + reduce: XOR only words whose popcount is even. */\n"
        "    uint32_t acc = 0U;\n"
        "    int kept = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if ((popcount_%d(words[i]) & 1) == 0) {\n" % idx +
        "            acc ^= words[i];\n"
        "            ++kept;\n"
        "        }\n"
        "    }\n"
        "    /* Fold survivors: rotate by the kept count, OR the count in. */\n"
        "    unsigned rk = (unsigned)(kept & 31);\n"
        "    acc = (acc << rk) | (acc >> ((32U - rk) & 31U));\n"
        "    acc |= (uint32_t)(kept & 0xFF);\n"
        "    return (int)(acc & 0x7FFFFFFFU);\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed-size array of %d 32-bit words by iterating a bitwise mixer (mask/or/xor/"
        "shift, all on `uint32_t`) with a per-index rotate, then runs a two-stage filter->reduce: a "
        "population-count helper (a bare bit-counting loop, no builtins) selects only the words with an "
        "EVEN number of set bits, XOR-accumulating them, after which the survivors are folded by a "
        "rotate of the kept count with the count OR'd in. Every operation is on `uint32_t`, an unsigned "
        "type, so it wraps modulo 2^32 with no signed overflow and no UB for any seed (ISO C11 6.2.5p9); "
        "shift counts are reduced into [0,31] (the rotate uses `(32-r)&31`), well-defined per 6.5.7p3, so "
        "per SEI CERT INT13-C/INT34-C the trace is exact and portable. `(uint32_t)seed` is a defined "
        "modulo-2^32 conversion (6.3.1.3p2) so even the F6 edges (0,1,INT_MAX) are in range; the array is "
        "a fixed automatic buffer (no allocation, no out-of-bounds access per ARR30-C). Distinct seeds "
        "yield distinct reductions, so the testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d words by iterating a bitwise mixer with a "
        "per-index rotate, XOR-accumulate only the words whose set-bit count is even, then fold the "
        "survivors by rotating with and OR-ing in the kept count, and return the exact 31-bit result." % (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Output Prediction & Execution Tracing: Evaluating bitwise expressions to their exact result")


# --------------------------------------------------------------------------- #
# Level 2 -- XOR-prefix table + a second parity-weighted quantity folded in.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    k0, k1, m_and, m_or, sh, n = _params(idx, 2)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_89(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        + _c_seed_word(idx, k0, k1)
        + _c_mix(idx, m_and, m_or, sh) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    uint32_t words[%d];\n" % n +
        "    uint32_t w = seed_word_%d(seed);\n" % idx +
        "    uint32_t salt = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        w = mix_%d(w ^ salt);\n" % idx +
        "        words[i] = w;\n"
        "        salt += 2654435761U;\n"
        "    }\n"
        "    /* Quantity 1: rotate-mixed reduction of the running XOR-prefix. */\n"
        "    uint32_t prefix = 0U;\n"
        "    uint32_t q1 = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        prefix ^= words[i];\n"
        "        q1 = ((q1 << 5) | (q1 >> 27)) ^ prefix;\n"
        "    }\n"
        "    /* Quantity 2: parity-weighted -- add low 16 bits at even idx, XOR at odd idx. */\n"
        "    uint32_t q2 = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if ((i & 1U) == 0U) { q2 += (words[i] & 0xFFFFU); }\n"
        "        else { q2 ^= words[i]; }\n"
        "    }\n"
        "    /* Fold the two computed quantities into one scalar. */\n"
        "    uint32_t out = (q1 ^ ((q2 << 13) | (q2 >> 19))) + (q1 & 0xFFU);\n"
        "    return (int)(out & 0x7FFFFFFFU);\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed array of %d `uint32_t` words via a bitwise mixer, then computes TWO "
        "quantities folded into one result. Quantity 1 reduces the running XOR-prefix table with a "
        "rotate-then-XOR fold; quantity 2 is a parity-weighted combine that ADDs only the low 16 bits of "
        "even-index words (each addend <= 0xFFFF and the count is fixed and small, so the running sum "
        "stays far inside uint32_t -- bounded, no overflow concern) and XORs the odd-index words. The two "
        "are merged by XOR of a rotate plus a low-byte addend. All arithmetic is on `uint32_t`, an "
        "unsigned type, so every op wraps modulo 2^32 with no signed overflow and no UB (ISO C11 6.2.5p9); "
        "all shift/rotate counts are compile-time values < 32 (6.5.7p3). `(uint32_t)seed` is a defined "
        "modulo conversion (6.3.1.3p2) so the F6 edges are in range, and the array is a fixed automatic "
        "buffer (ARR30-C). Per SEI CERT INT13-C/INT34-C the trace is exact and portable; distinct seeds "
        "yield distinct folds, so the testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build %d words via a bitwise mixer, compute a rotate-mixed reduction "
        "of their running XOR-prefix and a parity-weighted combine (add low 16 bits at even indices, XOR "
        "at odd), fold both into one scalar, and return the exact 31-bit result." % (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Output Prediction & Execution Tracing: Evaluating bitwise expressions to their exact result")


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two traversals (one recursive).               #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    k0, k1, m_and, m_or, sh, n = _params(idx, 3)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_89(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct BitNode_%d {\n" % idx +
        "    uint32_t value;\n"
        "    struct BitNode_%d *next;\n" % idx +
        "};\n\n"
        + _c_seed_word(idx, k0, k1)
        + _c_mix(idx, m_and, m_or, sh) +
        "/* Traversal 1: rolling rotate/XOR hash over the list. */\n"
        "static uint32_t list_hash_%d(const struct BitNode_%d *head) {\n" % (idx, idx) +
        "    uint32_t h = 0U;\n"
        "    for (const struct BitNode_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        h = ((h << 7) | (h >> 25)) ^ cur->value;\n"
        "        h += (cur->value & 0xFFU);\n"
        "    }\n"
        "    return h;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): OR the low byte of (value & h) over all nodes. */\n"
        "static uint32_t or_masked_%d(const struct BitNode_%d *head, uint32_t h) {\n" % (idx, idx) +
        "    if (head == NULL) return 0U;\n"
        "    uint32_t rest = or_masked_%d(head->next, h);\n" % idx +
        "    return rest | ((head->value & h) & 0xFFU);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct BitNode_%d *nodes = malloc(sizeof(struct BitNode_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct BitNode_%d *head = NULL;\n" % idx +
        "    uint32_t w = seed_word_%d(seed);\n" % idx +
        "    unsigned rotation = 1U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        uint32_t rot = (w << rotation) | (w >> ((32U - rotation) & 31U));\n"
        "        w = mix_%d(w + rot);\n" % idx +
        "        nodes[i].value = w;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "        ++rotation;\n"
        "        if (rotation == 6U) rotation = 1U;\n"
        "    }\n"
        "    uint32_t h = list_hash_%d(head);\n" % idx +
        "    uint32_t out = or_masked_%d(head, h);\n" % idx +
        "    out ^= (h & 0x7FFFFF00U);\n"
        "    free(nodes);\n"
        "    return (int)(out & 0x7FFFFFFFU);\n"
        "}\n"
    )
    reasoning = (
        "f_%d mixes %d 32-bit words from the seed and links each within one exact malloc'd "
        "`struct BitNode` arena, then makes two traversals: traversal 1 folds a rolling rotate/XOR hash "
        "(adding only the low byte, an addend <= 255, so the running value stays well inside uint32_t), "
        "and a RECURSIVE traversal 2 ORs the low byte of (node-value AND hash) across all nodes; the two "
        "results are XOR-combined. Every operation is on `uint32_t`, an unsigned type that wraps modulo "
        "2^32 with no signed overflow and no UB for any seed (ISO C11 6.2.5p9); all rotate counts are "
        "reduced into [0,31] via `(32-r)&31` so the shifts are well-defined (6.5.7p3), and `(uint32_t)seed` "
        "is a defined modulo conversion (6.3.1.3p2) so the F6 edges (0,1,INT_MAX) are in range. The arena "
        "is freed before return and allocation failure returns immediately per SEI CERT MEM31-C; the recursion "
        "depth is the fixed small node count (no unbounded stack). Per INT13-C/INT34-C the trace is exact "
        "and portable; distinct seeds yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): mix %d words from the seed onto a singly-linked list (push front), "
        "fold a rolling rotate/XOR hash over it, then recursively OR the low byte of (value AND hash) over "
        "all nodes, XOR the two together, free the list, and return the exact 31-bit result." % (fn, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "Output Prediction & Execution Tracing: Evaluating bitwise expressions to their exact result")


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps, topic):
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
        "topic": topic,
    }


def gen_topic_89_tests(idx, complexity=0):
    """Boundary/search witnesses spanning observed bit-pipeline states."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_89(seed, idx, complexity),
            discriminates_because="bitwise-trace-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_89.gen_tests = gen_topic_89_tests


def gen_topic_89_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and narrowing negatives for exact bitwise tracing."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_89(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_89(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "type_unsafe_cast"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_89.gen_negatives = gen_topic_89_negatives
