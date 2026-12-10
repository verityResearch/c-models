"""C Code Archaeology: bit-twiddling parity hacks, COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (complexity 0..3, clamped internally),
each deconstructing classic legacy 'bit-twiddling' hacks for logical parity and
folding them into a multi-step routine over a small derived array of words.

  Level 0 -- the original made COMPLEX: derive a small fixed array of uint32_t
    "words" from x (a Knuth-multiplicative mix per slot), compute the XOR-fold
    parity (the classic 'is popcount odd?' hack) of each word, and accumulate a
    scalar that weights each parity by its slot index. One helper + entry; single
    forward pass over the array.

  Level 1 -- + a pre/post pipeline stage: a PRE-pass masks each derived word to
    its low nibble-pair (a second helper), then a forward pass keeps only words
    whose SWAR popcount is at least eight, and a POST-pass sums the
    (parity * (slot+1))
    contribution of the kept words. Adds a second helper and a filter stage.

  Level 2 -- a richer record + a second computed quantity folded in: parse each
    derived word into a `struct Word {parity; weight;}` (weight = SWAR Hamming
    weight), then fold BOTH a parity-checksum (XOR of parities) and a
    weight-accumulator (mod a small base) into a single returned scalar.

  Level 3 -- heap linked-list + two traversals + recursion: allocate one bounded
    `struct WNode` arena and link its derived words into a list, then total the
    popcounts and derive an integer mean threshold, then recursively walk the
    list XOR-accumulating the parity of every node whose popcount is <= that
    threshold. Pointer-linked structure, a node builder, a recursive accumulator,
    and one arena free.

Every level is self-complete warning-clean ISO C11, takes a uint32_t and returns
a scalar int from f_{idx}, discriminates on input (>=2 distinct expected values
from a Python oracle that EXACTLY mirrors the C bit-for-bit), and is
F6-overflow-safe: ALL arithmetic is on uint32_t (well-defined modular wraparound,
no signed overflow) and every accumulator is reduced modulo a small base so it
stays in [0, base). Every malloc is paired with free on every path.
"""

from functools import lru_cache


def family_topic_72(idx, complexity=0):
    """Return a verified strict-C quadruplet for the bit-twiddling-parity family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    # Small fixed number of derived words and a per-idx mix so bodies vary.
    n = 4 + (idx % 4)                       # 4..7 words
    seed = (idx * 2654435761 + 1) & 0xFFFFFFFF   # Knuth multiplicative spread
    base = 17 + (idx % 23)                  # small modular base, 17..39 (< 1000)

    uxs = _inputs_for_idx(idx)

    if complexity == 0:
        return _level0(idx, fn, n, seed, base, uxs)
    if complexity == 1:
        return _level1(idx, fn, n, seed, base, uxs)
    if complexity == 2:
        return _level2(idx, fn, n, seed, base, uxs)
    return _level3(idx, fn, n, seed, base, uxs)


TOPIC = "C Code Archaeology: Deconstructing legacy 'Bit-Twiddling' hacks for logical parity"


# --- shared oracle building blocks (mirror the C exactly, all in uint32) ----

def _u32(v):
    return v & 0xFFFFFFFF


def _derive(x, i, seed):
    """Derive word i from x: a Knuth-multiplicative mix, all uint32_t."""
    w = _u32(_u32(x + _u32(i * 0x9E3779B1)) ^ seed)
    w = _u32(w * 2654435761)
    return w


def _xor_fold_parity(w):
    """The XOR-fold parity hack: 1 if popcount(w) is odd, else 0."""
    w = _u32(w)
    w ^= w >> 16
    w ^= w >> 8
    w ^= w >> 4
    w &= 0xF
    return (0x6996 >> w) & 1


def _swar_popcount(w):
    """SWAR Hamming-weight hack -> population count of w."""
    w = _u32(w)
    w = _u32(w - ((w >> 1) & 0x55555555))
    w = _u32((w & 0x33333333) + ((w >> 2) & 0x33333333))
    w = _u32((w + (w >> 4)) & 0x0F0F0F0F)
    return _u32(w * 0x01010101) >> 24


def _topic_72_params(idx):
    """Return the bounded word geometry shared by all four tiers."""
    return (
        4 + idx % 4,
        (idx * 2654435761 + 1) & 0xFFFFFFFF,
        17 + idx % 23,
    )


def _topic_72_observation(x, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n, seed, base = _topic_72_params(idx)
    words = [_derive(x, i, seed) for i in range(n)]

    parities = [_xor_fold_parity(word) for word in words]
    parity_states = {bool(parity) for parity in parities}
    out0 = sum(parity * (i + 1) for i, parity in enumerate(parities)) % base

    masked = [word & 0xFFFF for word in words]
    masked_weights = [_swar_popcount(word) for word in masked]
    dense_states = {weight >= 8 for weight in masked_weights}
    out1 = sum(
        _xor_fold_parity(word) * (i + 1)
        for i, (word, weight) in enumerate(zip(masked, masked_weights))
        if weight >= 8
    ) % base

    weights = [_swar_popcount(word) for word in words]
    record_parity_states = {bool(parity) for parity in parities}
    out2 = (sum(parities) % 2 + sum(weights) % base) % base

    threshold = sum(weights) // len(weights)
    mean_states = {weight <= threshold for weight in weights}
    acc = 0
    for parity, weight in zip(parities, weights):
        if weight <= threshold:
            acc ^= parity
    out3 = acc % base
    return (
        (out0, out1, out2, out3),
        (parity_states, dense_states, record_parity_states, mean_states),
    )


def _oracle_topic_72(x, idx, complexity=0):
    """Mirror the selected parity-hack tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_72_observation(_u32(x), idx)[0][tier]


def _oracle_topic_72_narrow_input(x, idx, complexity=0):
    """Mirror discarding the public input's upper 24 bits."""
    return _oracle_topic_72(_u32(x) & 0xFF, idx, complexity)


def _narrow_topic_72_input_to_byte(source, idx):
    """Narrow exactly the entry function's word-derivation argument."""
    needle = "derive_%d(x, i)" % idx
    if source.count(needle) != 1:
        raise ValueError("topic-72 derive call is not unique")
    return source.replace(needle, "derive_%d((uint8_t)x, i)" % idx, 1)


def _topic_72_branch_states(x, idx):
    """Return parity, density, record-parity, and mean-filter states."""
    return _topic_72_observation(_u32(x), idx)[1]


@lru_cache(maxsize=None)
def _inputs_for_idx(idx):
    """Construct eight uint32-boundary witnesses covering every branch."""
    candidates = tuple(dict.fromkeys((
        0, 0xFFFFFFFF, 0x80000000, 1,
        *(value & 0xFFFFFFFF for value in range(2, 512)),
        *((value * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
          for value in range(1, 4097)),
    )))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    cast_changed = [False] * 4
    for value in candidates:
        outputs, branches = _topic_72_observation(value, idx)
        useful = (
            len(chosen) < 4
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2
                   and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
            or any(not cast_changed[tier]
                   and output != _oracle_topic_72_narrow_input(
                       value, idx, tier)
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(value)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
                cast_changed[tier] = cast_changed[tier] or (
                    outputs[tier] != _oracle_topic_72_narrow_input(
                        value, idx, tier))
        if (
            len(chosen) >= 4
            and all(states == {False, True} for states in branch_sets)
            and all(len(outputs) >= 2 for outputs in output_sets)
            and all(cast_changed)
        ):
            break
    assert all(states == {False, True} for states in branch_sets)
    assert all(len(outputs) >= 2 for outputs in output_sets)
    assert all(cast_changed)
    if len(chosen) > 8:
        raise ValueError("topic 72 witness requirements exceed eight inputs")
    for value in candidates:
        if len(chosen) == 8:
            break
        if value not in chosen:
            chosen.append(value)
    assert len(chosen) == 8
    return tuple(chosen)


# --- shared C snippets (helpers; all uint32_t arithmetic) -------------------

def _c_derive(idx, seed):
    """C helper: derive word i from x (mirrors _derive)."""
    return (
        "/* Derive word i from x via a Knuth-multiplicative mix (all uint32_t). */\n"
        "static uint32_t derive_%d(uint32_t x, uint32_t i) {\n" % idx +
        "    uint32_t w = (x + i * 0x9E3779B1u) ^ %uu;\n" % seed +
        "    w = w * 2654435761u;\n"
        "    return w;\n"
        "}\n\n"
    )


def _c_parity(idx):
    """C helper: XOR-fold parity hack (mirrors _xor_fold_parity)."""
    return (
        "/* Legacy XOR-fold parity hack: 1 iff popcount is odd. */\n"
        "static int parity_%d(uint32_t w) {\n" % idx +
        "    w ^= w >> 16;\n"
        "    w ^= w >> 8;\n"
        "    w ^= w >> 4;\n"
        "    w &= 0xFu;\n"
        "    return (int)((0x6996u >> w) & 1u);\n"
        "}\n\n"
    )


def _c_popcount(idx):
    """C helper: SWAR popcount hack (mirrors _swar_popcount)."""
    return (
        "/* Legacy SWAR Hamming-weight hack -> population count. */\n"
        "static int popcount_%d(uint32_t w) {\n" % idx +
        "    w = w - ((w >> 1) & 0x55555555u);\n"
        "    w = (w & 0x33333333u) + ((w >> 2) & 0x33333333u);\n"
        "    w = (w + (w >> 4)) & 0x0F0F0F0Fu;\n"
        "    return (int)((w * 0x01010101u) >> 24);\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- derive words, XOR-fold parity each, slot-weighted accumulate.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, seed, base, uxs):
    exps = [_oracle_topic_72(x, idx, 0) for x in uxs]
    code = (
        "#include <stdint.h>\n\n"
        + _c_derive(idx, seed)
        + _c_parity(idx)
        + "int %s(uint32_t x) {\n" % fn +
        "    uint32_t acc = 0;\n"
        "    for (uint32_t i = 0; i < %du; ++i) {\n" % n +
        "        uint32_t w = derive_%d(x, i);\n" % idx +
        "        int p = parity_%d(w);\n" % idx +
        "        if (p != 0) {\n"
        "            acc += i + 1u;\n"
        "            if (acc >= %uu) acc -= %uu;\n" % (base, base) +
        "        }\n"
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives %d fixed uint32_t words from x by a Knuth-multiplicative mix, computes the legacy "
        "XOR-fold parity hack (per ISO C11 6.5.7 every shift is on an unsigned operand: well-defined, "
        "zero-fill) of each word, and accumulates parity*(slot+1) modulo %d. All arithmetic is on uint32_t "
        "(per SEI CERT INT30-C unsigned wraparound is well-defined, never UB) and the accumulator is reduced "
        "mod %d each step so it stays in [0, %d) -- no signed overflow, F6-safe. Distinct inputs yield distinct "
        "accumulators, so the testbench discriminates against any constant-return stub." % (idx, n, base, base, base)
    )
    instruction = (
        "Implement int %s(uint32_t x): derive %d words from x, compute the XOR-fold parity of each, and return "
        "the slot-weighted sum of those parities modulo %d." % (fn, n, base)
    )
    return _pack(idx, fn, code, reasoning, instruction, uxs, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- PRE-mask + dense filter + POST weighted-sum pipeline.             #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, seed, base, uxs):
    exps = [_oracle_topic_72(x, idx, 1) for x in uxs]
    code = (
        "#include <stdint.h>\n\n"
        + _c_derive(idx, seed)
        + _c_parity(idx)
        + _c_popcount(idx)
        + "/* PRE-pass helper: mask a word to its low 16 bits. */\n"
        "static uint32_t mask16_%d(uint32_t w) {\n" % idx +
        "    return w & 0xFFFFu;\n"
        "}\n\n"
        "int %s(uint32_t x) {\n" % fn +
        "    uint32_t masked[%d];\n" % n +
        "    for (uint32_t i = 0; i < %du; ++i) {\n" % n +
        "        masked[i] = mask16_%d(derive_%d(x, i));\n" % (idx, idx) +
        "    }\n"
        "    uint32_t acc = 0;\n"
        "    for (uint32_t i = 0; i < %du; ++i) {\n" % n +
        "        uint32_t w = masked[i];\n"
        "        if (popcount_%d(w) >= 8) {\n" % idx +
        "            int p = parity_%d(w);\n" % idx +
        "            if (p != 0) {\n"
        "                acc += i + 1u;\n"
        "                if (acc >= %uu) acc -= %uu;\n" % (base, base) +
        "            }\n"
        "        }\n"
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a three-stage bit-twiddling pipeline: a PRE-pass derives %d uint32_t words and masks each to "
        "its low 16 bits (ISO C11 6.5.7 unsigned shift/mask), a filter pass keeps words whose legacy SWAR "
        "popcount is at least eight, and a POST-pass sums the XOR-fold parity*(slot+1) of the kept words modulo %d. Every "
        "operation is on uint32_t (per SEI CERT INT30-C unsigned wraparound is well-defined, never UB) and the "
        "accumulator is reduced mod %d so it stays in [0, %d) -- F6-safe, no signed overflow. Distinct inputs "
        "yield distinct results, so the testbench discriminates against any constant-return stub." % (idx, n, base, base, base)
    )
    instruction = (
        "Implement int %s(uint32_t x): derive %d words, mask each to its low 16 bits, keep those with at least eight "
        "SWAR popcount, and return the slot-weighted sum of their XOR-fold parities modulo %d." % (fn, n, base)
    )
    return _pack(idx, fn, code, reasoning, instruction, uxs, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct record array + two computed quantities folded together.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, seed, base, uxs):
    exps = [_oracle_topic_72(x, idx, 2) for x in uxs]
    code = (
        "#include <stdint.h>\n\n"
        "struct Word_%d {\n" % idx +
        "    int parity;\n"
        "    int weight;\n"
        "};\n\n"
        + _c_derive(idx, seed)
        + _c_parity(idx)
        + _c_popcount(idx)
        + "int %s(uint32_t x) {\n" % fn +
        "    struct Word_%d recs[%d];\n" % (idx, n) +
        "    for (uint32_t i = 0; i < %du; ++i) {\n" % n +
        "        uint32_t w = derive_%d(x, i);\n" % idx +
        "        recs[i].parity = parity_%d(w);\n" % idx +
        "        recs[i].weight = popcount_%d(w);\n" % idx +
        "    }\n"
        "    uint32_t chk = 0;\n"
        "    uint32_t wsum = 0;\n"
        "    for (uint32_t i = 0; i < %du; ++i) {\n" % n +
        "        chk ^= (uint32_t)recs[i].parity;\n"
        "        wsum = (wsum + (uint32_t)recs[i].weight) %% %uu;\n" % base +
        "    }\n"
        "    return (int)((chk + wsum) %% %uu);\n" % base +
        "}\n"
    )
    reasoning = (
        "f_%d parses %d derived uint32_t words into a `struct Word` record array holding two computed quantities "
        "per word -- the legacy XOR-fold parity bit and the SWAR Hamming weight -- then folds BOTH into one "
        "scalar: a parity-checksum (XOR of the parity bits) and a weight-accumulator (sum of Hamming weights "
        "modulo %d), combined modulo %d. All arithmetic is on uint32_t (per SEI CERT INT30-C unsigned "
        "wraparound is well-defined, never UB; ISO C11 6.5.7 governs the shifts) and every accumulator is "
        "reduced mod %d so it stays in [0, %d) -- F6-safe. Distinct inputs yield distinct folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, base, base, base, base)
    )
    instruction = (
        "Implement int %s(uint32_t x): derive %d words into a struct array of {parity, Hamming-weight}, then "
        "return the parity-checksum (XOR of parities) combined with the sum of Hamming weights, all modulo %d." %
        (fn, n, base)
    )
    return _pack(idx, fn, code, reasoning, instruction, uxs, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list + two traversals + recursive accumulator.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, seed, base, uxs):
    exps = [_oracle_topic_72(x, idx, 3) for x in uxs]
    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        "struct WNode_%d {\n" % idx +
        "    uint32_t word;\n"
        "    struct WNode_%d *next;\n" % idx +
        "};\n\n"
        + _c_derive(idx, seed)
        + _c_parity(idx)
        + _c_popcount(idx)
        + "/* Traversal 1: integer mean of node popcounts (0 for an empty list). */\n"
        "static int mean_pop_%d(const struct WNode_%d *head) {\n" % (idx, idx) +
        "    int total = 0;\n"
        "    int count = 0;\n"
        "    for (const struct WNode_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        total += popcount_%d(cur->word);\n" % idx +
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    int mean = 0;\n"
        "    while (total >= count) { total -= count; ++mean; }\n"
        "    return mean;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): XOR-accumulate parity of nodes with popcount <= thresh. */\n"
        "static int acc_le_%d(const struct WNode_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = acc_le_%d(head->next, thresh);\n" % idx +
        "    if (popcount_%d(head->word) <= thresh) {\n" % idx +
        "        return parity_%d(head->word) ^ rest;\n" % idx +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(uint32_t x) {\n" % fn +
        "    struct WNode_%d *arena = malloc(sizeof(struct WNode_%d[%d]));\n"
        % (idx, idx, n) +
        "    if (arena == NULL) return -1;\n"
        "    struct WNode_%d *head = NULL;\n" % idx +
        "    for (uint32_t i = 0; i < %du; ++i) {\n" % n +
        "        struct WNode_%d *node = &arena[i];\n" % idx +
        "        node->word = derive_%d(x, i);\n" % idx +
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    int thresh = mean_pop_%d(head);\n" % idx +
        "    int acc = acc_le_%d(head, thresh);\n" % idx +
        "    free(arena);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d derived uint32_t words in one bounded heap arena, then makes two "
        "traversals: traversal 1 totals the legacy SWAR popcounts (ISO C11 6.5.6 additive ops on small "
        "bounded counts <= 32 each) to derive an integer mean threshold, and a recursive traversal 2 "
        "XOR-accumulates the XOR-fold parity bit of every node whose popcount is at most that threshold. The "
        "parity bits are 0/1 so the XOR accumulator and the final mod-%d reduction stay in range; all "
        "bit-twiddling is on uint32_t (per SEI CERT INT30-C unsigned wraparound is well-defined, ISO C11 6.5.7 "
        "shifts) so there is no signed overflow -- F6-safe. The sole arena is freed on success and allocation "
        "failure returns -1 per SEI CERT MEM31-C. Distinct inputs yield distinct results, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, base)
    )
    instruction = (
        "Implement int %s(uint32_t x): build a linked arena of %d derived words, compute the integer mean of "
        "their SWAR popcounts, then return (modulo %d) the XOR of the XOR-fold parities of all nodes whose "
        "popcount is at most that mean." % (fn, n, base)
    )
    return _pack(idx, fn, code, reasoning, instruction, uxs, exps)


# --- shared quadruplet assembly ---------------------------------------------

def _pack(idx, fn, code, reasoning, instruction, uxs, exps):
    assert len(uxs) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%uu) == %d);" % (fn, x, e) for x, e in zip(uxs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "#include <stdint.h>\n"
        "int %s(uint32_t x);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": TOPIC,
    }


def gen_topic_72_tests(idx, complexity=0):
    """Spec-derived uint32-boundary witnesses spanning every parity branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=value,
            expected=_oracle_topic_72(value, idx, complexity),
            discriminates_because=f"parity-word:{value}",
        )
        for value in _inputs_for_idx(idx)
    ]


family_topic_72.gen_tests = gen_topic_72_tests


def gen_topic_72_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for parity-hack archaeology."""
    from mutation_library import (
        FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions,
    )

    inputs = _inputs_for_idx(idx)
    positive_quad = family_topic_72(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(uint32_t x)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda value: _oracle_topic_72(value, idx, complexity),
            sample_inputs=inputs,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
                "type_unsafe_cast": lambda code: (
                    _narrow_topic_72_input_to_byte(code, idx)),
            },
            oracle_mutation_hooks={
                "type_unsafe_cast": lambda value: (
                    _oracle_topic_72_narrow_input(value, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast",
        ],
        test_inputs=inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_72.gen_negatives = gen_topic_72_negatives
