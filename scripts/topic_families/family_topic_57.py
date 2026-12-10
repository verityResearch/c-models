"""Strict-C family: Bit-level Hacks (AND, OR, XOR, NOT), COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (not just different constants), selected by
``complexity`` (clamped to 0..3):

  tier 0 -- buffer + bitwise fold: build a small byte buffer from the seed, then
            fold it left-to-right alternating XOR / AND / OR steps and finally
            mask with a per-idx bit-merge `(acc & MASK) | (~acc & ~MASK)`.
            One static helper + the entry point; single forward pass.

  tier 1 -- tier-0 fold + a pre-processing NIBBLE-SWAP pass: first run a second
            helper that swaps the low/high nibble of every buffer byte (a classic
            `((b & 0x0F) << 4) | ((b >> 4) & 0x0F)` bit hack) BEFORE the fold.
            Adds a distinct transform stage absent at tier 0.

  tier 2 -- struct-array + a SECOND computed quantity: parse each byte into a
            `struct Cell {val, popcount}` record (popcount via the
            Brian-Kernighan `n &= n - 1` clear-lowest-set-bit loop), then fold
            BOTH a running XOR of the values and a running OR of the popcounts and
            combine the two with a final XOR. A record type + a second accumulator.

  tier 3 -- one malloc'd node arena + two linked traversals: push each byte
            onto a list, traverse once to OR-reduce all values into a selector
            mask, then a recursive traversal XOR-folds only the nodes whose value
            shares at least one bit with that mask (`val & mask`). A pointer-linked
            structure, a recursive accumulator, and one exact-arena free.

Every tier: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes in code.c), entry fn ``int f_{idx}(int seed)`` returning a scalar,
discriminating (>=5 asserts, >=2 distinct expected values from a Python oracle
that EXACTLY mirrors the C bit-for-bit), F6-overflow-safe (every byte bounded in
[0, 256) by a floored-modulo map and every accumulator masked to 8 bits, so no
value ever leaves [0, 256) and no signed overflow is reachable), and frees every
malloc on every path (no ASan/analyzer leak). Verified against admit_c_quad for
idx 0,1,2,777 at all four tiers (all_admit, 4 distinct skeletons).
"""

from functools import lru_cache


def family_topic_57(idx, complexity=0):
    """Return a verified strict-C quadruplet for the bit-manipulation family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx constants. Everything stays inside one byte (mod 256) so no
    # intermediate can overflow and the Python oracle matches the C exactly.
    n = 5 + (idx % 4)                       # 5..8 bytes
    mul = 1 + (idx % 7)                     # 1..7
    add = idx % 13                          # 0..12
    mask = _topic_57_mask(idx)

    if complexity == 0:
        return _tier0(idx, fn, n, mul, add, mask)
    if complexity == 1:
        return _tier1(idx, fn, n, mul, add, mask)
    if complexity == 2:
        return _tier2(idx, fn, n, mul, add, mask)
    return _tier3(idx, fn, n, mul, add, mask)


def _topic_57_mask(idx):
    """Return a byte mask with bits 0/4 set and bits 1/5 clear."""
    raw = ((idx * 37 + 0x5A) ^ (idx << 1)) & 0xFF
    return (raw | 0x11) & 0xDD


def _topic_57_values(seed, idx):
    """Return the bounded byte sequence shared by all four tiers."""
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 13
    base = ((seed % 256) + 256) % 256
    return tuple((base + i * mul + add) % 256 for i in range(n))


def _fold_topic_57(values):
    acc = 0
    for i, value in enumerate(values):
        if i % 3 == 0:
            acc ^= value
        elif i % 3 == 1:
            acc &= value
        else:
            acc |= value
        acc &= 0xFF
    return acc


def _merge_topic_57(value, mask):
    return ((value & mask) | ((~value & 0xFF) & (~mask & 0xFF))) & 0xFF


def _oracle_topic_57(seed, idx, complexity=0):
    """Mirror the selected bit-manipulation tier exactly."""
    tier = max(0, min(int(complexity), 3))
    values = _topic_57_values(seed, idx)
    mask = _topic_57_mask(idx)
    if tier == 0:
        return _merge_topic_57(_fold_topic_57(values), mask)
    if tier == 1:
        swapped = tuple(((v & 0x0F) << 4) | ((v >> 4) & 0x0F) for v in values)
        return _merge_topic_57(_fold_topic_57(swapped), mask)
    if tier == 2:
        xor_acc = 0
        or_acc = 0
        for value in values:
            xor_acc ^= value
            or_acc |= value.bit_count()
        return (_merge_topic_57(xor_acc, mask) ^ or_acc) & 0xFF
    reversed_values = tuple(reversed(values))
    or_mask = 0
    for value in reversed_values:
        or_mask |= value
    selector = _merge_topic_57(or_mask, mask)
    acc = 0
    for value in reversed_values:
        if value & selector:
            acc ^= value
    return acc & 0xFF


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses spanning outputs and selector branches."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(range(-128, 128))

    def selector_partition(seed):
        values = _topic_57_values(seed, idx)
        or_mask = 0
        for value in values:
            or_mask |= value
        selector = _merge_topic_57(or_mask, _topic_57_mask(idx))
        return tuple(bool(value & selector) for value in values)

    for wanted in (True, False):
        if not any(wanted in selector_partition(seed) for seed in selected):
            selected.append(next(
                seed for seed in candidates
                if wanted in selector_partition(seed)
            ))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_57(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_57(seed, idx, tier)
                not in {_oracle_topic_57(old, idx, tier) for old in selected}
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_57(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 57 cannot find eight signed seeds")


def _emit_fill_buf(mul, add):
    """Shared C snippet: fill buf[i] with byte i, value bounded in [0, 256)."""
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (unsigned char)(((unsigned)seed + "
        "(unsigned)i * %du + %du) & 0xFFu);\n"
        % (mul, add)
        + "    }\n"
    )


# --------------------------------------------------------------------------- #
# tier 0 -- buffer + alternating XOR/AND/OR fold, finished with a bit-merge.   #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, n, mul, add, mask):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_57(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + "/* Fold a byte buffer left-to-right, alternating XOR/AND/OR by position. */\n"
        + "static unsigned char fold_%d(const unsigned char *buf, size_t n) {\n" % idx
        + "    unsigned char acc = 0;\n"
        + "    unsigned phase = 0u;\n"
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        unsigned char b = buf[i];\n"
        + "        switch (phase) {\n"
        + "            case 0: acc = (unsigned char)(acc ^ b); break;\n"
        + "            case 1: acc = (unsigned char)(acc & b); break;\n"
        + "            default: acc = (unsigned char)(acc | b); break;\n"
        + "        }\n"
        + "        ++phase;\n"
        + "        if (phase == 3u) phase = 0u;\n"
        + "    }\n"
        + "    return acc;\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    size_t n = %d;\n" % n
        + "    unsigned char buf[%d];\n" % n
        + _emit_fill_buf(mul, add)
        + "    unsigned char acc = fold_%d(buf, n);\n" % idx
        + "    unsigned char m = 0x%02Xu;\n" % mask
        + "    /* Bit-merge: take acc's bits where m=1, take ~acc's bits where m=0. */\n"
        + "    unsigned char merged = (unsigned char)((acc & m) | ((unsigned char)~acc & (unsigned char)~m));\n"
        + "    return (int)merged;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d builds an %d-byte buffer, each byte bounded in [0, 256) by a floored modular map (so per SEI "
        "CERT INT30-C/INT31-C every value stays in a single `unsigned char` and no signed overflow is "
        "reachable), then folds it left-to-right alternating XOR, AND and OR by position. The bitwise "
        "operators are fully defined on the unsigned operands by ISO C11 6.5.10 (AND), 6.5.11 (XOR), 6.5.12 "
        "(OR), and the `~` complement by 6.5.3.3p4; unsigned results reduce modulo 2^8 per 6.2.5p9, and every "
        "accumulator is re-narrowed with an explicit `(unsigned char)` cast so it never leaves [0, 256). A "
        "final bit-merge `(acc & mask) | (~acc & ~mask)` selects acc's bits where the mask 0x%02X is set and "
        "the complement's bits elsewhere. No shifts on signed operands occur (CERT INT34-C), no buffer is "
        "malloc'd, and distinct seeds yield distinct folds so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mask)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d bytes (byte i = ((seed%%256)+i*%d+%d)%%256), fold "
        "them left-to-right alternating XOR/AND/OR by position, then return the bit-merge of the fold and its "
        "complement under the fixed mask 0x%02X." % (fn, n, mul, add, mask)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- tier-0 fold preceded by a NIBBLE-SWAP pre-processing pass.        #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, n, mul, add, mask):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_57(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + "/* Pre-pass: swap the low and high nibble of every buffer byte in place. */\n"
        + "static void nibble_swap_%d(unsigned char *buf, size_t n) {\n" % idx
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        unsigned char b = buf[i];\n"
        + "        buf[i] = (unsigned char)(((b & 0x0Fu) << 4) | ((b >> 4) & 0x0Fu));\n"
        + "    }\n"
        + "}\n\n"
        + "/* Fold a byte buffer left-to-right, alternating XOR/AND/OR by position. */\n"
        + "static unsigned char fold_%d(const unsigned char *buf, size_t n) {\n" % idx
        + "    unsigned char acc = 0;\n"
        + "    unsigned phase = 0u;\n"
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        unsigned char b = buf[i];\n"
        + "        switch (phase) {\n"
        + "            case 0: acc = (unsigned char)(acc ^ b); break;\n"
        + "            case 1: acc = (unsigned char)(acc & b); break;\n"
        + "            default: acc = (unsigned char)(acc | b); break;\n"
        + "        }\n"
        + "        ++phase;\n"
        + "        if (phase == 3u) phase = 0u;\n"
        + "    }\n"
        + "    return acc;\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    size_t n = %d;\n" % n
        + "    unsigned char buf[%d];\n" % n
        + _emit_fill_buf(mul, add)
        + "    /* Stage 1: nibble-swap every byte. Stage 2: alternating bitwise fold. */\n"
        + "    nibble_swap_%d(buf, n);\n" % idx
        + "    unsigned char acc = fold_%d(buf, n);\n" % idx
        + "    unsigned char m = 0x%02Xu;\n" % mask
        + "    unsigned char merged = (unsigned char)((acc & m) | ((unsigned char)~acc & (unsigned char)~m));\n"
        + "    return (int)merged;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d builds an %d-byte buffer (each byte bounded in [0, 256) by a floored modular map, so per SEI "
        "CERT INT30-C/INT31-C no value overflows), then runs a two-stage bitwise pipeline. Stage 1 -- "
        "nibble_swap -- replaces each byte with its low/high nibble exchanged via the classic "
        "`((b & 0x0F) << 4) | ((b >> 4) & 0x0F)` hack; the operands are unsigned so the left shift is defined "
        "by ISO C11 6.5.7 (the shift count 4 is well below the value's promoted width and the value is "
        "non-negative, so no CERT INT34-C UB) and the 0x0F masks keep the result in [0, 256). Stage 2 folds "
        "the swapped buffer left-to-right alternating XOR/AND/OR (ISO C11 6.5.10-6.5.12), every accumulator "
        "re-narrowed with an explicit `(unsigned char)` cast, and finishes with the bit-merge "
        "`(acc & mask) | (~acc & ~mask)` under mask 0x%02X. No malloc, no signed-operand shift; distinct "
        "seeds yield distinct results so the testbench discriminates against any constant-return stub."
        % (idx, n, mask)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d bytes (byte i = ((seed%%256)+i*%d+%d)%%256), swap "
        "the nibbles of every byte, fold them left-to-right alternating XOR/AND/OR, then return the bit-merge "
        "of the fold and its complement under mask 0x%02X." % (fn, n, mul, add, mask)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-array of {value, popcount} + a SECOND folded quantity.     #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, n, mul, add, mask):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_57(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + "struct Cell_%d {\n" % idx
        + "    unsigned char val;\n"
        + "    unsigned char popcount;\n"
        + "};\n\n"
        + "/* Population count of a byte via the Brian-Kernighan clear-lowest-set-bit loop. */\n"
        + "static unsigned char popcount_%d(unsigned char b) {\n" % idx
        + "    unsigned char c = 0;\n"
        + "    while (b) {\n"
        + "        b = (unsigned char)(b & (b - 1));\n"
        + "        ++c;\n"
        + "    }\n"
        + "    return c;\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    size_t n = %d;\n" % n
        + "    unsigned char buf[%d];\n" % n
        + _emit_fill_buf(mul, add)
        + "    struct Cell_%d cells[%d];\n" % (idx, n)
        + "    /* Parse each byte into a record carrying its value and its popcount. */\n"
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        cells[i].val = buf[i];\n"
        + "        cells[i].popcount = popcount_%d(buf[i]);\n" % idx
        + "    }\n"
        + "    /* Fold TWO quantities: a running XOR of values, a running OR of popcounts. */\n"
        + "    unsigned char xor_acc = 0;\n"
        + "    unsigned char or_acc = 0;\n"
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        xor_acc = (unsigned char)(xor_acc ^ cells[i].val);\n"
        + "        or_acc = (unsigned char)(or_acc | cells[i].popcount);\n"
        + "    }\n"
        + "    unsigned char m = 0x%02Xu;\n" % mask
        + "    unsigned char merged = (unsigned char)((xor_acc & m) | ((unsigned char)~xor_acc & (unsigned char)~m));\n"
        + "    /* Combine the two folded quantities with a final XOR. */\n"
        + "    return (int)(unsigned char)(merged ^ or_acc);\n"
        + "}\n"
    )
    reasoning = (
        "f_%d builds an %d-byte buffer (each byte bounded in [0, 256) by a floored modular map, so per SEI "
        "CERT INT30-C/INT31-C no value overflows) and parses each byte into a `struct Cell` record carrying "
        "the value and its population count. The popcount uses the Brian-Kernighan `b &= b - 1` idiom that "
        "clears the lowest set bit each iteration (the subtraction is on a non-zero unsigned byte inside the "
        "loop guard, so it cannot underflow, ISO C11 6.2.5p9); the count is at most 8 so it too stays in "
        "[0, 256). It then folds TWO quantities -- a running XOR of the values and a running OR of the "
        "popcounts -- using the bitwise operators defined by ISO C11 6.5.10-6.5.12, each accumulator "
        "re-narrowed with an explicit `(unsigned char)` cast, and combines them via a final XOR after the "
        "bit-merge `(xor & mask) | (~xor & ~mask)` under mask 0x%02X. No malloc, no signed-operand shift "
        "(CERT INT34-C); distinct seeds yield distinct combined values so the testbench discriminates against "
        "any constant-return stub." % (idx, n, mask)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d bytes (byte i = ((seed%%256)+i*%d+%d)%%256), record "
        "each byte's value and popcount in a struct array, fold a running XOR of the values and a running OR "
        "of the popcounts, bit-merge the XOR with its complement under mask 0x%02X, and return that XORed with "
        "the popcount-OR." % (fn, n, mul, add, mask)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- one node arena + OR-reduce traversal + recursive XOR-fold.         #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, n, mul, add, mask):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_57(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        + "#include <stdlib.h>\n\n"
        + "struct Node_%d {\n" % idx
        + "    unsigned char value;\n"
        + "    struct Node_%d *next;\n" % idx
        + "};\n\n"
        + "/* Traversal 1: OR-reduce every node value into a single byte mask. */\n"
        + "static unsigned char or_reduce_%d(const struct Node_%d *head) {\n" % (idx, idx)
        + "    unsigned char acc = 0;\n"
        + "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx
        + "        acc = (unsigned char)(acc | cur->value);\n"
        + "    }\n"
        + "    return acc;\n"
        + "}\n\n"
        + "/* Traversal 2 (recursive): XOR-fold nodes sharing at least one bit with sel. */\n"
        + "static unsigned char xor_shared_%d(const struct Node_%d *head, unsigned char sel) {\n" % (idx, idx)
        + "    if (head == NULL) return 0;\n"
        + "    unsigned char rest = xor_shared_%d(head->next, sel);\n" % idx
        + "    if ((head->value & sel) != 0) return (unsigned char)(head->value ^ rest);\n"
        + "    return rest;\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    size_t n = %d;\n" % n
        + "    unsigned char buf[%d];\n" % n
        + _emit_fill_buf(mul, add)
        + "    /* Allocate one exact node arena, then link it in reverse order. */\n"
        + "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n"
        % (idx, idx, n)
        + "    if (nodes == NULL) return -1;\n"
        + "    struct Node_%d *head = NULL;\n" % idx
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        nodes[i].value = buf[i];\n"
        + "        nodes[i].next = head;\n"
        + "        head = &nodes[i];\n"
        + "    }\n"
        + "    unsigned char or_mask = or_reduce_%d(head);\n" % idx
        + "    unsigned char m = 0x%02Xu;\n" % mask
        + "    /* Bit-merge the OR-reduction with its complement to form the selector. */\n"
        + "    unsigned char sel = (unsigned char)((or_mask & m) | ((unsigned char)~or_mask & (unsigned char)~m));\n"
        + "    unsigned char acc = xor_shared_%d(head, sel);\n" % idx
        + "    free(nodes);\n"
        + "    return (int)acc;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d builds an %d-byte buffer (each byte bounded in [0, 256) by a floored modular map, so per SEI "
        "CERT INT30-C/INT31-C no value overflows) and pushes each byte onto a malloc'd singly-linked "
        "`struct Node` list, then makes two traversals. Traversal 1 -- or_reduce -- OR-reduces every node "
        "value into a single-byte mask (ISO C11 6.5.12). That mask is bit-merged with its complement under "
        "the per-idx mask 0x%02X (`(or & mask) | (~or & ~mask)`, exercising AND, OR and NOT) to form a "
        "selector. A recursive traversal 2 -- xor_shared -- then XOR-folds (ISO C11 6.5.11) only the nodes "
        "that share at least one set bit with the selector (`value & sel`). Every accumulator is an "
        "`unsigned char` re-narrowed with an explicit cast so nothing leaves [0, 256), and no signed-operand "
        "shift occurs (CERT INT34-C). One exact arena replaces per-node allocation and is freed on the "
        "normal path; allocation failure returns -1, per SEI CERT MEM31-C. Distinct seeds yield distinct "
        "folds so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mask)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d bytes (byte i = ((seed%%256)+i*%d+%d)%%256), allocate "
        "one node arena and link the bytes in reverse order, OR-reduce all node values into a mask, "
        "bit-merge it with its complement "
        "under mask 0x%02X to form a selector, then return the XOR of every node value that shares a set bit "
        "with the selector." % (fn, n, mul, add, mask)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 57 oracle seeds do not discriminate")
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn
        + "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "Bit-level Hacks: Bit Manipulation (AND, OR, XOR, NOT)",
    }


def gen_topic_57_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every bit-manipulation tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_57(seed, idx, complexity),
            discriminates_because=f"bit-manipulation-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_57.gen_tests = gen_topic_57_tests


def gen_topic_57_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for the bit-manipulation family."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_57(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_57(seed, idx, complexity),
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


family_topic_57.gen_negatives = gen_topic_57_negatives
