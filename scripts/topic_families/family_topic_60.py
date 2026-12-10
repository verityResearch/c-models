"""Candidate-template family for the strict-C generator.

Topic: "Bit-level Hacks: Fast Math with Bitshifts"

COMPLEXITY-TIERED into four structurally-distinct skeletons (complexity 0..3,
clamped internally). Every tier stays on-topic: all "fast math" is done with
shifts, masks and bitwise OR/XOR -- never with ``*`` / ``/`` / ``%`` on the
working data. The classic bit-twiddling hacks used are:

  * fast integer floor(log2(x)) via an unrolled shift-and-OR binary search
    (Anderson, *Bit Twiddling Hacks*) -- the index of the highest set bit;
  * population count (number of set bits) via a shift-and-mask loop;
  * fast multiply-by-constant via shift-add decomposition, e.g. v*10 ==
    (v<<3) + (v<<1) and v*5 == (v<<2) + v;
  * bit reversal of a small field via masked shifts.

Tiers:

  Level 0 -- compact COMPLEX routine: build a small array of unsigned working
    values (each bounded into [0, mod) so every shift/sum stays tiny), and in a
    single forward pass XOR-fold the fast-ilog2 of each value while OR-folding a
    parity bit, returning a scalar mix. One helper (fast_ilog2) + the entry.

  Level 1 -- Level 0 + a pre/post filter stage: first popcount every value with
    a shift-and-mask helper, KEEP only the values whose popcount is even, then in
    a second pass sum the fast-ilog2 of the kept values. Adds a helper and a
    two-stage filter->reduce shape absent at level 0.

  Level 2 -- richer data structure + a second computed quantity: parse the values
    into a ``struct Cell`` array carrying {value, lg (fast ilog2), rev (reversed
    low byte)}, then fold TWO quantities -- a shift-add weighted sum of the lg
    field and an XOR of the reversed bytes -- into the result. A record type plus
    a second derived measure.

  Level 3 -- heap / singly-linked-list variant (most elaborate): allocate one
    ``struct Node`` arena for values (fast-scaled by a shift-add multiply, kept bounded
    by a mask), push onto a list, traverse once to OR-reduce a "seen bits" mask,
    then a second recursive traversal XOR-folds the fast-ilog2 of nodes whose
    value shares a bit with that mask. Pointer-linked structure, a node builder,
    a recursive accumulator, and one exact-arena free.

Gate invariants honored at every tier: self-complete warning-clean ISO C11 (bare
angle-bracket includes only), entry fn named exactly f_{idx} returning a scalar
int, helpers suffixed with idx so samples co-compile, testbench DISCRIMINATES
(>=3 asserts, >=2 distinct expected values from a Python oracle that mirrors the
C bit-for-bit), F6-overflow-safe (the int parameter is mapped through a small
mod < 1000 on entry so EVERY downstream value lives in [0, mod) -- even the
forced-edge battery's large inputs collapse into range; all bitwise ops are on
unsigned operands so shifts are fully specified by ISO C11 6.5.7), and every
malloc is freed (no ASan leak).
"""

from functools import lru_cache


def family_topic_60(idx, complexity=0):
    """Return a verified strict-C quadruplet for the bit-hacks family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct,
        progressively more complex code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # All working values are derived from `seed` but FIRST collapsed into
    # [0, mod) with mod < 1000, so even the F6 forced-edge battery's large
    # inputs (e.g. 46341) cannot make any shift/sum/scale overflow.
    n = 5 + (idx % 4)            # 5..8 working values
    mul = 1 + (idx % 7)         # 1..7  (mixes the per-index value pattern)
    add = idx % 13              # 0..12
    mod = 65 + (idx % 59)       # 65..123  (non-power-of-two; keeps sums tiny)
    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod)
    return _level3(idx, fn, n, mul, add, mod)


# --------------------------------------------------------------------------- #
# Shared Python bit-hack oracles -- mirror the C helpers bit-for-bit.          #
# --------------------------------------------------------------------------- #
def _ilog2(v):
    """floor(log2(v)) for v>0 via shift-and-OR binary search (0 for v==0)."""
    v &= 0xFFFFFFFF
    r = 0
    if v & 0xFFFF0000:
        v >>= 16
        r |= 16
    if v & 0x0000FF00:
        v >>= 8
        r |= 8
    if v & 0x000000F0:
        v >>= 4
        r |= 4
    if v & 0x0000000C:
        v >>= 2
        r |= 2
    if v & 0x00000002:
        r |= 1
    return r


def _popcount(v):
    """Number of set bits via shift-and-mask (mirrors the C loop)."""
    v &= 0xFFFFFFFF
    c = 0
    while v:
        c += v & 1
        v >>= 1
    return c


def _rev_byte(v):
    """Reverse the low 8 bits of v (mirrors the masked-shift C helper)."""
    b = v & 0xFF
    b = ((b & 0xF0) >> 4) | ((b & 0x0F) << 4)
    b = ((b & 0xCC) >> 2) | ((b & 0x33) << 2)
    b = ((b & 0xAA) >> 1) | ((b & 0x55) << 1)
    return b & 0xFF


def _topic_60_values(seed, idx):
    n = 5 + idx % 4
    mul = 1 + idx % 7
    add = idx % 13
    mod = 65 + idx % 59
    base = ((seed % mod) + mod) % mod
    return tuple((base + i * mul + add) % mod for i in range(n))


def _topic_60_values_unvalidated(seed, idx):
    """Mirror a missing negative-input normalization before unsigned use."""
    n = 5 + idx % 4
    mul = 1 + idx % 7
    add = idx % 13
    mod = 65 + idx % 59
    remainder = seed % mod if seed >= 0 else -((-seed) % mod)
    base = remainder & 0xFFFFFFFF
    return tuple(
        ((base + i * mul + add) & 0xFFFFFFFF) % mod
        for i in range(n)
    )


def _topic_60_selector_mask():
    return 0x55


def _oracle_topic_60_from_values(values, complexity):
    """Evaluate one tier from an already-bound value sequence."""
    tier = max(0, min(int(complexity), 3))
    if tier == 0:
        acc = 0
        parity = 0
        for value in values:
            acc ^= _ilog2(value)
            parity |= value & 1
        return acc ^ (parity << 3)
    if tier == 1:
        return sum(_ilog2(value) for value in values if (_popcount(value) & 1) == 0)
    if tier == 2:
        weighted = sum((i + 1) * _ilog2(value) for i, value in enumerate(values))
        reversed_fold = 0
        for value in values:
            reversed_fold ^= _rev_byte(value)
        return weighted ^ (reversed_fold << 2)
    scaled = tuple(((value << 2) + value) & 0xFF for value in values)
    seen = 0
    for value in scaled:
        seen |= value
    selector = seen & _topic_60_selector_mask()
    acc = 0
    for value in reversed(scaled):
        if value & selector:
            acc ^= _ilog2(value)
    return acc


def _oracle_topic_60(seed, idx, complexity=0):
    """Mirror the selected fast-bitshift tier exactly."""
    return _oracle_topic_60_from_values(
        _topic_60_values(seed, idx), complexity)


def _oracle_topic_60_unvalidated(seed, idx, complexity=0):
    """Bug oracle for accepting signed remainders without floor normalization."""
    return _oracle_topic_60_from_values(
        _topic_60_values_unvalidated(seed, idx), complexity)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses spanning both filter surfaces."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(range(-24, 25))

    def popcount_partition(seed):
        return tuple((_popcount(value) & 1) == 0 for value in _topic_60_values(seed, idx))

    def selector_partition(seed):
        scaled = tuple(((value << 2) + value) & 0xFF for value in _topic_60_values(seed, idx))
        seen = 0
        for value in scaled:
            seen |= value
        selector = seen & _topic_60_selector_mask()
        return tuple(bool(value & selector) for value in scaled)

    for partition in (popcount_partition, selector_partition):
        for wanted in (True, False):
            if not any(wanted in partition(seed) for seed in selected):
                selected.append(next(seed for seed in candidates if wanted in partition(seed)))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_60(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        existing = {
            tier: {_oracle_topic_60(seed, idx, tier) for seed in selected}
            for tier in unresolved
        }
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_60(seed, idx, tier) not in existing[tier]
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_60(seed, idx, tier) for seed in selected}) < 2
        }
    if not any(
        _oracle_topic_60(seed, idx, 0)
        != _oracle_topic_60_unvalidated(seed, idx, 0)
        for seed in selected
    ):
        selected.append(next(
            seed for seed in candidates if seed not in selected
            and _oracle_topic_60(seed, idx, 0)
            != _oracle_topic_60_unvalidated(seed, idx, 0)
        ))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8 or not all(
        {outcome for seed in selected for outcome in partition(seed)} == {False, True}
        for partition in (popcount_partition, selector_partition)
    ):
        raise ValueError("topic 60 seeds do not span required branches")
    if any(
        len({_oracle_topic_60(seed, idx, tier) for seed in selected}) < 2
        for tier in range(4)
    ):
        raise ValueError("topic 60 seeds do not discriminate")
    return tuple(selected)


# Shared C helper snippets (parameterized by idx so they co-compile). ------- #
def _c_ilog2(idx):
    return (
        "/* Fast integer floor(log2(x)) via shift-and-OR binary search\n"
        " * (Anderson, Bit Twiddling Hacks). All operands unsigned -> shifts\n"
        " * fully specified by ISO C11 6.5.7; returns 0 for x == 0. */\n"
        "static int ilog2_%d(unsigned int x) {\n" % idx +
        "    unsigned int v = x;\n"
        "    int r = 0;\n"
        "    if (v & 0xFFFF0000u) { v >>= 16; r |= 16; }\n"
        "    if (v & 0x0000FF00u) { v >>= 8;  r |= 8;  }\n"
        "    if (v & 0x000000F0u) { v >>= 4;  r |= 4;  }\n"
        "    if (v & 0x0000000Cu) { v >>= 2;  r |= 2;  }\n"
        "    if (v & 0x00000002u) {           r |= 1;  }\n"
        "    return r;\n"
        "}\n"
    )


def _c_popcount(idx):
    return (
        "/* Population count via shift-and-mask (unsigned -> ISO C11 6.5.7). */\n"
        "static int popcount_%d(unsigned int x) {\n" % idx +
        "    int c = 0;\n"
        "    while (x != 0u) { c += (int)(x & 1u); x >>= 1; }\n"
        "    return c;\n"
        "}\n"
    )


def _c_revbyte(idx):
    return (
        "/* Reverse the low 8 bits of x via masked shifts (the classic\n"
        " * swap-by-halves bit-reversal hack); unsigned -> ISO C11 6.5.7. */\n"
        "static unsigned int revbyte_%d(unsigned int x) {\n" % idx +
        "    unsigned int b = x & 0xFFu;\n"
        "    b = ((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4);\n"
        "    b = ((b & 0xCCu) >> 2) | ((b & 0x33u) << 2);\n"
        "    b = ((b & 0xAAu) >> 1) | ((b & 0x55u) << 1);\n"
        "    return b & 0xFFu;\n"
        "}\n"
    )


def _c_floor_mod(idx, mod, *, normalized=True):
    """Emit an unsigned, INT_MIN-safe floor-mod helper for one modulus."""
    if not normalized:
        return (
            "static unsigned int floor_mod_%d(int value) {\n" % idx
            + "    return (unsigned int)value %% %du;\n" % mod
            + "}\n"
        )
    return (
        "static unsigned int floor_mod_%d(int value) {\n" % idx
        + "    if (value >= 0) return (unsigned int)value %% %du;\n" % mod
        + "    unsigned int magnitude = 0u - (unsigned int)value;\n"
        + "    unsigned int rem = magnitude %% %du;\n" % mod
        + "    return rem == 0u ? 0u : %du - rem;\n" % mod
        + "}\n"
    )


def _c_bounded_value(mul, add, mod):
    """Emit one small unsigned value without a signed additive remainder."""
    return (
        "        unsigned int v = m + (unsigned int)i * %du + %du;\n"
        % (mul, add)
        + "        while (v >= %du) v -= %du;\n" % (mod, mod)
    )


def _remove_floor_mod_normalization(code, idx, mod):
    """Mutate the signed-input map while retaining a used helper definition."""
    safe = _c_floor_mod(idx, mod)
    unsafe = _c_floor_mod(idx, mod, normalized=False)
    if code.count(safe) != 1:
        raise ValueError("topic 60 floor-mod helper is not unique")
    return code.replace(safe, unsafe, 1)


# --------------------------------------------------------------------------- #
# Level 0 -- compact: build array, single XOR/OR fold of fast-ilog2 + parity.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_60(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _c_ilog2(idx) + "\n"
        + _c_floor_mod(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int m = floor_mod_%d(seed);\n" % idx +
        "    int acc = 0;       /* XOR-fold of fast floor(log2) */\n"
        "    int par = 0;       /* OR-fold of low-bit parity */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _c_bounded_value(mul, add, mod) +
        "        acc ^= ilog2_%d(v);\n" % idx +
        "        par |= (int)(v & 1u);\n"
        "    }\n"
        "    /* fast *8 of the parity bit via a shift, then XOR-mix. */\n"
        "    return acc ^ (par << 3);\n"
        "}\n"
    )
    reasoning = (
        "f_%d collapses the seed into a working modulus m in [0, %d) -- so even a large forced input "
        "stays bounded -- then builds %d values v in [0, %d) and folds them in a single pass: it "
        "XOR-accumulates each value's fast floor(log2) (the highest-set-bit index, found by the "
        "shift-and-OR binary-search hack from Anderson's Bit Twiddling Hacks) and OR-accumulates the "
        "low-bit parity. Per ISO C11 6.5.7 every shift operand is unsigned so the shifts are fully "
        "defined; each ilog2 result is at most %d (the width of the bounded value) and the parity bit "
        "is 0 or 1, so per SEI CERT INT30-C/INT32-C no intermediate -- the XOR fold, the parity, or the "
        "final (par << 3) -- can overflow an int. Distinct seeds yield distinct folds, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, n, mod, _ilog2(mod - 1))
    )
    instruction = (
        "Implement int %s(int seed) using only bit-level fast math (shifts/masks/OR/XOR, no * / %%): "
        "map the seed into [0, %d), generate %d values, XOR-fold the fast floor(log2) (highest set "
        "bit) of each while OR-folding the low-bit parity, and return the XOR of the accumulator with "
        "the parity shifted left by 3." % (fn, mod, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + popcount filter: keep even-popcount values, then sum ilog2.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_60(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _c_popcount(idx) + "\n"
        + _c_ilog2(idx) + "\n"
        + _c_floor_mod(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int m = floor_mod_%d(seed);\n" % idx +
        "    unsigned int kept[%d];\n" % n +
        "    size_t k = 0;\n"
        "    /* Stage 1: filter -- keep only values with EVEN population count. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _c_bounded_value(mul, add, mod) +
        "        if ((popcount_%d(v) & 1) == 0) { kept[k++] = v; }\n" % idx +
        "    }\n"
        "    /* Stage 2: reduce -- sum the fast floor(log2) of the kept values. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        total += ilog2_%d(kept[i]);\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d collapses the seed into m in [0, %d) (so a large forced input cannot escape the bound), "
        "generates %d unsigned values v in [0, %d), then runs a two-stage bit-hack pipeline. Stage 1 "
        "is a FILTER: it counts each value's set bits with a shift-and-mask population-count loop and "
        "keeps only the values whose popcount is even (popcount & 1 == 0). Stage 2 REDUCES the kept "
        "values by summing each one's fast floor(log2) (highest-set-bit index via the shift-and-OR "
        "hack). Per ISO C11 6.5.7 every shift operand is unsigned so the shifts are fully defined; each "
        "ilog2 is at most %d and at most %d values are kept, so the sum is tiny and per SEI CERT "
        "INT30-C/INT32-C cannot overflow. Distinct seeds keep different subsets and yield distinct "
        "sums, so the testbench discriminates against any constant-return stub." %
        (idx, mod, n, mod, _ilog2(mod - 1), n)
    )
    instruction = (
        "Implement int %s(int seed) using only bit-level math (shifts/masks, no * / %%): map the seed "
        "into [0, %d), generate %d values, keep only those whose population count (number of set bits) "
        "is even, then return the sum of the fast floor(log2) (highest set bit) of the kept values." %
        (fn, mod, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array record + TWO folded quantities (weighted lg + rev).  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_60(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Cell_%d { unsigned int value; int lg; unsigned int rev; };\n\n" % idx
        + _c_ilog2(idx) + "\n"
        + _c_revbyte(idx) + "\n"
        + _c_floor_mod(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int m = floor_mod_%d(seed);\n" % idx +
        "    struct Cell_%d cells[%d];\n" % (idx, n) +
        "    /* Build records carrying value, fast log2, and reversed low byte. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _c_bounded_value(mul, add, mod) +
        "        cells[i].value = v;\n"
        "        cells[i].lg = ilog2_%d(v);\n" % idx +
        "        cells[i].rev = revbyte_%d(v);\n" % idx +
        "    }\n"
        "    /* Quantity A: weighted sum of lg, weight (i+1), via shift-free\n"
        "     * repeated addition (no multiply); all terms tiny so bounded. */\n"
        "    int wsum = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        size_t w = i + 1;\n"
        "        for (size_t r = 0; r < w; ++r) { wsum += cells[i].lg; }\n"
        "    }\n"
        "    /* Quantity B: XOR-fold of the reversed bytes. */\n"
        "    unsigned int xrev = 0u;\n"
        "    for (size_t i = 0; i < %d; ++i) { xrev ^= cells[i].rev; }\n" % n +
        "    /* Fold both: fast *4 of xrev via a shift, then XOR-mix. */\n"
        "    return wsum ^ (int)(xrev << 2);\n"
        "}\n"
    )
    reasoning = (
        "f_%d collapses the seed into m in [0, %d) and builds a struct Cell array carrying, per value, "
        "the value itself, its fast floor(log2) (shift-and-OR highest-set-bit hack), and its low byte "
        "bit-reversed (the swap-by-halves masked-shift hack). It then folds TWO derived quantities: "
        "quantity A is a weighted sum of the lg field with weight (i+1), and quantity B is an XOR-fold "
        "of the reversed bytes, combined as A ^ (B << 2). Per ISO C11 6.5.7 every shift operand is "
        "unsigned so the shifts are fully defined. Bounds: each lg <= %d, the weight <= %d, and there "
        "are %d cells, so quantity A <= %d (a tiny constant) and quantity B is a byte XOR-fold (< 256); "
        "thus per SEI CERT INT30-C/INT32-C no intermediate can overflow an int. Distinct seeds yield "
        "distinct cells and distinct folds, so the testbench discriminates against any constant-return "
        "stub." % (idx, mod, _ilog2(mod - 1), n, n, _ilog2(mod - 1) * n * (n + 1) // 2)
    )
    instruction = (
        "Implement int %s(int seed) using only bit-level fast math (shifts/masks/XOR, no * / %% on the "
        "data): map the seed into [0, %d), build %d records each holding a value, its fast floor(log2) "
        "(highest set bit), and its low byte bit-reversed; then return the position-weighted sum of the "
        "log2 fields XORed with (the XOR of all reversed bytes shifted left by 2)." % (fn, mod, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- one-arena linked list (fast shift-add scale), two walks.          #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_60(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d { unsigned int value; struct Node_%d *next; };\n\n" % (idx, idx)
        + _c_ilog2(idx) + "\n"
        + _c_floor_mod(idx, mod) + "\n"
        "/* Traversal 1: OR-reduce all node values into a seen-bits mask. */\n"
        "static unsigned int seen_mask_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned int seen = 0u;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        seen |= cur->value;\n"
        "    }\n"
        "    return seen;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): XOR-fold the fast log2 of nodes whose value\n"
        " * shares a bit with the seen mask. */\n"
        "static int fold_shared_%d(const struct Node_%d *head, unsigned int seen) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = fold_shared_%d(head->next, seen);\n" % idx +
        "    if ((head->value & seen) != 0u) return ilog2_%d(head->value) ^ rest;\n" % idx +
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int m = floor_mod_%d(seed);\n" % idx +
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n"
        % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _c_bounded_value(mul, add, mod) +
        "        /* fast *5 via shift-add ((v<<2)+v), masked into a byte. */\n"
        "        unsigned int scaled = ((v << 2) + v) & 0xFFu;\n"
        "        nodes[i].value = scaled;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    unsigned int seen = seen_mask_%d(head);\n" % idx +
        "    seen &= 0x55u; /* retain alternating lanes for a selective mask */\n"
        "    int acc = fold_shared_%d(head, seen);\n" % idx +
        "    free(nodes);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d collapses the seed into m in [0, %d), then for each of %d values applies a fast "
        "multiply-by-5 via shift-add ((v<<2)+v) masked into a byte (so the scaled value stays in "
        "[0, 256)) and links it into one exact struct Node arena. It "
        "then makes two traversals: traversal 1 OR-reduces every node value and retains alternating "
        "lanes as a selective seen-bits mask, and "
        "a recursive traversal 2 XOR-folds the fast floor(log2) (shift-and-OR highest-set-bit hack) of "
        "every node whose value shares a bit with that mask. Per ISO C11 6.5.7 every shift operand is "
        "unsigned so the shifts are fully defined; each ilog2 is at most 7 (an 8-bit value) and the XOR "
        "fold stays a small int, so per SEI CERT INT30-C/INT32-C nothing overflows. The arena is freed "
        "on success and allocation failure returns -1 per SEI CERT MEM31-C. Distinct seeds yield "
        "distinct lists and folds, so the testbench discriminates against any constant-return stub." %
        (idx, mod, n)
    )
    instruction = (
        "Implement int %s(int seed) using only bit-level fast math (shift-add multiply, masks, OR/XOR, "
        "no * / %% on the data): map the seed into [0, %d), build %d values each fast-scaled by 5 via "
        "((v<<2)+v) and masked to a byte, link them in one arena, OR-reduce all values and retain "
        "alternating lanes as a seen-bits mask, then return the XOR-fold of the fast floor(log2) of "
        "every node sharing a bit with that mask. Free the arena." % (fn, mod, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 60 oracle seeds do not discriminate")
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
        "topic": "Bit-level Hacks: Fast Math with Bitshifts",
    }


def gen_topic_60_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every fast-bitshift tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_60(seed, idx, complexity),
            discriminates_because=f"fast-bitshift-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_60.gen_tests = gen_topic_60_tests


def gen_topic_60_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for fast bitshift math."""
    from mutation_library import (
        FamilyContext,
        gen_via_mutation_lib,
        scale_entry_return_expressions,
    )

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_60(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_60(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
                "missing_input_validation": lambda code: (
                    _remove_floor_mod_normalization(
                        code, idx, 65 + idx % 59)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_60_unvalidated(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "missing_input_validation",
        ],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_60.gen_negatives = gen_topic_60_negatives
