"""Topic family: "Linking, Loading & ABI: Application Binary Interface (ABI)
stability and padding", COMPLEXITY-TIERED into four structurally distinct
skeletons (complexity 0..3, clamped internally).

Every tier models the heart of ABI layout stability: laying out a sequence of
members of varying size/alignment, inserting the padding the C ABI mandates so
each member lands on a naturally-aligned offset, and rounding the struct size up
to the struct's overall alignment. The classic running-cursor align step is
    offset = (cursor + (align - 1)) & ~(align - 1)
which mirrors what a compiler does for `struct` layout (ISO C11 6.7.2.1p15 -- a
member is at an address suitable for its type; trailing padding rounds sizeof up
to a multiple of _Alignof). Member sizes/aligns are drawn from {1,2,4,8} so every
intermediate is tiny (offsets < 256, derived scalars folded mod < 1000), which is
why no operation can overflow (SEI CERT INT30-C/INT32-C, ARR30-C for the bounded
indices). The signed seed is reduced into [0,3] before any per-member offset is
added, so even INT_MIN/INT_MAX cannot overflow before the table-index remainder.

  Level 0 -- single forward layout pass: build a fixed member-spec array from the
    seed, walk it once accumulating aligned offsets + padding, return a fingerprint
    folded from total size, total padding, and member count.

  Level 1 -- + a second pre/post stage: after laying out, run a SECOND filter pass
    that keeps only members whose offset is itself a multiple of 8 (a separate
    helper) and folds a checksum of their offsets into the result.

  Level 2 -- richer struct-of-records data structure + a second computed quantity:
    a `struct Member` array records {size, align, offset, pad}; the result folds
    BOTH the total trailing-aware sizeof AND a max-alignment-derived second
    quantity (the overall struct alignment) into a packed scalar.

  Level 3 -- heap-allocated singly-linked layout list + recursive second pass:
    every member lives in one bounded arena node carrying its computed offset;
    one recursive traversal sums offsets of members larger than the median size.

Each level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed) with a
scalar int return, discriminates (>=4 asserts, >=2 distinct expected from a Python
oracle that mirrors the C bit-for-bit), F6-overflow-safe (member fields in {1,2,4,8},
small fixed member count, all folds reduced mod a small constant), and frees every
malloc (no ASan leak).
"""

from functools import lru_cache


def family_topic_73(idx, complexity=0):
    """Return a verified strict-C quadruplet for the ABI-padding family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally-distinct
        code skeletons, progressively more elaborate.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # n members in 5..8; FOLD modulus small (< 1000) so every fold stays tiny.
    n = 5 + (idx % 4)
    fold = 251 + (idx % 13)          # 251..263 (small prime-ish modulus)
    # Per-member size/align selector: each member's size is drawn from {1,2,4,8}
    # keyed by (seed, i); the family's spin constants vary the selection per idx.
    spin = 1 + (idx % 3)             # 1..3; never collapses all member sizes
    bias = idx % 7                   # 0..6

    if complexity == 0:
        return _level0(idx, fn, n, fold, spin, bias)
    if complexity == 1:
        return _level1(idx, fn, n, fold, spin, bias)
    if complexity == 2:
        return _level2(idx, fn, n, fold, spin, bias)
    return _level3(idx, fn, n, fold, spin, bias)


# --------------------------------------------------------------------------- #
# Shared oracle helpers (mirror the C bit-for-bit).                            #
# --------------------------------------------------------------------------- #
_SIZES = (1, 2, 4, 8)


def _floor_mod(x, m):
    """Return the canonical residue in [0,m), matching explicit C reduction."""
    return ((x % m) + m) % m


def _member_size(seed_mod, i, spin, bias):
    """Pick member i's size using an already-normalized seed residue."""
    k = (seed_mod + i * spin + bias) % 4
    return _SIZES[k]


def _align_up(cursor, align):
    """C ABI member alignment: round cursor up to a multiple of `align`."""
    return (cursor + (align - 1)) & ~(align - 1)


def _layout(seed, n, spin, bias):
    """Compute (sizes, aligns, offsets, pads, total_size, struct_align).

    For naturally-aligned scalar members, align == size. Mirrors the C cursor
    walk exactly.
    """
    seed_mod = _floor_mod(seed, 4)
    sizes = [_member_size(seed_mod, i, spin, bias) for i in range(n)]
    aligns = sizes[:]  # natural alignment == size for these scalar widths
    offsets = []
    pads = []
    cursor = 0
    struct_align = 1
    for i in range(n):
        aligned = _align_up(cursor, aligns[i])
        pads.append(aligned - cursor)
        offsets.append(aligned)
        cursor = aligned + sizes[i]
        if aligns[i] > struct_align:
            struct_align = aligns[i]
    total_size = _align_up(cursor, struct_align)
    return sizes, aligns, offsets, pads, total_size, struct_align


def _topic_73_params(idx):
    """Return the bounded ABI-layout geometry shared by every tier."""
    return 5 + idx % 4, 251 + idx % 13, 1 + idx % 3, idx % 7


def _topic_73_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n, fold, spin, bias = _topic_73_params(idx)
    sizes, aligns, offsets, pads, total_size, struct_align = _layout(
        seed, n, spin, bias,
    )

    alignment_states = set()
    running_align = 1
    for align in aligns:
        update = align > running_align
        alignment_states.add(update)
        if update:
            running_align = align
    out0 = (total_size + sum(pads) + n) % fold

    stable_states = {offset % 8 == 0 for offset in offsets}
    out1 = total_size % fold
    for offset, size in zip(offsets, sizes):
        if offset % 8 == 0:
            out1 = (out1 + offset + size) % fold

    log2_align = {1: 0, 2: 1, 4: 2, 8: 3}[struct_align]
    packed = ((total_size % 32) << 3) | log2_align
    out2 = (packed + sum(pads)) % fold

    median = sorted(sizes)[(len(sizes) - 1) // 2]
    selected_states = {size > median for size in sizes}
    out3 = (
        total_size
        + sum(offset for offset, size in zip(offsets, sizes) if size > median)
    ) % fold
    return (
        (out0, out1, out2, out3),
        (alignment_states, stable_states, alignment_states, selected_states),
    )


def _oracle_topic_73(seed, idx, complexity=0):
    """Mirror the selected ABI-layout tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_73_observation(seed, idx)[0][tier]


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _c_remainder(value, divisor):
    """Return C11 signed remainder for a positive divisor."""
    magnitude = abs(value) % divisor
    return -magnitude if value < 0 else magnitude


def _missing_bounds_witness_oracle(seed, idx, complexity):
    """Mark raw signed remainders that form a negative size-table index."""
    n, _fold, spin, bias = _topic_73_params(idx)
    seed_mod = _c_remainder(seed, 4)
    for i in range(n):
        k = _c_remainder(seed_mod + i * spin + bias, 4)
        if not 0 <= k < len(_SIZES):
            return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_73(seed, idx, complexity)


def _remove_topic_73_seed_bound(source):
    """Remove exactly the negative-remainder correction before table access."""
    statement = "    if (seed_mod < 0) seed_mod += 4;\n"
    if source.count(statement) != 1:
        raise ValueError(
            "topic-73 missing-bounds hook requires one seed correction")
    return source.replace(statement, "", 1)


def _topic_73_branch_states(seed, idx):
    """Return alignment, stability, alignment, and median-filter states."""
    return _topic_73_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed-boundary witnesses covering every ABI branch."""
    seeds = (-2147483648, 2147483647, -3, -2, -1, 0, 4, 5)
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in seeds:
        outputs, branches = _topic_73_observation(seed, idx)
        for tier in range(4):
            branch_sets[tier].update(branches[tier])
            output_sets[tier].add(outputs[tier])
    assert all(states == {False, True} for states in branch_sets)
    assert all(len(outputs) >= 2 for outputs in output_sets)
    return seeds


def _emit_seed_normalization():
    """C snippet: reduce any signed seed into [0,3] before offset arithmetic."""
    return (
        "    int seed_mod = seed % 4;\n"
        "    if (seed_mod < 0) seed_mod += 4;\n"
    )


def _emit_size_pick(spin, bias):
    """C snippet: compute member i's size (1/2/4/8) into `int sz`/`int al`."""
    return (
        "        int k = (seed_mod + (int)i * %d + %d) %% 4;\n" % (spin, bias) +
        "        int sz = sizes_tbl[k];\n"
        "        int al = sz; /* natural alignment == size for {1,2,4,8} */\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- single forward layout pass -> folded fingerprint.                 #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, fold, spin, bias):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_73(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int sizes_tbl[4] = {1, 2, 4, 8};\n"
        "    size_t n = %d;\n" % n +
        _emit_seed_normalization() +
        "    int cursor = 0;\n"
        "    int total_pad = 0;\n"
        "    int struct_align = 1;\n"
        "    /* Single forward layout pass: align each member, accrue padding. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_size_pick(spin, bias) +
        "        int aligned = (cursor + (al - 1)) & ~(al - 1);\n"
        "        total_pad += aligned - cursor;\n"
        "        cursor = aligned + sz;\n"
        "        if (al > struct_align) struct_align = al;\n"
        "    }\n"
        "    int total_size = (cursor + (struct_align - 1)) & ~(struct_align - 1);\n"
        "    /* Fold three layout facts into a bounded fingerprint. */\n"
        "    unsigned acc = 0U;\n"
        "    acc = (acc + (unsigned)total_size) %% %dU;\n" % fold +
        "    acc = (acc + (unsigned)total_pad) %% %dU;\n" % fold +
        "    acc = (acc + (unsigned)n) %% %dU;\n" % fold +
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models ABI struct layout. It walks %d members whose sizes are drawn from "
        "{1,2,4,8} keyed by (seed,i); for each it rounds the running byte cursor up to the member's "
        "natural alignment via offset=(cursor+(align-1))&~(align-1) -- exactly the padding a C "
        "compiler inserts so each member lands on a suitably-aligned address (ISO C11 6.7.2.1p15) -- "
        "accumulating the inserted padding, then rounds the final size up to the struct's overall "
        "alignment for trailing padding. Every intermediate is tiny: member sizes <= 8 and a "
        "%d-member layout keeps the cursor and total size well under 256, so per SEI CERT "
        "INT30-C/INT32-C no signed overflow is possible; seed is reduced into 0..3 before any bounded "
        "per-member offset is added, and k is then reduced modulo 4 into a valid ARR30-C table index. "
        "The result folds total size, total padding, and member count modulo %d, keeping the scalar "
        "in [0,%d). Distinct seeds give distinct layouts and thus distinct fingerprints, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, n, fold, fold)
    )
    instruction = (
        "Implement int %s(int seed): lay out %d struct members whose sizes come from {1,2,4,8} keyed "
        "by (seed,i), inserting ABI alignment padding (offset rounded up to each member's alignment) "
        "and trailing padding to the struct's alignment, then return (total_size + total_padding + "
        "member_count) modulo %d." % (fn, n, fold)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- layout + SECOND filter pass over offsets (extra helper).          #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, fold, spin, bias):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_73(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Predicate: an offset is 64-bit-word-stable iff it is a multiple of 8. */\n"
        "static int word_stable_%d(int offset) {\n" % idx +
        "    return (offset & 7) == 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int sizes_tbl[4] = {1, 2, 4, 8};\n"
        "    size_t n = %d;\n" % n +
        _emit_seed_normalization() +
        "    int sizes_out[%d];\n" % n +
        "    int offs_out[%d];\n" % n +
        "    int cursor = 0;\n"
        "    int struct_align = 1;\n"
        "    /* Stage 1: forward layout pass, recording each member's size + offset. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_size_pick(spin, bias) +
        "        int aligned = (cursor + (al - 1)) & ~(al - 1);\n"
        "        offs_out[i] = aligned;\n"
        "        sizes_out[i] = sz;\n"
        "        cursor = aligned + sz;\n"
        "        if (al > struct_align) struct_align = al;\n"
        "    }\n"
        "    int total_size = (cursor + (struct_align - 1)) & ~(struct_align - 1);\n"
        "    /* Stage 2: filter pass -- checksum only the word-stable members. */\n"
        "    unsigned acc = (unsigned)total_size %% %dU;\n" % fold +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (word_stable_%d(offs_out[i])) {\n" % idx +
        "            acc = (acc + (unsigned)offs_out[i] +\n"
        "                   (unsigned)sizes_out[i]) %% %dU;\n" % fold +
        "        }\n"
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the ABI layout pass with a SECOND stage. Stage 1 lays out %d members "
        "(sizes from {1,2,4,8}), rounding the running cursor up to each member's alignment "
        "((cursor+(align-1))&~(align-1)) per ISO C11 6.7.2.1p15 and recording every member's size and "
        "offset, then rounds the size up to the struct alignment. Stage 2 is a distinct filter pass: a "
        "helper word_stable() keeps only members whose offset is a multiple of 8 -- the offsets a "
        "64-bit-word ABI guarantees stay put -- and folds a checksum of (offset+size) over those. "
        "Member sizes <= 8 and %d members keep every offset under 256 so per SEI CERT INT30-C/INT32-C "
        "nothing overflows; seed is reduced into 0..3 before the bounded per-member offset, making the "
        "final modulo-4 size-table index valid under ARR30-C, and all "
        "folds are reduced modulo %d into [0,%d). Distinct seeds yield distinct kept-sets and "
        "checksums, so the testbench discriminates against any constant-return stub."
        % (idx, n, n, fold, fold)
    )
    instruction = (
        "Implement int %s(int seed): lay out %d struct members (sizes from {1,2,4,8}) with ABI "
        "alignment padding, recording each member's offset and size; then filter to the members whose "
        "offset is a multiple of 8 and return total_size plus the running sum of (offset+size) over "
        "those members, all modulo %d." % (fn, n, fold)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-of-records + a second computed quantity packed in.         #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, fold, spin, bias):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_73(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Member_%d {\n" % idx +
        "    int size;\n"
        "    int align;\n"
        "    int offset;\n"
        "    int pad;\n"
        "};\n\n"
        "/* log2 of an alignment in {1,2,4,8} -> 0..3. */\n"
        "static int align_log2_%d(int a) {\n" % idx +
        "    int l = 0;\n"
        "    while (a > 1) { a >>= 1; ++l; }\n"
        "    return l;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int sizes_tbl[4] = {1, 2, 4, 8};\n"
        "    size_t n = %d;\n" % n +
        _emit_seed_normalization() +
        "    struct Member_%d members[%d];\n" % (idx, n) +
        "    int cursor = 0;\n"
        "    int struct_align = 1;\n"
        "    int total_pad = 0;\n"
        "    /* Record each member as a {size,align,offset,pad} struct. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_size_pick(spin, bias) +
        "        int aligned = (cursor + (al - 1)) & ~(al - 1);\n"
        "        members[i].size = sz;\n"
        "        members[i].align = al;\n"
        "        members[i].offset = aligned;\n"
        "        members[i].pad = aligned - cursor;\n"
        "        total_pad += members[i].pad;\n"
        "        cursor = aligned + sz;\n"
        "        if (al > struct_align) struct_align = al;\n"
        "    }\n"
        "    int total_size = (cursor + (struct_align - 1)) & ~(struct_align - 1);\n"
        "    /* Two quantities folded in: a packed size word AND the struct alignment. */\n"
        "    int log2_align = align_log2_%d(struct_align);\n" % idx +
        "    int packed = ((total_size %% 32) << 3) | log2_align;\n"
        "    int acc = (packed + total_pad) %% %d;\n" % fold +
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d records the ABI layout in a richer data structure -- an array of "
        "struct Member {size, align, offset, pad} -- and folds TWO computed quantities into the "
        "result. The layout walk rounds the cursor up to each member's alignment per ISO C11 "
        "6.7.2.1p15, stores the member's size/align/offset/inserted-pad, and tracks the maximum "
        "alignment as the struct alignment, finally rounding the size up to it. Quantity A packs the "
        "low 5 bits of total_size shifted left by 3 OR'd with the struct alignment's log2 (0..3, via a "
        "shift loop); quantity B is total padding; the two are summed modulo %d. Member sizes <= 8 over "
        "%d members keep total_size < 256, so total_size%%32 < 32 and (x<<3) < 256 -- per SEI CERT "
        "INT30-C/INT32-C no shift or add overflows -- and seed is reduced into 0..3 before the bounded "
        "per-member offset, producing a valid 0..3 ARR30-C index. Distinct seeds yield distinct packed "
        "words, so the testbench discriminates "
        "against any constant-return stub." % (idx, fold, n)
    )
    instruction = (
        "Implement int %s(int seed): lay out %d struct members (sizes from {1,2,4,8}) into a "
        "struct-array of {size,align,offset,pad}, computing ABI padding and the overall struct "
        "alignment, then return (((total_size mod 32) << 3) | log2(struct_align)) + total_padding, "
        "modulo %d." % (fn, n, fold)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-allocated layout list + recursive second pass.              #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, fold, spin, bias):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_73(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct LField_%d {\n" % idx +
        "    int size;\n"
        "    int offset;\n"
        "    struct LField_%d *next;\n" % idx +
        "};\n\n"
        "/* Recursive pass: sum selected offsets in an unsigned checksum. */\n"
        "static unsigned sum_big_offsets_%d(const struct LField_%d *head, int threshold) {\n"
        % (idx, idx) +
        "    if (head == NULL) return 0U;\n"
        "    unsigned rest = sum_big_offsets_%d(head->next, threshold);\n" % idx +
        "    if (head->size > threshold) {\n"
        "        unsigned combined = rest + (unsigned)head->offset;\n"
        "        if (combined >= %dU) combined -= %dU;\n" % (fold, fold) +
        "        return combined;\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int sizes_tbl[4] = {1, 2, 4, 8};\n"
        "    size_t n = %d;\n" % n +
        _emit_seed_normalization() +
        "    int sorted_sizes[%d];\n" % n +
        "    int cursor = 0;\n"
        "    int struct_align = 1;\n"
        "    struct LField_%d *arena = malloc(sizeof(struct LField_%d[%d]));\n"
        % (idx, idx, n) +
        "    if (arena == NULL) return -1;\n"
        "    struct LField_%d *head = NULL;\n" % idx +
        "    /* Forward layout pass: each member becomes one linked arena node. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_size_pick(spin, bias) +
        "        int aligned = (cursor + (al - 1)) & ~(al - 1);\n"
        "        sorted_sizes[i] = sz;\n"
        "        struct LField_%d *node = &arena[i];\n" % idx +
        "        node->size = sz;\n"
        "        node->offset = aligned;\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "        cursor = aligned + sz;\n"
        "        if (al > struct_align) struct_align = al;\n"
        "    }\n"
        "    int total_size = (cursor + (struct_align - 1)) & ~(struct_align - 1);\n"
        "    /* Lower-median of the sizes via a tiny insertion sort. */\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        int key = sorted_sizes[i];\n"
        "        size_t j = i;\n"
        "        while (j > 0 && sorted_sizes[j - 1] > key) {\n"
        "            sorted_sizes[j] = sorted_sizes[j - 1];\n"
        "            --j;\n"
        "        }\n"
        "        sorted_sizes[j] = key;\n"
        "    }\n"
        "    int median = sorted_sizes[(n - 1) / 2];\n"
        "    /* Recursive second pass over the heap list, then free the arena. */\n"
        "    unsigned acc = sum_big_offsets_%d(head, median);\n" % idx +
        "    acc += (unsigned)total_size;\n"
        "    if (acc >= %dU) acc -= %dU;\n" % (fold, fold) +
        "    free(arena);\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds the ABI layout as a heap-allocated singly-linked list. The forward pass "
        "lays out %d members (sizes from {1,2,4,8}), rounding the cursor up to each member's alignment "
        "((cursor+(align-1))&~(align-1)) per ISO C11 6.7.2.1p15, and malloc's a struct LField node "
        "carrying each member's size and computed offset in one bounded arena (pushed front). After computing the "
        "trailing-aware total size it insertion-sorts a copy of the sizes to find the lower-median "
        "size, then a RECURSIVE traversal sums the offsets of members larger than the median, reducing "
        "modulo %d, and mixes in total_size. The sole arena is freed before return, while allocation "
        "failure returns -1 per SEI CERT MEM31-C. Member sizes <= 8 over "
        "%d members keep offsets < 256, seed is reduced into 0..3 before each bounded offset used for "
        "the valid ARR30-C size-table index, and all folds stay in [0,%d) so per SEI CERT "
        "INT30-C/INT32-C nothing overflows. Distinct seeds yield "
        "distinct layouts and medians, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, fold, n, fold)
    )
    instruction = (
        "Implement int %s(int seed): lay out %d struct members (sizes from {1,2,4,8}) with ABI "
        "alignment padding into one heap-allocated linked arena of {size, offset} nodes, find the "
        "lower-median member size, then (recursively) sum the offsets of members larger than that "
        "median, add total_size, return modulo %d, freeing the arena." % (fn, n, fold)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, seeds, exps, code, reasoning, instruction):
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
        "topic": "Linking, Loading & ABI: Application Binary Interface (ABI) stability and padding",
    }


def gen_topic_73_tests(idx, complexity=0):
    """Spec-derived signed-boundary witnesses spanning every ABI branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_73(seed, idx, complexity),
            discriminates_because=f"abi-layout-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_73.gen_tests = gen_topic_73_tests


def gen_topic_73_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and size-table-bound negatives for ABI layout."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_73(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_73(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: (
                    scale_entry_return_expressions(code, "f_%d" % idx)),
                "missing_bounds_check": _remove_topic_73_seed_bound,
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "missing_bounds_check"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_73.gen_negatives = gen_topic_73_negatives
