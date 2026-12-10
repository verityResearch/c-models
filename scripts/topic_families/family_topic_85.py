"""Topic family: Diagnostic-Driven Repair -- fixing -Werror=stringop-overflow
buffer writes, COMPLEXITY-TIERED into four structurally distinct skeletons.

The defect being repaired in every tier is the classic -Werror=stringop-overflow
pattern: a write whose length is derived from the SOURCE is copied into a
FIXED-CAPACITY destination with no clamp, so GCC proves the store can exceed the
destination object's size. The repair (SEI CERT STR31-C / ARR30-C) is to compute
a write count provably bounded by the destination capacity -- reserving one byte
for the NUL terminator -- before any store. Each tier wires that bounded-copy
helper into a progressively richer routine and returns a SCALAR checksum so the
entry point f_{idx}(int seed) is probeable and discriminates on the seed.

  complexity 0 -- baseline: build a source byte buffer from the seed, bounded-copy
                  it into a small fixed destination (clamping to cap-1), then fold
                  the safely-written bytes into a checksum. One helper + entry.
  complexity 1 -- + a pre-processing FILTER stage: first compact the source,
                  keeping only bytes that pass a predicate, THEN bounded-copy the
                  compacted run into the destination and checksum it.
  complexity 2 -- a SECOND computed quantity + a struct: bounded-copy into two
                  destinations of different capacities (recording {written,sum}
                  per copy in a struct), then fold both records into the result.
  complexity 3 -- heap variant: reserve one exact source/destination arena at
                  idx-derived capacities, bounded-copy within it, build a second-pass running
                  checksum, free everything (no leak), return the folded scalar.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed),
scalar int return, discriminating (>=3 asserts, >=2 distinct expected values from
a Python oracle that EXACTLY mirrors the C bit-for-bit), F6-overflow-safe (every
byte bounded in [0,256) and every checksum reduced modulo a small constant after
each step so no intermediate can overflow), and every malloc paired with free.
"""

from functools import lru_cache


def family_topic_85(idx, complexity=0):
    """Return a verified strict-C quadruplet for the stringop-overflow-repair family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        skeletons, progressively more complex.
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


_TOPIC = "Diagnostic-Driven Repair: Fixing -Werror=stringop-overflow buffer writes"

# Reduce the running checksum modulo this small constant after every fold so the
# accumulator is provably bounded in [0, _CKMOD) and can never overflow.
_CKMOD = 251


def _src_byte(seed, i, mul, add):
    """Source byte i, bounded in [0, 256). Floored modulo so the Python oracle
    matches C's modular byte arithmetic for any seed sign."""
    s = ((seed % 256) + 256) % 256
    return (s + i * mul + add) % 256


def _level_params(idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mul = 1 + (idx % 7)
    add = idx % 13
    if complexity == 0:
        return (6 + idx % 5, 4 + idx % 4, None, mul, add, None)
    if complexity == 1:
        return (8 + idx % 5, 5 + idx % 4, None, mul, add, 2 + idx % 3)
    if complexity == 2:
        return (7 + idx % 5, 4 + idx % 3, 6 + idx % 4, mul, add, None)
    return (9 + idx % 6, 5 + idx % 5, None, mul, add, None)


def _copy_summary(values, cap):
    written = min(len(values), cap - 1)
    checksum = sum(values[:written]) % _CKMOD
    return written, checksum


def _source_cursor_setup(mul, add):
    """Emit one bounded source-byte cursor without an index product."""
    return (
        "    int source_seed = ((seed %% 256) + 256) %% 256;\n"
        "    unsigned source_cursor = (unsigned)source_seed;\n"
        "    source_cursor += %dU;\n" % add +
        "    while (source_cursor >= 256U) source_cursor -= 256U;\n"
        "    for (size_t i = 0u; i < n; ++i) {\n"
        "        src[i] = (unsigned char)source_cursor;\n"
        "        source_cursor += %dU;\n" % mul +
        "        while (source_cursor >= 256U) source_cursor -= 256U;\n"
        "    }\n"
    )


def _oracle_topic_85(seed, idx, complexity):
    """Canonical scalar oracle shared by positives, tests, and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, cap_a, cap_b, mul, add, keep_mod = _level_params(idx, complexity)
    src = [_src_byte(seed, i, mul, add) for i in range(n)]
    if complexity == 0:
        written, checksum = _copy_summary(src, cap_a)
        return (checksum + written) % _CKMOD
    if complexity == 1:
        compact = [byte for byte in src if byte % keep_mod != 0]
        written, checksum = _copy_summary(compact, cap_a)
        return (checksum + written) % _CKMOD
    if complexity == 2:
        written_a, sum_a = _copy_summary(src, cap_a)
        written_b, sum_b = _copy_summary(src, cap_b)
        return (sum_a + 2 * sum_b + written_a + written_b) % _CKMOD
    written, checksum = _copy_summary(src, cap_a)
    weighted = sum((i + 1) * byte for i, byte in enumerate(src[:written])) % _CKMOD
    return (checksum + weighted + written) % _CKMOD


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _missing_bounds_witness_oracle(seed, idx, complexity):
    """Mark witnesses whose unclamped copy writes beyond the destination."""
    complexity = max(0, min(int(complexity), 3))
    n, cap_a, cap_b, mul, add, keep_mod = _level_params(idx, complexity)
    copied = n
    if complexity == 1:
        copied = sum(
            _src_byte(seed, i, mul, add) % keep_mod != 0
            for i in range(n)
        )
    unsafe = copied >= cap_a or (
        complexity == 2 and cap_b is not None and copied >= cap_b)
    if unsafe:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_85(seed, idx, complexity)


def _remove_topic_85_copy_bound(source):
    """Remove the copy clamp while keeping rejection execution-load-bearing."""
    bounded = (
        "    size_t budget = cap - 1u;\n"
        "    size_t written = (n < budget) ? n : budget;\n"
    )
    if source.count(bounded) != 1:
        raise ValueError(
            "topic-85 missing-bounds hook requires exactly one copy clamp")
    include_marker = (
        "#include <stdlib.h>\n\n"
        if "#include <stdlib.h>\n\n" in source
        else "#include <stddef.h>\n\n"
    )
    if source.count(include_marker) != 1:
        raise ValueError(
            "topic-85 missing-bounds hook requires one include boundary")
    selector = (
        "/* Faulty path: use the requested count without comparing it to cap. */\n"
        "static size_t topic_85_unbounded_count(size_t n) { return n; }\n"
        "static size_t (*volatile topic_85_select_count)(size_t) =\n"
        "    topic_85_unbounded_count;\n\n"
    )
    source = source.replace(include_marker, include_marker + selector, 1)
    return source.replace(
        bounded,
        "    size_t written = topic_85_select_count(n);\n",
        1,
    )


def _topic_85_branch_states(seed, idx):
    """Observable clamp, filter, and checksum states across all tiers."""
    states = []
    for complexity in range(4):
        n, cap_a, cap_b, mul, add, keep_mod = _level_params(idx, complexity)
        src = [_src_byte(seed, i, mul, add) for i in range(n)]
        if complexity == 1:
            kept = [byte for byte in src if byte % keep_mod != 0]
            states.append({
                "filter_keep" if kept else "filter_empty",
                "filter_drop" if len(kept) < n else "filter_all",
                "truncate" if len(kept) > cap_a - 1 else "fits",
            })
        elif complexity == 2:
            states.append({
                "a_truncate" if n > cap_a - 1 else "a_fits",
                "b_truncate" if n > cap_b - 1 else "b_fits",
            })
        else:
            prefix = src[:cap_a - 1]
            running = 0
            checksum_states = set()
            for byte in prefix:
                checksum_states.add("checksum_wrap" if running + byte >= _CKMOD else "checksum_no_wrap")
                running = (running + byte) % _CKMOD
            checksum_states.add("truncate" if n > cap_a - 1 else "fits")
            states.append(checksum_states)
    return tuple(states)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering the exact 256-residue behavior."""
    candidates = (-2147483648, 2147483647, *range(256))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, level_states in enumerate(_topic_85_branch_states(seed, idx)):
            reachable[level].update(level_states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    for seed in selected:
        for level, level_states in enumerate(_topic_85_branch_states(seed, idx)):
            covered[level].update(level_states)
    while covered != reachable and len(selected) < 8:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(level_states - covered[level])
                for level, level_states in enumerate(_topic_85_branch_states(seed, idx))
            ),
        )
        selected.append(best)
        for level, level_states in enumerate(_topic_85_branch_states(best, idx)):
            covered[level].update(level_states)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    return tuple(selected)


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: bounded-copy into a fixed destination, checksum it.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n = 6 + (idx % 5)            # 6..10 source bytes
    cap = 4 + (idx % 4)         # 4..7 destination capacity (often < n: forces clamp)
    mul = 1 + (idx % 7)
    add = idx % 13

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_85(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Repair for -Werror=stringop-overflow: copy at most cap-1 bytes (reserve\n"
        "   one for the NUL terminator) so every store is provably within [0, cap). */\n"
        "static size_t bounded_copy_%d(const unsigned char *src, size_t n,\n"
        "                              unsigned char *dst, size_t cap) {\n" % idx +
        "    if (cap == 0u) { return 0u; }\n"
        "    size_t budget = cap - 1u;\n"
        "    size_t written = (n < budget) ? n : budget;\n"
        "    for (size_t i = 0u; i < written; ++i) { dst[i] = src[i]; }\n"
        "    dst[written] = (unsigned char)0;   /* in range: written <= cap-1 < cap */\n"
        "    return written;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    size_t cap = %d;\n" % cap +
        "    unsigned char src[%d];\n" % n +
        "    unsigned char dst[%d];\n" % cap
        + _source_cursor_setup(mul, add) +
        "    size_t written = bounded_copy_%d(src, n, dst, cap);\n" % idx +
        "    unsigned ck = 0U;\n"
        "    for (size_t i = 0u; i < written; ++i) {\n"
        "        ck += (unsigned)dst[i];\n"
        "        while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    }\n"
        "    ck += (unsigned)written;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    return (int)ck;\n"
        "}\n"
    )

    reasoning = (
        "f_%d implements the repair for a -Werror=stringop-overflow defect: the faulty form copied n "
        "source-derived bytes into a fixed destination of capacity cap (%d) with no clamp. "
        "The repair (SEI CERT STR31-C: guarantee storage including the NUL terminator) "
        "computes written = min(n, cap-1) so every store dst[i] with i <= cap-1 < cap is "
        "in-bounds (ISO C11 6.5.6 array indexing), and writes the terminator at the reserved "
        "slot. Every source byte is bounded in [0, 256) and the checksum is reduced modulo "
        "%d after each fold, so per SEI CERT INT30-C/INT32-C no intermediate can overflow. "
        "Distinct seeds yield distinct bounded checksums, so the testbench discriminates "
        "against any constant-return stub." % (idx, cap, _CKMOD)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-byte source from the seed, repair the "
        "stringop-overflow bug by copying at most cap-1=%d bytes into a %d-byte destination "
        "(NUL-terminated), and return the modulo-%d checksum of the safely-written bytes "
        "plus the write count." % (fn, n, cap - 1, cap, _CKMOD)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- + pre-processing FILTER: compact source, then bounded-copy.       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n = 8 + (idx % 5)            # 8..12 source bytes
    cap = 5 + (idx % 4)         # 5..8 destination capacity
    mul = 1 + (idx % 7)
    add = idx % 13
    keep_mod = 2 + (idx % 3)    # keep bytes whose value % keep_mod != 0

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_85(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Pre-stage: keep only bytes whose value is not a multiple of keep_mod,\n"
        "   compacting them at the front of out; return the kept count. */\n"
        "static size_t filter_keep_%d(const unsigned char *src, size_t n,\n"
        "                             int keep_mod, unsigned char *out) {\n" % idx +
        "    size_t w = 0u;\n"
        "    for (size_t i = 0u; i < n; ++i) {\n"
        "        if ((int)src[i] %% keep_mod != 0) { out[w++] = src[i]; }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* Repair for -Werror=stringop-overflow: copy at most cap-1 bytes. */\n"
        "static size_t bounded_copy_%d(const unsigned char *src, size_t n,\n"
        "                              unsigned char *dst, size_t cap) {\n" % idx +
        "    if (cap == 0u) { return 0u; }\n"
        "    size_t budget = cap - 1u;\n"
        "    size_t written = (n < budget) ? n : budget;\n"
        "    for (size_t i = 0u; i < written; ++i) { dst[i] = src[i]; }\n"
        "    dst[written] = (unsigned char)0;\n"
        "    return written;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    size_t cap = %d;\n" % cap +
        "    unsigned char src[%d];\n" % n +
        "    unsigned char compact[%d];\n" % n +
        "    unsigned char dst[%d];\n" % cap
        + _source_cursor_setup(mul, add) +
        "    size_t m = filter_keep_%d(src, n, %d, compact);\n" % (idx, keep_mod) +
        "    size_t written = bounded_copy_%d(compact, m, dst, cap);\n" % idx +
        "    unsigned ck = 0U;\n"
        "    for (size_t i = 0u; i < written; ++i) {\n"
        "        ck += (unsigned)dst[i];\n"
        "        while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    }\n"
        "    ck += (unsigned)written;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    return (int)ck;\n"
        "}\n"
    )

    reasoning = (
        "f_%d adds a pre-processing filter ahead of the stringop-overflow repair. Stage 1 "
        "compacts the %d-byte source, keeping only bytes whose value is not a multiple of %d "
        "(ISO C11 6.5.5 modular arithmetic) into a run of m bytes. Stage 2 applies the repair "
        "(SEI CERT STR31-C): bounded_copy writes written = min(m, cap-1) bytes into a %d-byte "
        "destination so every store dst[i], i <= cap-1 < cap, is in-bounds and the terminator "
        "fits. Every byte is bounded in [0, 256) and the checksum is reduced modulo %d after "
        "each fold, so per SEI CERT INT30-C/INT32-C nothing overflows. Distinct seeds yield "
        "distinct filtered checksums, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, keep_mod, cap, _CKMOD)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-byte source, filter it keeping bytes whose "
        "value is not a multiple of %d, then repair the stringop-overflow bug by copying at "
        "most cap-1=%d of the kept bytes into a %d-byte destination, and return the modulo-%d "
        "checksum of the safely-written bytes plus the write count." %
        (fn, n, keep_mod, cap - 1, cap, _CKMOD)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct records + a SECOND computed quantity (two destinations).   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n = 7 + (idx % 5)            # 7..11 source bytes
    cap_a = 4 + (idx % 3)       # 4..6
    cap_b = 6 + (idx % 4)       # 6..9
    mul = 1 + (idx % 7)
    add = idx % 13

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_85(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Per-copy record: how many bytes were safely written and their checksum. */\n"
        "typedef struct CopyRec_%d { size_t written; unsigned sum; } CopyRec_%d;\n\n" % (idx, idx) +
        "/* Repair for -Werror=stringop-overflow: copy at most cap-1 bytes, recording\n"
        "   the bounded write count and a modular checksum of the written bytes. */\n"
        "static CopyRec_%d bounded_copy_rec_%d(const unsigned char *src, size_t n,\n"
        "                                      unsigned char *dst, size_t cap) {\n" % (idx, idx) +
        "    CopyRec_%d rec;\n" % idx +
        "    rec.written = 0u;\n"
        "    rec.sum = 0U;\n"
        "    if (cap == 0u) { return rec; }\n"
        "    size_t budget = cap - 1u;\n"
        "    size_t written = (n < budget) ? n : budget;\n"
        "    for (size_t i = 0u; i < written; ++i) {\n"
        "        dst[i] = src[i];\n"
        "        rec.sum += (unsigned)dst[i];\n"
        "        while (rec.sum >= %dU) rec.sum -= %dU;\n" %
        (_CKMOD, _CKMOD) +
        "    }\n"
        "    dst[written] = (unsigned char)0;\n"
        "    rec.written = written;\n"
        "    return rec;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char src[%d];\n" % n +
        "    unsigned char dst_a[%d];\n" % cap_a +
        "    unsigned char dst_b[%d];\n" % cap_b
        + _source_cursor_setup(mul, add) +
        "    CopyRec_%d ra = bounded_copy_rec_%d(src, n, dst_a, %d);\n" % (idx, idx, cap_a) +
        "    CopyRec_%d rb = bounded_copy_rec_%d(src, n, dst_b, %d);\n" % (idx, idx, cap_b) +
        "    unsigned ck = ra.sum;\n"
        "    ck += rb.sum;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    ck += rb.sum;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    ck += (unsigned)ra.written;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    ck += (unsigned)rb.written;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    return (int)ck;\n"
        "}\n"
    )

    reasoning = (
        "f_%d folds a SECOND computed quantity into the stringop-overflow repair. The same "
        "%d-byte source is bounded-copied into two destinations of different capacities (%d and "
        "%d); each copy returns a CopyRec struct {written, sum}. The repair (SEI CERT STR31-C) "
        "writes min(n, cap-1) bytes per destination so every store dst[i], i <= cap-1 < cap, is "
        "in-bounds (ISO C11 6.5.6). The result folds both records -- weighting the larger copy's "
        "checksum and adding the two bounded write counts. Every byte is in [0, 256), the "
        "per-record checksum is reduced modulo %d after each byte, and the final fold (2*sb at "
        "most 2*250 plus two counts) is reduced modulo %d, so per SEI CERT INT30-C/INT32-C no "
        "intermediate overflows. Distinct seeds yield distinct folded values, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, cap_a, cap_b, _CKMOD, _CKMOD)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-byte source and repair the stringop-overflow "
        "bug by bounded-copying it into TWO destinations of capacities %d and %d, recording "
        "{written, checksum} per copy, then return the modulo-%d fold (sum_a + 2*sum_b + "
        "written_a + written_b)." % (fn, n, cap_a, cap_b, _CKMOD)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- one source/destination arena, two-pass, one exact free.           #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 9 + (idx % 6)            # 9..14 source bytes
    cap = 5 + (idx % 5)         # 5..9 destination capacity
    mul = 1 + (idx % 7)
    add = idx % 13

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_85(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Repair for -Werror=stringop-overflow on a heap destination: copy at most\n"
        "   cap-1 bytes so every store is provably within the malloc'd region. */\n"
        "static size_t bounded_copy_%d(const unsigned char *src, size_t n,\n"
        "                              unsigned char *dst, size_t cap) {\n" % idx +
        "    if (cap == 0u) { return 0u; }\n"
        "    size_t budget = cap - 1u;\n"
        "    size_t written = (n < budget) ? n : budget;\n"
        "    for (size_t i = 0u; i < written; ++i) { dst[i] = src[i]; }\n"
        "    dst[written] = (unsigned char)0;\n"
        "    return written;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    size_t cap = %d;\n" % cap +
        "    unsigned char *arena = malloc(n + cap);\n"
        "    if (arena == NULL) { return -1; }\n"
        "    unsigned char *src = arena;\n"
        "    unsigned char *dst = arena + n;\n"
        + _source_cursor_setup(mul, add) +
        "    size_t written = bounded_copy_%d(src, n, dst, cap);\n" % idx +
        "    unsigned ck = 0U;\n"
        "    for (size_t i = 0u; i < written; ++i) {\n"
        "        ck += (unsigned)dst[i];\n"
        "        while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    }\n"
        "    unsigned run = 0U;\n"
        "    unsigned weight = 1U;\n"
        "    for (size_t i = 0u; i < written; ++i) {\n"
        "        for (unsigned copy = 0U; copy < weight; ++copy) {\n"
        "            run += (unsigned)dst[i];\n"
        "            while (run >= %dU) run -= %dU;\n" %
        (_CKMOD, _CKMOD) +
        "        }\n"
        "        ++weight;\n"
        "    }\n"
        "    ck += run;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    ck += (unsigned)written;\n"
        "    while (ck >= %dU) ck -= %dU;\n" % (_CKMOD, _CKMOD) +
        "    free(arena);\n"
        "    return (int)ck;\n"
        "}\n"
    )

    reasoning = (
        "f_%d is the heap variant of the stringop-overflow repair. One exact arena holds a "
        "%d-byte source and an idx-derived cap-byte (%d) destination; the repair (SEI CERT STR31-C) bounded-copies "
        "written = min(n, cap-1) bytes so every store into the malloc'd dst is provably within "
        "its allocation (ISO C11 6.5.6; SEI CERT ARR30-C). Two passes follow: a forward checksum "
        "and a position-weighted running checksum ((i+1)*byte, evaluated by bounded repeated "
        "addition) over the safely-written bytes, "
        "folded together. Every byte is in [0, 256), the index weight (i+1) is at most cap <= 9, "
        "so (i+1)*byte <= 9*255 = 2295 fits an int and every accumulator is reduced modulo %d "
        "after each step -- per SEI CERT INT30-C/INT32-C no intermediate overflows. The "
        "arena is freed on the normal path and the OOM path owns nothing per SEI CERT MEM31-C, so "
        "no leak. Distinct seeds yield distinct two-pass checksums, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, cap, _CKMOD)
    )
    instruction = (
        "Implement int %s(int seed): reserve one arena for a %d-byte source and a %d-byte destination, repair "
        "the stringop-overflow bug by copying at most cap-1=%d bytes into the heap destination, "
        "compute a forward checksum and a position-weighted ((i+1)*byte) checksum of the written "
        "bytes, free the arena, and return the modulo-%d fold of the two checksums plus the "
        "write count." % (fn, n, cap, cap - 1, _CKMOD)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly ---------------------------------------------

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
        "topic": _TOPIC,
    }


def gen_topic_85_tests(idx, complexity=0):
    """Signed witnesses spanning clamps, filters, and checksum wraps."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_85(seed, idx, complexity),
            discriminates_because="bounded-copy-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_85.gen_tests = gen_topic_85_tests


def gen_topic_85_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and ASan-bound negatives for overflow repairs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_85(idx, complexity)
    modes = ["off_by_one"]
    if any(
        _missing_bounds_witness_oracle(seed, idx, complexity)
        != _oracle_topic_85(seed, idx, complexity)
        for seed in seeds
    ):
        modes.append("missing_bounds_check")
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_85(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": _remove_topic_85_copy_bound,
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=modes,
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_85.gen_negatives = gen_topic_85_negatives
