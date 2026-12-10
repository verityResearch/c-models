"""Topic family: Diagnostic-Driven Repair -- resolving an ASan heap-buffer-overflow.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Each tier frames the same theme -- the original code wrote
or read past a heap allocation and ASan flagged a heap-buffer-overflow; the
REPAIRED code clamps every index/trip-count to the allocation's real extent --
but grows the surrounding algorithm so the four bodies are genuinely different
control-flow shapes, not the same routine with different constants.

  tier 0 -- baseline repair: malloc a buffer of exactly `n` bytes, fill it from
            a bounded modular map, and return the checksum of those n bytes. The
            bug was a loop bound of `cap` rather than `n`; the fix clamps the
            trip count to n so every src[i]/dst[i] is in bounds.

  tier 1 -- + a second pre/post stage: after building the buffer, a SECOND helper
            pass copies only the bytes that pass a predicate (value not a
            multiple of 3) into a compacted heap buffer sized to the survivor
            count, then sums those. Two allocations, a filter helper -- the
            classic "off-by-one in the compaction write index" bug, repaired by
            sizing the destination to the exact survivor count.

  tier 2 -- a richer data structure + a second computed quantity: parse the
            bytes into a malloc'd `struct Cell {int val; int run;}` record array,
            run-length annotate each cell with its run length, and fold TWO
            quantities (a checksum and a max-run) into the scalar result. The
            historical overflow was indexing the record array with the raw byte
            count instead of the cell count.

  tier 3 -- heap singly-linked list + two passes: link each bounded byte within
            one exact malloc'd `struct Node` arena, traverse to derive an integer mean
            threshold, then a recursive second pass sums every node value at most
            that threshold. The original defect dereferenced one node past the
            tail (a heap-buffer-overflow on the node array the naive version
            used); the linked rewrite + a strict NULL guard removes the hazard.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers, all helpers suffixed with idx so samples co-compile), entry fn
f_{idx}(int seed) returning a scalar int, discriminating testbench (>=4 asserts,
>=2 distinct expected values from a Python oracle that mirrors the C bit-for-bit
using floored modulo), F6-overflow-safe (every byte value bounded in [0, mod)
with mod < 256 and small fixed counts, so no value, checksum, threshold, or run
length can overflow int), and every malloc paired with free on every path.
"""

from functools import lru_cache


def family_topic_86(idx, complexity=0):
    """Return a verified strict-C quadruplet for the ASan-repair topic family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _level_params(idx)
    seeds = _seeds_for_idx(idx)
    byte_val = lambda seed, i: _byte_val(seed, i, mul, add, mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, byte_val)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, byte_val)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, byte_val)
    return _level3(idx, fn, n, mul, add, mod, seeds, byte_val)


_TOPIC = "Diagnostic-Driven Repair: Resolving an ASan heap-buffer-overflow report"


def _level_params(idx):
    return (5 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30)


def _byte_val(seed, i, mul, add, mod):
    """Mirror C's normalized remainder for every signed-int seed."""
    return (((seed % mod) + mod) % mod + i * mul + add) % mod


def _oracle_topic_86(seed, idx, complexity):
    """Canonical scalar oracle shared by positives, tests, and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod = _level_params(idx)
    vals = [_byte_val(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return sum(vals)
    if complexity == 1:
        return sum(value for value in vals if value % 3 != 0)
    if complexity == 2:
        runs = []
        for i, value in enumerate(vals):
            run = 1
            while i + run < n and vals[i + run] == value:
                run += 1
            runs.append(run)
        return sum(vals) + max(runs)
    threshold = sum(vals) // n
    return sum(value for value in vals if value <= threshold)


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _missing_bounds_witness_oracle(seed, idx, complexity):
    """Every protected call reaches the deliberately undersized allocation."""
    return dict(_MISSING_BOUNDS_EXPECTATION)


def _undersize_topic_86_allocation(source, idx, complexity):
    """Reduce exactly one tier-specific destination allocation by one element."""
    complexity = max(0, min(int(complexity), 3))
    replacements = {
        0: (
            "    unsigned char *buf = malloc(n);\n",
            "    unsigned char *buf = malloc(n - 1u);\n",
        ),
        1: (
            "    unsigned char *kept = malloc(keep);\n",
            "    unsigned char *kept = malloc(keep - 1u);\n",
        ),
        2: (
            "    struct Cell_%d *cells = malloc(n * sizeof *cells);\n" % idx,
            "    struct Cell_%d *cells = malloc((n - 1u) * sizeof *cells);\n" % idx,
        ),
        3: (
            "    struct Node_%d *nodes = malloc(n * sizeof *nodes);\n" % idx,
            "    struct Node_%d *nodes = malloc((n - 1u) * sizeof *nodes);\n" % idx,
        ),
    }
    bounded, undersized = replacements[complexity]
    if source.count(bounded) != 1:
        raise ValueError(
            "topic-86 missing-bounds hook requires exactly one allocation")
    return source.replace(bounded, undersized, 1)


def _topic_86_branch_states(seed, idx):
    """Observable filter, run, wrap, and threshold outcomes in all tiers."""
    n, mul, add, mod = _level_params(idx)
    vals = [_byte_val(seed, i, mul, add, mod) for i in range(n)]
    kept = [value for value in vals if value % 3 != 0]
    run_states = {
        "run_continue" if vals[i] == vals[i - 1] else "run_new"
        for i in range(1, n)
    }
    threshold = sum(vals) // n
    return (
        {"value_wrap" if vals[i] < vals[i - 1] else "value_rise" for i in range(1, n)},
        {
            "filter_keep" if kept else "filter_empty",
            "filter_drop" if len(kept) < n else "filter_all",
        },
        run_states,
        {
            "threshold_le" if value <= threshold else "threshold_gt"
            for value in vals
        },
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering the exact modulo-residue behavior."""
    mod = _level_params(idx)[3]
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, states in enumerate(_topic_86_branch_states(seed, idx)):
            reachable[level].update(states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    for seed in selected:
        for level, states in enumerate(_topic_86_branch_states(seed, idx)):
            covered[level].update(states)
    while covered != reachable and len(selected) < 8:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(states - covered[level])
                for level, states in enumerate(_topic_86_branch_states(seed, idx))
            ),
        )
        selected.append(best)
        for level, states in enumerate(_topic_86_branch_states(best, idx)):
            covered[level].update(states)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    return tuple(selected)


def _byte_cursor_setup(mod, add):
    """Initialize one bounded source-byte cursor without an index product."""
    return (
        "    int byte_seed = ((seed %% %d) + %d) %% %d;\n" %
        (mod, mod, mod) +
        "    unsigned byte_cursor = (unsigned)byte_seed;\n"
        "    byte_cursor += %dU;\n" % add +
        "    while (byte_cursor >= %dU) byte_cursor -= %dU;\n" %
        (mod, mod)
    )


def _fill_buf(mod, mul, add):
    """Fill buf from one bounded cursor, preserving the modular byte map."""
    return (
        _byte_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = (unsigned char)byte_cursor;\n"
        "        byte_cursor += %dU;\n" % mul +
        "        while (byte_cursor >= %dU) byte_cursor -= %dU;\n" %
        (mod, mod) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline repair: size the buffer to n, clamp the loop to n.        #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, byte_val):
    del byte_val
    exps = [_oracle_topic_86(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Repaired: the buffer is sized to n and the loop trips exactly n\n"
        "       times, so every write/read stays inside the malloc'd region. */\n"
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        + _fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total += (int)buf[i];\n"
        "    }\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "The ASan diagnostic 'heap-buffer-overflow WRITE' pointed at a fill loop whose "
        "trip count was an over-large capacity rather than the allocation size n. The "
        "repair sizes buf with malloc(n) and bounds BOTH loops by n, so for all i in "
        "[0, n) the access buf[i] is in [0, n) and per SEI CERT ARR30-C no out-of-bounds "
        "pointer is ever formed. f_%d fills %d bytes from a modular map, each bounded in "
        "[0, %d), so per SEI CERT INT30-C/INT32-C neither a byte nor the bounded checksum "
        "(at most %d) can overflow int. The malloc'd buffer is freed before return per SEI "
        "CERT MEM31-C, and distinct seeds yield distinct checksums (ISO C11 6.5.6 additive "
        "operators), so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, n * mod)
    )
    instruction = (
        "An ASan run reported a heap-buffer-overflow in a routine that mis-sized its fill "
        "loop. Implement int %s(int seed): malloc a buffer of exactly %d bytes, fill byte i "
        "with ((seed%%%d)+i*%d+%d)%%%d, and return the sum of all %d bytes. Free the buffer "
        "before returning." % (fn, n, mod, mul, add, mod, n)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- + a filter/compaction stage into a second exactly-sized buffer.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, byte_val):
    del byte_val
    exps = [_oracle_topic_86(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Predicate: keep a byte iff its value is not a multiple of 3. */\n"
        "static int keep_byte_%d(unsigned char v) {\n" % idx +
        "    return (v %% 3) != 0;\n"
        "}\n\n"
        "/* Compact the kept bytes of src[0..n) into dst[0..*out_w); dst is sized\n"
        "   to the survivor count so the write index never exceeds the alloc. */\n"
        "static void compact_%d(const unsigned char *src, size_t n,\n" % idx +
        "                       unsigned char *dst, size_t *out_w) {\n"
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep_byte_%d(src[i])) {\n" % idx +
        "            dst[w] = src[i];\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    *out_w = w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        + _fill_buf(mod, mul, add) +
        "    /* Count survivors FIRST so the compaction buffer is sized exactly --\n"
        "       the original bug sized it to a guess and overran on the write. */\n"
        "    size_t keep = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep_byte_%d(buf[i])) ++keep;\n" % idx +
        "    }\n"
        "    if (keep == 0) {\n"
        "        free(buf);\n"
        "        return 0;\n"
        "    }\n"
        "    unsigned char *kept = malloc(keep);\n"
        "    if (kept == NULL) { free(buf); return -1; }\n"
        "    size_t w = 0;\n"
        "    compact_%d(buf, n, kept, &w);\n" % idx +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < w; ++i) {\n"
        "        total += (int)kept[i];\n"
        "    }\n"
        "    free(kept);\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "The original heap-buffer-overflow was on the WRITE into the compaction buffer: it "
        "was sized to a guess, so when more bytes survived the filter the write index ran "
        "past the allocation. f_%d repairs this by COUNTING survivors first, then "
        "malloc'ing the destination to exactly that count, so compact's write index w "
        "satisfies w < keep for every store -- per SEI CERT ARR30-C no out-of-bounds "
        "pointer is formed (when keep==0 it short-circuits with no second allocation). The "
        "%d source bytes come from a modular map bounded in [0, %d), so per SEI CERT "
        "INT30-C/INT32-C neither a byte nor the bounded survivor-sum can overflow int. Both "
        "malloc'd buffers are freed on every path per SEI CERT MEM31-C, and distinct seeds "
        "yield distinct filtered sums (ISO C11 6.5.5 modular arithmetic), so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "An ASan run reported a heap-buffer-overflow when compacting filtered bytes into an "
        "under-sized buffer. Implement int %s(int seed): build %d bytes "
        "(((seed%%%d)+i*%d+%d)%%%d), keep only the bytes whose value is not a multiple of "
        "3, copy them into a buffer sized to the survivor count, and return their sum." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-record array + two folded quantities (checksum & max-run).  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, byte_val):
    del byte_val
    exps = [_oracle_topic_86(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Cell_%d {\n" % idx +
        "    int val;\n"
        "    int run;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char *buf = calloc(n, sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        + _fill_buf(mod, mul, add) +
        "    /* Repaired: the record array is sized to the CELL count n (the bug\n"
        "       indexed it with a larger byte capacity, overrunning the heap). */\n"
        "    struct Cell_%d *cells = malloc(n * sizeof *cells);\n" % idx +
        "    if (cells == NULL) { free(buf); return -1; }\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        cells[i].val = (int)buf[i];\n"
        "        size_t r = 1;\n"
        "        size_t j = i + 1;\n"
        "        while (j < n && buf[j] == buf[i]) {\n"
        "            ++r;\n"
        "            ++j;\n"
        "        }\n"
        "        cells[i].run = (int)r;\n"
        "    }\n"
        "    /* Fold TWO quantities: the value checksum and the longest run. */\n"
        "    int checksum = 0;\n"
        "    int max_run = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        checksum += cells[i].val;\n"
        "        if (cells[i].run > max_run) max_run = cells[i].run;\n"
        "    }\n"
        "    int result = checksum + max_run;\n"
        "    free(cells);\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "The historical heap-buffer-overflow indexed the record array with the raw byte "
        "capacity rather than the cell count, writing one or more cells past the "
        "allocation. f_%d sizes cells with malloc(n * sizeof *cells) -- exactly n records "
        "-- and every loop is bounded by n, so per SEI CERT ARR30-C cells[i] is always in "
        "[0, n) and no out-of-bounds pointer is formed. Each cell records its value and its "
        "forward run length, then the routine folds TWO quantities into the scalar result: "
        "the value checksum and the longest run. The %d bytes are bounded in [0, %d) by a "
        "modular map and the run length is at most n, so per SEI CERT INT30-C/INT32-C "
        "neither the checksum (<= %d) nor checksum+max_run can overflow int (ISO C11 6.5.6 "
        "additive operators). Both heap regions are freed before return per SEI CERT "
        "MEM31-C, and distinct seeds yield distinct folded results, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, n * mod)
    )
    instruction = (
        "An ASan run reported a heap-buffer-overflow when filling a record array sized to "
        "the wrong count. Implement int %s(int seed): build %d bytes (((seed%%%d)+i*%d+%d)"
        "%%%d) into a struct-Cell array (n cells), annotate each cell with its forward run "
        "length, and return the value-checksum plus the longest run length." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- heap singly-linked list + mean threshold + recursive second pass.  #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, byte_val):
    del byte_val
    exps = [_oracle_topic_86(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Pass 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned sum = 0U;\n"
        "    unsigned count = 0U;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += (unsigned)cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0;\n"
        "    unsigned mean = 0U;\n"
        "    while (sum >= count) {\n"
        "        sum -= count;\n"
        "        ++mean;\n"
        "    }\n"
        "    return (int)mean;\n"
        "}\n\n"
        "/* Pass 2 (recursive): sum nodes whose value is at most thresh. The strict\n"
        "   NULL guard stops AT the tail -- the original bug walked one node past it,\n"
        "   an out-of-bounds read ASan flagged as a heap-buffer-overflow. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* One exact arena preserves the linked shape without per-node mallocs. */\n"
        "    struct Node_%d *nodes = malloc(n * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx
        + _byte_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        nodes[i].value = (int)byte_cursor;\n"
        "        byte_cursor += %dU;\n" % mul +
        "        while (byte_cursor >= %dU) byte_cursor -= %dU;\n" %
        (mod, mod) +
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "The naive version stored the bytes in a heap array and a second pass dereferenced "
        "one element past the tail -- an out-of-bounds READ ASan reported as a "
        "heap-buffer-overflow. f_%d implements the repair with a singly-linked view over "
        "one exact n-node arena; "
        "list whose traversals terminate on a strict `cur != NULL` / `head == NULL` guard, "
        "so no read past the tail is possible (per SEI CERT ARR30-C/EXP34-C no invalid "
        "pointer is dereferenced). Pass 1 totals the %d values (each bounded in [0, %d) by "
        "a modular map) to derive the integer-mean threshold, and a recursive pass 2 sums "
        "every node value at most that threshold. Because each value < %d and the count is "
        "fixed at n, per SEI CERT INT30-C/INT32-C neither the total (<= %d), the threshold, "
        "nor the bounded result can overflow int (ISO C11 6.5.6 additive operators; bounded "
        "subtraction computes the same non-negative integer-mean quotient). The arena is freed on the "
        "success path and allocation failure returns immediately per SEI CERT MEM31-C; distinct seeds yield distinct "
        "sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, n * mod)
    )
    instruction = (
        "An ASan run reported a heap-buffer-overflow from a second pass that read one past "
        "the end of a heap array. Implement int %s(int seed): push %d bytes "
        "(((seed%%%d)+i*%d+%d)%%%d) onto a singly-linked list, compute the integer mean of "
        "the values, then return the sum of all node values that are at most that mean. "
        "Free the node arena before returning." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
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
        "topic": _TOPIC,
    }


def gen_topic_86_tests(idx, complexity=0):
    """Signed witnesses spanning exact residue behavior and control-flow states."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_86(seed, idx, complexity),
            discriminates_because="asan-repair-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_86.gen_tests = gen_topic_86_tests


def gen_topic_86_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and ASan-bound negatives for heap-overflow repairs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_86(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_86(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": lambda code: (
                    _undersize_topic_86_allocation(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_bounds_check"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_86.gen_negatives = gen_topic_86_negatives
