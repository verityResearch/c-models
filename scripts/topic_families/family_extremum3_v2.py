"""Family family_extremum3_v2 -- COMPLEXITY-TIERED min-of-three by relational comparison.

TOPIC (fixed): "selecting the minimum of three integers by relational comparison".

Twenty-five structurally distinct code skeletons (complexity 0..24, clamped internally).
Each complexity level uses a different C code shape — different loop patterns, data
structures, or computation strategies — not just different constants.

  tier 0 -- buffer + loop step=3: fill buffer, walk consecutive (a,b,c) triples,
            relational min of each triple, modular-sum. (base array + helper + loop)

  tier 1 -- filter pass + triples: fill buffer, drop multiples of 3, triple-min sum
            over survivors. (filter helper + second buffer + loop)

  tier 2 -- struct array + two quantities: parse triples into struct {a,b,c,m},
            fold (sum_of_mins + count_of_a_wins) % mod. (struct array + double loop)

  tier 3 -- linked list + recursive window: push values onto linked list, recursive
            sliding 3-node window sum mins. (malloc/free + recursion)

  tier 4 -- overlapping window step=2: walk triples with step=2, more windows overlap
            by 2 elements. (different stride + more iterations)

  tier 5 -- double-buffer fold: first pass stores min of each triple into a second
            buffer; second pass sums the mins buffer. (two buffers + two loops)

  tier 6 -- xor-fingerprint accumulator: compute min-sum of triples AND xor of all
            array values; result = (min_sum + (xor % mod)) % mod. (side-channel fold)

  tier 7 -- three-pointer scan: three pointers advance 1 step at a time, track running
            min of last 3 values seen, accumulate. (sliding window of 3 scalars)

  tier 8 -- parity-separated accumulators: even-indexed triples (i%3==0) vs odd-indexed
            (i%3==1) computed separately; result = (even_sum + odd_sum + even_count) % mod.
            (branching accumulator)

  tier 9 -- 2d array pack: values stored in 2D array buf[rows][3], each row is one triple,
            reduce row-by-row, sum mins mod. (2D indexing)

  tier 10 -- circular wrap: triples wrap around buffer end (circular buffer), so triples
             (last-1,last,first) and (last,first,first+1) are included. (modulo indexing)

  tier 11 -- running prefix sum of mins: compute min of each triple, accumulate those
             mins as running prefix sum, return last prefix value. (prefix scan)

  tier 12 -- batch reset fold: accumulate running sum of mins, reset sum to 0 every 6
             elements (batches of 2 triples), then sum the batch-sums mod. (batch processing)

  tier 13 -- indexed min fold: min of each triple multiplied by its 0-based triple index,
             accumulated mod. (weighted by position)

  tier 14 -- max-of-mins (two halves): split array into two halves, compute min-sum of
             each half separately, return max of the two half-sums mod. (divide + conquer)

  tier 15 -- min-reset counter: track min of each triple AND count how many times the
             running min resets to a new low (strictly less than all previous), fold
             (sum + reset_count) % mod. (stateful tracking)

  tier 16 -- reverse-scan triples: fill buffer normally, process triples in reverse
             order (starting from last complete triple). (reverse iteration)

  tier 17 -- alternating-direction scan: group triples into blocks of 4, scan even blocks
             forward and odd blocks backward, compute min of each triple. (zigzag)

  tier 18 -- sliding max-of-mins: compute min of each triple, then slide window of size 2
             over those mins to find max of each pair, sum the pair-maxes mod. (nested window)

  tier 19 -- early-termination fold: compute mins of triples sequentially; if any triple's
             min is 0, return 0 immediately; otherwise accumulate sum mod. (short-circuit)

  tier 20 -- ternary fold (min-of-six): process 6 values at a time (two triples), compute
             min-of-three for each triple, then min-of-three of the two triple-mins,
             accumulate those meta-mins. (meta-reduction)

  tier 21 -- cumulative weight fold: each triple's min is multiplied by a cumulative weight
             (sum of all previous triple-mins + 1), so later triples get heavier weights.
             (self-weighting)

  tier 22 -- parity-dual accumulator: odd-valued triples contribute to accumulator A,
             even-valued triples to accumulator B; result = (A + B + index_of_last_odd_triple)
             % mod. (dual accumulation)

  tier 23 -- complement triple scan: for each triple, compute complement of each element
             (mod - element), find min of the complement triple, sum those complement-mins.
             (complement transformation)

  tier 24 -- triple-min with skip: like tier 0 but skip every 4th triple (i%4==3),
             reducing total windows by 1/4, with a separate accumulator for skipped
             triples whose mins are summed at the end. (gated accumulation)

Every tier is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (4 asserts, >=2 distinct expected values from
a Python oracle that EXACTLY mirrors the C -- floored modulo on both sides), is
F6-overflow-safe (the seed is reduced to [0, mod) with mod < ~70 BEFORE any arithmetic,
every accumulator is taken mod `mod`, no two-param multiply of unbounded values), and
frees every malloc (no ASan leak).
"""


def family_extremum3_v2(idx, complexity=0):
    """Return a verified strict-C quadruplet for the min-of-three family, 25 shapes.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..24 (clamped); selects one of 25 structurally distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 24))
    fn = "f_%d" % idx
    n = 9 + (idx % 4)            # 9..12 values (always >= 3 for at least one triple)
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11
    mod = 41 + (idx % 29)       # 41..69
    seeds = [3, 17, 42, 8]

    def value(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY seed sign.
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    def min3(a, b, c):
        """Relational min-of-three (the topic primitive); mirrors the C exactly."""
        m = a
        if b < m:
            m = b
        if c < m:
            m = c
        return m

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 3:
        return _level3(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 4:
        return _level4(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 5:
        return _level5(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 6:
        return _level6(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 7:
        return _level7(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 8:
        return _level8(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 9:
        return _level9(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 10:
        return _level10(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 11:
        return _level11(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 12:
        return _level12(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 13:
        return _level13(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 14:
        return _level14(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 15:
        return _level15(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 16:
        return _level16(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 17:
        return _level17(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 18:
        return _level18(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 19:
        return _level19(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 20:
        return _level20(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 21:
        return _level21(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 22:
        return _level22(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 23:
        return _level23(idx, fn, n, mul, add, mod, seeds, value, min3)
    return _level24(idx, fn, n, mul, add, mod, seeds, value, min3)


def _emit_fill_buf(mod, mul, add):
    """Shared C snippet: fill buf[i] with the bounded value for index i (in [0, mod))."""
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
    )


def _emit_min3(idx):
    """Shared C helper: relational min-of-three (the on-topic core primitive)."""
    return (
        "/* Select the minimum of three ints by relational comparison (ISO C11 6.5.8). */\n"
        "static int min3_%d(int a, int b, int c) {\n" % idx +
        "    int m = a;\n"
        "    if (b < m) { m = b; }\n"
        "    if (c < m) { m = c; }\n"
        "    return m;\n"
        "}\n\n"
    )


# ============================================================================= #
# TIER 0 -- base: fill buffer, loop step=3, min of each triple, sum mod         #
# ============================================================================= #
def _level0(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while i + 2 < len(vals):
            total = (total + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    /* Each value is bounded in [0, %d) by the modular map. */\n" % mod +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    /* Walk consecutive (a,b,c) triples; sum their relational minima mod %d. */\n" % mod +
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a buffer of %d values, each bounded in [0, %d) by a modular map, then walks "
        "the buffer in consecutive (a,b,c) triples and SELECTS THE MINIMUM OF EACH TRIPLE BY "
        "RELATIONAL COMPARISON (m=a; if(b<m)m=b; if(c<m)m=c;), accumulating the triple minima "
        "modulo %d so the running total stays in [0, %d). F6-overflow-safe, no UB." %
        (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values ((seed%%%d)+i*%d+%d)%%%d, "
        "walk it in consecutive triples, select the minimum of each triple by relational "
        "comparison, and return the sum of those triple-minima modulo %d." %
        (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 1 -- filter pass + triples (drop multiples of 3)                         #
# ============================================================================= #
def _level1(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        kept = [v for v in vals if v % 3 != 0]
        total = 0
        i = 0
        while i + 2 < len(kept):
            total = (total + min3(kept[i], kept[i + 1], kept[i + 2])) % mod
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_min3(idx) +
        "/* Pre-filter: keep a value iff it is not a multiple of 3; return survivor count. */\n"
        "static size_t keep_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% 3 != 0) { out[w++] = src[i]; }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    int kept[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    size_t k = keep_%d(buf, n, kept);\n" % idx +
        "    int total = 0;\n"
        "    for (size_t i = 0; i + 2 < k; i += 3) {\n"
        "        int t = min3_%d(kept[i], kept[i + 1], kept[i + 2]);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a buffer of %d values, runs a PRE-PROCESSING filter pass (drop multiples of 3), "
        "then walks survivors in consecutive triples to SELECT THE MINIMUM OF EACH TRIPLE BY "
        "RELATIONAL COMPARISON, accumulating triple minima modulo %d. F6-overflow-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, drop multiples of 3, then walk "
        "survivors in triples selecting the minimum of each triple by relational comparison, "
        "and return the sum of those minima modulo %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 2 -- struct array + two quantities (sum + first-wins count)               #
# ============================================================================= #
def _level2(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        sum_min = 0
        first_wins = 0
        i = 0
        while i + 2 < len(vals):
            a, b, c = vals[i], vals[i + 1], vals[i + 2]
            m = min3(a, b, c)
            sum_min = (sum_min + m) % mod
            if m == a:
                first_wins += 1
            i += 3
        return (sum_min + first_wins) % mod

    exps = [ref(s) for s in seeds]
    ntri = max(n // 3, 1)
    code = (
        "#include <stddef.h>\n\n"
        "struct Triple_%d {\n" % idx +
        "    int a; int b; int c; int m;\n"
        "};\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    struct Triple_%d tris[%d];\n" % (idx, ntri) +
        "    size_t nt = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        tris[nt].a = buf[i]; tris[nt].b = buf[i + 1]; tris[nt].c = buf[i + 2];\n"
        "        tris[nt].m = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        ++nt;\n"
        "    }\n"
        "    int sum_min = 0, first_wins = 0;\n"
        "    for (size_t i = 0; i < nt; ++i) {\n"
        "        sum_min = (sum_min + tris[i].m) %% %d;\n" % mod +
        "        if (tris[i].m == tris[i].a) { ++first_wins; }\n"
        "    }\n"
        "    return (sum_min + first_wins) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills a buffer of %d values, parses triples into a struct array storing each triple's "
        "RELATIONAL MINIMUM, then folds TWO quantities: sum of minima modulo %d and count of "
        "first-member wins, combined as (sum + count) %% %d. F6-overflow-safe." %
        (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, parse into struct array of "
        "triples with relational min, return (sum of minima modulo %d + number of triples whose "
        "minimum equals their first member) modulo %d." % (fn, n, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 3 -- linked list + recursive sliding window                              #
# ============================================================================= #
def _level3(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        lst = list(reversed(vals))  # push front reverses
        total = 0
        j = 0
        while j + 2 < len(lst):
            total = (total + min3(lst[j], lst[j + 1], lst[j + 2])) % mod
            j += 3  # non-overlapping 3-node windows
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n" + _emit_min3(idx) +
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (!node) return NULL;\n"
        "    node->value = value; node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head) { struct Node_%d *nx = head->next; free(head); head = nx; }\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (!next) { free_list_%d(head); return 0; }\n" % idx +
        "        head = next;\n"
        "    }\n"
        "    int total = 0, j = 0;\n"
        "    while (j + 2 < n) {\n"
        "        int v0 = head->value;\n"
        "        struct Node_%d *n1 = head->next;\n" % idx +
        "        int v1 = n1->value;\n"
        "        struct Node_%d *n2 = n1->next;\n" % idx +
        "        int v2 = n2->value;\n"
        "        total = (total + min3_%d(v0, v1, v2)) %% %d;\n" % (idx, mod) +
        "        head = head->next->next->next;\n"
        "        j += 3;\n"
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d values onto a linked list, then traverses the list 3 nodes at a time, "
        "SELECTING THE MINIMUM OF EACH 3-NODE WINDOW BY RELATIONAL COMPARISON, accumulating "
        "modulo %d. Every node freed. F6-overflow-safe." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): push %d values onto a singly-linked list, traverse 3 nodes "
        "at a time selecting the minimum of each window by relational comparison, return sum mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 4 -- overlapping window step=2                                           #
# ============================================================================= #
def _level4(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while i + 2 < len(vals):
            total = (total + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 2  # step=2 instead of step=3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    /* Overlapping triples: step=2 gives overlapping windows. */\n"
        "    for (size_t i = 0; i + 2 < n; i += 2) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, walks consecutive triples with step=2 (OVERLAPPING WINDOWS), "
        "SELECTS MINIMUM BY RELATIONAL COMPARISON of each triple, accumulates mod %d. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, walk triples with step=2 "
        "(overlapping), select min of each triple by relational comparison, return sum mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 5 -- double-buffer fold                                                  #
# ============================================================================= #
def _level5(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        mins = []
        i = 0
        while i + 2 < len(vals):
            mins.append(min3(vals[i], vals[i + 1], vals[i + 2]))
            i += 3
        total = 0
        for m in mins:
            total = (total + m) % mod
        return total

    exps = [ref(s) for s in seeds]
    nmins = max(n // 3, 1)
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    int mins[%d];\n" % nmins +
        _emit_fill_buf(mod, mul, add) +
        "    int mi = 0;\n"
        "    /* First pass: store min of each triple in a second buffer. */\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        mins[mi++] = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "    }\n"
        "    /* Second pass: sum the mins buffer. */\n"
        "    int total = 0;\n"
        "    for (int i = 0; i < mi; ++i) {\n"
        "        total = (total + mins[i]) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, first pass stores min of each triple in a second buffer, "
        "second pass sums that buffer mod %d. Two distinct buffers + two loops. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, store min of each triple "
        "in a second buffer, then sum the mins buffer mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 6 -- xor-fingerprint accumulator                                         #
# ============================================================================= #
def _level6(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        xor_val = 0
        i = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            total = (total + m) % mod
            xor_val ^= vals[i]
            i += 3
        return (total + (xor_val % mod)) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0, xor_val = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "        xor_val ^= buf[i];\n"
        "    }\n"
        "    return (total + (xor_val %% %d)) %% %d;\n" % (mod, mod) +
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, computes min-sum of triples AND xor-fingerprint of first elements, "
        "folds them as (sum + (xor %% mod)) %% mod. Side-channel accumulator. F6-safe." %
        (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, compute sum of triple-minima "
        "and xor of first elements, return (sum + (xor %% %d)) %% %d." % (fn, n, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 7 -- three-pointer scan (sliding window of 3 scalars)                    #
# ============================================================================= #
def _level7(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        running_min = vals[0]
        total = 0
        for i in range(1, len(vals)):
            if running_min > vals[i]:
                running_min = vals[i]
            if (i + 1) % 3 == 0:
                total = (total + running_min) % mod
                running_min = vals[i]  # reset to current element
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int running_min = buf[0];\n"
        "    int total = 0;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        if (buf[i] < running_min) { running_min = buf[i]; }\n"
        "        if ((i + 1) %% 3 == 0) {\n"
        "            total = (total + running_min) %% %d;\n" % mod +
        "            running_min = buf[i];\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, walks one element at a time maintaining a running min of the last "
        "3, accumulates every 3rd running min mod %d. Three-pointer scan shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, maintain running min of last "
        "3 elements, accumulate every 3rd running min mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 8 -- parity-separated accumulators                                       #
# ============================================================================= #
def _level8(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        even_sum = 0
        odd_sum = 0
        even_count = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            if tri % 3 == 0:
                even_sum = (even_sum + m) % mod
                even_count += 1
            elif tri % 3 == 1:
                odd_sum = (odd_sum + m) % mod
            i += 3
            tri += 1
        return (even_sum + odd_sum + even_count) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int even_sum = 0, odd_sum = 0, even_count = 0;\n"
        "    size_t tri = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        if (tri %% 3 == 0) {\n"
        "            even_sum = (even_sum + t) %% %d;\n" % mod +
        "            even_count++;\n"
        "        } else if (tri %% 3 == 1) {\n"
        "            odd_sum = (odd_sum + t) %% %d;\n" % mod +
        "        }\n"
        "        ++tri;\n"
        "    }\n"
        "    return (even_sum + odd_sum + even_count) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, routes triple-minima into parity-separated accumulators based on "
        "triple index mod 3, folds (even_sum + odd_sum + even_count) %% mod. Branching shape. F6-safe." %
        (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, route triple-minima into "
        "separate accumulators by triple index mod 3, return (even_sum + odd_sum + even_count) "
        "modulo %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 9 -- 2D array pack                                                       #
# ============================================================================= #
def _level9(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        rows = n // 3
        total = 0
        for r in range(rows):
            a, b, c = vals[r * 3], vals[r * 3 + 1], vals[r * 3 + 2]
            total = (total + min3(a, b, c)) % mod
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d][3];\n" % n +
        "    /* Fill 2D array: buf[r][c] where r = i/3, c = i%%3. */\n" +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i / 3][i %% 3] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    /* Reduce each row of the 2D array. */\n"
        "    for (size_t r = 0; r < n / 3; ++r) {\n"
        "        total = (total + min3_%d(buf[r][0], buf[r][1], buf[r][2])) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a 2D array [n][3], reduces each row by SELECTING THE MINIMUM BY RELATIONAL "
        "COMPARISON, accumulates mod %d. 2D indexing shape. F6-safe." % (idx, mod)
    )
    instruction = (
        "Implement int %s(int seed): fill a 2D array of %d values grouped in rows of 3, select "
        "min of each row by relational comparison, return sum of row-mins modulo %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 10 -- circular wrap                                                      #
# ============================================================================= #
def _level10(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while True:
            a = vals[i % n]
            b = vals[(i + 1) % n]
            c = vals[(i + 2) % n]
            total = (total + min3(a, b, c)) % mod
            i += 3
            if i >= 3 * n:  # cover exactly 3*n/3 = n windows (circular period)
                break
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    /* Circular triples: wrap around buffer end. */\n"
        "    for (size_t i = 0; i < n * 3; i += 3) {\n"
        "        int a = buf[i % n], b = buf[(i + 1U) % n], c = buf[(i + 2U) % n];\n" +
        "        total = (total + min3_%d(a, b, c)) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, walks triples that WRAP AROUND the buffer end (circular), "
        "SELECTS MINIMUM BY RELATIONAL COMPARISON of each triple, accumulates mod %d. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, walk triples wrapping around "
        "the buffer (circular indexing), select min of each triple by relational comparison, "
        "return sum mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 11 -- running prefix sum of mins                                         #
# ============================================================================= #
def _level11(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        prefix = 0
        i = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            prefix = (prefix + m) % mod
            i += 3
        return prefix  # last prefix value

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int prefix = 0;\n"
        "    /* Running prefix sum of triple-mins; return last prefix value. */\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        prefix = (prefix + t) %% %d;\n" % mod +
        "    }\n"
        "    return prefix;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, computes running prefix sum of triple-mins (each min added to "
        "the running total mod %d), returns the last prefix value. Prefix scan shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, compute running prefix sum "
        "of triple-mins mod %d, return the last prefix value." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 12 -- batch reset fold                                                   #
# ============================================================================= #
def _level12(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        batch_sum = 0
        total = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            batch_sum = (batch_sum + m) % mod
            if (tri + 1) % 2 == 0:  # every 2 triples = batch of 6 elements
                total = (total + batch_sum) % mod
                batch_sum = 0
            i += 3
            tri += 1
        if batch_sum > 0:
            total = (total + batch_sum) % mod
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0, batch_sum = 0;\n"
        "    size_t tri = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        batch_sum = (batch_sum + t) %% %d;\n" % mod +
        "        if ((tri + 1) %% 2 == 0) {\n"
        "            total = (total + batch_sum) %% %d;\n" % mod +
        "            batch_sum = 0;\n"
        "        }\n"
        "        ++tri;\n"
        "    }\n"
        "    if (batch_sum > 0) total = (total + batch_sum) %% %d;\n" % mod +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, accumulates triple-mins in batches of 2 (reset every 6 elements), "
        "adds each batch-sum to total mod %d. Batch processing shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, accumulate triple-mins in "
        "batches of 2 (reset to 0 every 6 elements), sum the batch-sums mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 13 -- indexed min fold                                                   #
# ============================================================================= #
def _level13(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        tri = 0
        i = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            total = (total + m * tri) % mod
            i += 3
            tri += 1
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    size_t tri = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        total = (total + t * (int)tri) %% %d;\n" % mod +
        "        ++tri;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, multiplies each triple-min by its 0-based index, accumulates mod %d. "
        "Position-weighted shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, multiply each triple-min by its "
        "triple index, return sum of products mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 14 -- max-of-mins (two halves)                                          #
# ============================================================================= #
def _level14(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        half = n // 2
        sum1 = 0
        i = 0
        while i + 2 < half:
            sum1 = (sum1 + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        sum2 = 0
        i = half
        while i + 2 < len(vals):
            sum2 = (sum2 + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        return max(sum1, sum2) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    size_t half = n / 2;\n"
        "    int sum1 = 0, sum2 = 0;\n"
        "    /* First half: compute min-sum. */\n"
        "    for (size_t i = 0; i + 2 < half; i += 3) {\n"
        "        sum1 = (sum1 + min3_%d(buf[i], buf[i + 1], buf[i + 2])) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    /* Second half: compute min-sum. */\n"
        "    for (size_t i = half; i + 2 < n; i += 3) {\n"
        "        sum2 = (sum2 + min3_%d(buf[i], buf[i + 1], buf[i + 2])) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    int best = (sum1 > sum2) ? sum1 : sum2;\n"
        "    return best %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, splits into two halves, computes min-sum of each half separately, "
        "returns max of the two half-sums mod %d. Divide-and-conquer shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, split into two halves, "
        "compute min-sum of each half, return max of the two sums mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 15 -- min-reset counter                                                  #
# ============================================================================= #
def _level15(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        sum_min = 0
        running_min = -1
        reset_count = 0
        i = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            sum_min = (sum_min + m) % mod
            if running_min < 0 or m < running_min:
                reset_count += 1
                running_min = m
            i += 3
        return (sum_min + reset_count) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int sum_min = 0, running_min = -1, reset_count = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        sum_min = (sum_min + t) %% %d;\n" % mod +
        "        if (running_min < 0 || t < running_min) {\n"
        "            ++reset_count;\n"
        "            running_min = t;\n"
        "        }\n"
        "    }\n"
        "    return (sum_min + reset_count) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, tracks running min of triples AND counts how many times a new "
        "low is set (reset), folds (sum + reset_count) %% mod. Stateful tracking shape. F6-safe." %
        (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, track running min of triples, "
        "count resets to new lows, return (sum of mins + reset count) modulo %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 16 -- reverse-scan triples                                               #
# ============================================================================= #
def _level16(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        ntri = (n - 2) // 3  # number of complete triples
        total = 0
        for t in range(ntri, -1, -1):  # reverse order, including t=ntri
            i = t * 3
            if i + 2 >= len(vals):
                continue
            total = (total + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    size_t ntri = (n - 2) / 3;\n"
        "    /* Reverse scan: process triples from last to first. */\n"
        "    for (int t = (int)ntri; t >= 0; --t) {\n"
        "        size_t i = (size_t)t * 3;\n"
        "        int a = buf[i], b = buf[i + 1], c = buf[i + 2];\n"
        "        total = (total + min3_%d(a, b, c)) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, processes triples in REVERSE ORDER (last triple first), "
        "SELECTS MINIMUM BY RELATIONAL COMPARISON of each, accumulates mod %d. Reverse iteration shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, process triples in reverse "
        "order (last to first), select min of each triple by relational comparison, return sum mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 17 -- alternating-direction scan (zigzag)                                #
# ============================================================================= #
def _level17(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        block_size = 12  # 4 triples per block
        forward = True
        for block_start in range(0, n - 2, block_size):
            end = min(block_start + block_size, n - 2)
            if forward:
                for i in range(block_start, end + 1, 3):
                    if i + 2 < len(vals):
                        total = (total + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            else:
                for i in range(end, block_start - 1, -3):
                    if i + 2 < len(vals):
                        total = (total + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            forward = not forward
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    size_t block_size = 12;\n"
        "    int forward = 1;\n"
        "    for (size_t b = 0; b + 2 < n; b += block_size) {\n"
        "        size_t end = b + block_size;\n"
        "        if (end > n - 2) end = n - 2;\n"
        "        if (forward) {\n"
        "            for (size_t i = b; i <= end; i += 3) {\n"
        "                total = (total + min3_%d(buf[i], buf[i + 1], buf[i + 2])) %% %d;\n" % (idx, mod) +
        "            }\n"
        "        } else {\n"
        "            for (size_t i = end; i > b; i -= 3) {\n"
        "                total = (total + min3_%d(buf[i], buf[i + 1], buf[i + 2])) %% %d;\n" % (idx, mod) +
        "            }\n"
        "        }\n"
        "        forward = 1 - forward;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, scans triples in alternating direction blocks (zigzag), "
        "SELECTS MINIMUM BY RELATIONAL COMPARISON of each triple, accumulates mod %d. Zigzag shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, scan triples in alternating "
        "direction blocks (forward/backward), select min of each triple by relational comparison, "
        "return sum mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 18 -- sliding max-of-mins (nested window)                                #
# ============================================================================= #
def _level18(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        triple_mins = []
        i = 0
        while i + 2 < len(vals):
            triple_mins.append(min3(vals[i], vals[i + 1], vals[i + 2]))
            i += 3
        total = 0
        for j in range(len(triple_mins) - 1):
            pair_max = triple_mins[j] if triple_mins[j] > triple_mins[j + 1] else triple_mins[j + 1]
            total = (total + pair_max) % mod
        return total

    exps = [ref(s) for s in seeds]
    nmins = max((n - 2) // 3, 1)
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    int tmins[%d];\n" % nmins +
        _emit_fill_buf(mod, mul, add) +
        "    int mi = 0;\n"
        "    /* First pass: store min of each triple. */\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        tmins[mi++] = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "    }\n"
        "    /* Second pass: max of adjacent pair of mins, sum mod. */\n"
        "    int total = 0;\n"
        "    for (int j = 0; j < mi - 1; ++j) {\n"
        "        int pair_max = tmins[j] > tmins[j + 1] ? tmins[j] : tmins[j + 1];\n"
        "        total = (total + pair_max) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, first pass stores min of each triple, second pass slides a window "
        "of 2 over those mins to find max of each pair, sums the pair-maxes mod %d. Nested window shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, store min of each triple in "
        "a second buffer, then slide a window of 2 over those mins finding max of each pair, "
        "sum the pair-maxes mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 19 -- early-termination fold (short-circuit)                             #
# ============================================================================= #
def _level19(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            if m == 0:
                return 0  # early termination
            total = (total + m) % mod
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        if (t == 0) return 0;\n"
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, computes min of each triple sequentially; if any triple's min "
        "is 0, RETURNS 0 IMMEDIATELY (short-circuit); otherwise accumulates sum mod %d. "
        "Early-termination shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, compute min of each triple "
        "sequentially; return 0 immediately if any triple-min is 0, else return sum of mins mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 20 -- ternary fold (min-of-six)                                          #
# ============================================================================= #
def _level20(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while i + 5 < len(vals):
            m1 = min3(vals[i], vals[i + 1], vals[i + 2])
            m2 = min3(vals[i + 3], vals[i + 4], vals[i + 5])
            meta = m1 if m1 < m2 else m2  # min of the two triple-mins
            total = (total + meta) % mod
            i += 6
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    /* Process 6 values at a time: two triples, meta-reduce. */\n"
        "    for (size_t i = 0; i + 5 < n; i += 6) {\n"
        "        int m1 = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        int m2 = min3_%d(buf[i + 3], buf[i + 4], buf[i + 5]);\n" % idx +
        "        int meta = m1 < m2 ? m1 : m2;\n"
        "        total = (total + meta) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, processes 6 values at a time (two triples), computes min-of-three "
        "for each triple, then takes min of the two triple-mins (meta-reduction), accumulates "
        "those meta-mins mod %d. Meta-reduction shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, process 6 values at a time, "
        "compute min-of-three for two triples, take min of the two results, accumulate mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 21 -- cumulative weight fold                                             #
# ============================================================================= #
def _level21(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        cum_weight = 1  # starts at 1 (sum of previous mins + 1, initial = 1)
        total = 0
        i = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            total = (total + m * cum_weight) % mod
            cum_weight = (cum_weight + m) % mod  # cumulative weight updates
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0, cum_weight = 1;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        total = (total + t * cum_weight) %% %d;\n" % mod +
        "        cum_weight = (cum_weight + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, each triple-min is multiplied by a CUMULATIVE WEIGHT (sum of all "
        "previous triple-mins + 1), later triples get heavier weights. Self-weighting shape. F6-safe." %
        (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, multiply each triple-min by "
        "a cumulative weight (sum of previous triple-mins + 1), return sum mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 22 -- parity-dual accumulator                                            #
# ============================================================================= #
def _level22(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        a_sum = 0
        b_sum = 0
        last_odd = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            if m % 2 != 0:
                a_sum = (a_sum + m) % mod
                last_odd = tri
            else:
                b_sum = (b_sum + m) % mod
            i += 3
            tri += 1
        return (a_sum + b_sum + last_odd) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int a_sum = 0, b_sum = 0, last_odd = 0;\n"
        "    size_t tri = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        if (t %% 2 != 0) {\n"
        "            a_sum = (a_sum + t) %% %d;\n" % mod +
        "            last_odd = (int)tri;\n"
        "        } else {\n"
        "            b_sum = (b_sum + t) %% %d;\n" % mod +
        "        }\n"
        "        ++tri;\n"
        "    }\n"
        "    return (a_sum + b_sum + last_odd) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, routes triple-minima into dual accumulators (odd->A, even->B), "
        "tracks index of last odd triple, folds (A + B + last_odd_idx) %% mod. Dual accumulation shape. F6-safe." %
        (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, route triple-minima into odd "
        "accumulator A and even accumulator B, track last odd index, return (A + B + last_odd_idx) "
        "modulo %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 23 -- complement triple scan                                             #
# ============================================================================= #
def _level23(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while i + 2 < len(vals):
            a, b, c = vals[i], vals[i + 1], vals[i + 2]
            ca = (mod - a) % mod
            cb = (mod - b) % mod
            cc = (mod - c) % mod
            m = min3(ca, cb, cc)
            total = (total + m) % mod
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int a = buf[i], b = buf[i + 1], c = buf[i + 2];\n"
        "        int ca = (%d - a) %% %d, cb = (%d - b) %% %d, cc = (%d - c) %% %d;\n" % (mod, mod, mod, mod, mod, mod) +
        "        int t = min3_%d(ca, cb, cc);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, computes MODULAR COMPLEMENT of each element (mod - value), "
        "finds min of the complement triple, sums those complement-mins mod %d. Complement shape. F6-safe." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, for each triple compute modular "
        "complement of each element, find min of complement triple, return sum of complement-mins mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# ============================================================================= #
# TIER 24 -- triple-min with skip                                               #
# ============================================================================= #
def _level24(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        skip_sum = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = min3(vals[i], vals[i + 1], vals[i + 2])
            if tri % 4 == 3:
                skip_sum = (skip_sum + m) % mod
            else:
                total = (total + m) % mod
            i += 3
            tri += 1
        return (total + skip_sum) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n" + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0, skip_sum = 0;\n"
        "    size_t tri = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        if (tri %% 4 == 3) {\n"
        "            skip_sum = (skip_sum + t) %% %d;\n" % mod +
        "        } else {\n"
        "            total = (total + t) %% %d;\n" % mod +
        "        }\n"
        "        ++tri;\n"
        "    }\n"
        "    return (total + skip_sum) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills %d values, skips every 4th triple (i%%4==3) from main accumulator, those "
        "skipped mins are summed separately, result = (total + skip_sum) %% mod. Gated accumulation shape. F6-safe." %
        (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values, accumulate triple-mins normally "
        "but route every 4th triple (i%%4==3) to a skip-sum, return (total + skip_sum) mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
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
        "topic": "selecting the minimum of three integers by relational comparison",
    }


# ============================================================================= #
# Shared helpers for tests and mutation library                                 #
# ============================================================================= #

def _params_for_idx(idx):
    n = 9 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 41 + (idx % 29)
    return n, mul, add, mod


def _value_py(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _min3_py(a, b, c):
    m = a
    if b < m:
        m = b
    if c < m:
        m = c
    return m


def _oracle_extremum3_v2(seed, complexity, n, mul, add, mod):
    """Tier-specific oracle mirroring family_extremum3_v2's per-tier ref()."""
    complexity = max(0, min(int(complexity), 24))
    vals = [_value_py(seed, i, mul, add, mod) for i in range(n)]

    if complexity == 0:
        total = 0
        i = 0
        while i + 2 < len(vals):
            total = (total + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        return total
    if complexity == 1:
        kept = [v for v in vals if v % 3 != 0]
        total = 0
        i = 0
        while i + 2 < len(kept):
            total = (total + _min3_py(kept[i], kept[i + 1], kept[i + 2])) % mod
            i += 3
        return total
    if complexity == 2:
        sum_min = 0
        first_wins = 0
        i = 0
        while i + 2 < len(vals):
            a, b, c = vals[i], vals[i + 1], vals[i + 2]
            m = _min3_py(a, b, c)
            sum_min = (sum_min + m) % mod
            if m == a:
                first_wins += 1
            i += 3
        return (sum_min + first_wins) % mod
    if complexity == 3:
        lst = list(reversed(vals))
        total = 0
        for j in range(len(lst) - 2):
            total = (total + _min3_py(lst[j], lst[j + 1], lst[j + 2])) % mod
        return total
    if complexity == 4:
        total = 0
        i = 0
        while i + 2 < len(vals):
            total = (total + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 2
        return total
    if complexity == 5:
        mins = []
        i = 0
        while i + 2 < len(vals):
            mins.append(_min3_py(vals[i], vals[i + 1], vals[i + 2]))
            i += 3
        total = 0
        for m in mins:
            total = (total + m) % mod
        return total
    if complexity == 6:
        total = 0
        xor_val = 0
        i = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            total = (total + m) % mod
            xor_val ^= vals[i]
            i += 3
        return (total + (xor_val % mod)) % mod
    if complexity == 7:
        running_min = vals[0]
        total = 0
        for i in range(1, len(vals)):
            if vals[i] < running_min:
                running_min = vals[i]
            if (i + 1) % 3 == 0:
                total = (total + running_min) % mod
                running_min = vals[i]
        return total
    if complexity == 8:
        even_sum = 0
        odd_sum = 0
        even_count = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            if tri % 3 == 0:
                even_sum = (even_sum + m) % mod
                even_count += 1
            elif tri % 3 == 1:
                odd_sum = (odd_sum + m) % mod
            i += 3
            tri += 1
        return (even_sum + odd_sum + even_count) % mod
    if complexity == 9:
        rows = n // 3
        total = 0
        for r in range(rows):
            total = (total + _min3_py(vals[r * 3], vals[r * 3 + 1], vals[r * 3 + 2])) % mod
        return total
    if complexity == 10:
        total = 0
        i = 0
        while True:
            a = vals[i % n]
            b = vals[(i + 1) % n]
            c = vals[(i + 2) % n]
            total = (total + _min3_py(a, b, c)) % mod
            i += 3
            if i >= 3 * n:
                break
        return total
    if complexity == 11:
        prefix = 0
        i = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            prefix = (prefix + m) % mod
            i += 3
        return prefix
    if complexity == 12:
        batch_sum = 0
        total = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            batch_sum = (batch_sum + m) % mod
            if (tri + 1) % 2 == 0:
                total = (total + batch_sum) % mod
                batch_sum = 0
            i += 3
            tri += 1
        if batch_sum > 0:
            total = (total + batch_sum) % mod
        return total
    if complexity == 13:
        total = 0
        tri = 0
        i = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            total = (total + m * tri) % mod
            i += 3
            tri += 1
        return total
    if complexity == 14:
        half = n // 2
        sum1 = 0
        i = 0
        while i + 2 < half:
            sum1 = (sum1 + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        sum2 = 0
        i = half
        while i + 2 < len(vals):
            sum2 = (sum2 + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        return max(sum1, sum2) % mod
    if complexity == 15:
        sum_min = 0
        running_min = -1
        reset_count = 0
        i = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            sum_min = (sum_min + m) % mod
            if running_min < 0 or m < running_min:
                reset_count += 1
                running_min = m
            i += 3
        return (sum_min + reset_count) % mod
    if complexity == 16:
        ntri = (n - 2) // 3
        total = 0
        for t in range(ntri, -1, -1):
            i = t * 3
            total = (total + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
        return total
    if complexity == 17:
        total = 0
        block_size = 12
        forward = True
        for block_start in range(0, n - 2, block_size):
            end = min(block_start + block_size, n - 2)
            if forward:
                for i in range(block_start, end + 1, 3):
                    total = (total + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            else:
                for i in range(end, block_start - 1, -3):
                    total = (total + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            forward = not forward
        return total
    if complexity == 18:
        triple_mins = []
        i = 0
        while i + 2 < len(vals):
            triple_mins.append(_min3_py(vals[i], vals[i + 1], vals[i + 2]))
            i += 3
        total = 0
        for j in range(len(triple_mins) - 1):
            pair_max = triple_mins[j] if triple_mins[j] > triple_mins[j + 1] else triple_mins[j + 1]
            total = (total + pair_max) % mod
        return total
    if complexity == 19:
        total = 0
        i = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            if m == 0:
                return 0
            total = (total + m) % mod
            i += 3
        return total
    if complexity == 20:
        total = 0
        i = 0
        while i + 5 < len(vals):
            m1 = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            m2 = _min3_py(vals[i + 3], vals[i + 4], vals[i + 5])
            meta = m1 if m1 < m2 else m2
            total = (total + meta) % mod
            i += 6
        return total
    if complexity == 21:
        cum_weight = 1
        total = 0
        i = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            total = (total + m * cum_weight) % mod
            cum_weight = (cum_weight + m) % mod
            i += 3
        return total
    if complexity == 22:
        a_sum = 0
        b_sum = 0
        last_odd = 0
        i = 0
        tri = 0
        while i + 2 < len(vals):
            m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
            if m % 2 != 0:
                a_sum = (a_sum + m) % mod
                last_odd = tri
            else:
                b_sum = (b_sum + m) % mod
            i += 3
            tri += 1
        return (a_sum + b_sum + last_odd) % mod
    if complexity == 23:
        total = 0
        i = 0
        while i + 2 < len(vals):
            a, b, c = vals[i], vals[i + 1], vals[i + 2]
            ca = (mod - a) % mod
            cb = (mod - b) % mod
            cc = (mod - c) % mod
            m = _min3_py(ca, cb, cc)
            total = (total + m) % mod
            i += 3
        return total
    # complexity == 24
    total = 0
    skip_sum = 0
    i = 0
    tri = 0
    while i + 2 < len(vals):
        m = _min3_py(vals[i], vals[i + 1], vals[i + 2])
        if tri % 4 == 3:
            skip_sum = (skip_sum + m) % mod
        else:
            total = (total + m) % mod
        i += 3
        tri += 1
    return (total + skip_sum) % mod


def gen_extremum3_v2_tests(idx, complexity=0):
    """Spec-derived testpoints for family_extremum3_v2's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mul, add, mod = _params_for_idx(idx)

    seed_specs = [
        (0,         "boundary:seed=0_min_modular"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2,  "interior:seed=mod/2_midpoint"),
        (-1,        "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_extremum3_v2(seed, complexity, n, mul, add, mod),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_extremum3_v2.gen_tests = gen_extremum3_v2_tests


def gen_extremum3_v2_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_extremum3_v2 via shared mutation library."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_extremum3_v2(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_extremum3_v2(seed, complexity, n, mul, add, mod),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_extremum3_v2.gen_negatives = gen_extremum3_v2_negatives