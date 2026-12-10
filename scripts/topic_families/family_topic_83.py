"""Topic family: <time.h> monotonic vs wall-clock reasoning, COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (complexity 0..3, clamped internally). The
shared domain is *interval reasoning*: a monotonic clock (CLOCK_MONOTONIC, the
clock_gettime / <time.h> source used for MEASURING durations because it never
jumps backward and is unaffected by NTP / wall-clock steps) yields a sequence of
nanosecond readings; wall-clock time (CLOCK_REALTIME) must NOT be used for an
interval because it can step discontinuously. Every tier synthesizes a small
buffer of monotonic readings from the seed, reasons about the deltas, and returns
a scalar -- no tier calls a real clock function (the readings are derived purely
from the argument so the result is deterministic and verifiable).

  tier 0 -- compact multi-step routine: build an array of monotonic readings,
            difference adjacent pairs into deltas, convert each delta from
            nanoseconds to whole milliseconds (round-half-away-from-zero), and
            return the sum of the millisecond deltas.

  tier 1 -- tier 0 + a pre/post filter stage: after differencing, DROP any delta
            that did not advance (== 0, a valid finite-resolution observation),
            then sum the
            millisecond conversion of the surviving forward-only deltas.

  tier 2 -- a second computed quantity folded in: build the deltas, then compute
            BOTH the total elapsed milliseconds AND the index of the largest
            single delta (the longest stall), and return total_ms*1000 + max_idx
            packed into one scalar (a second statistic over a struct of readings).

  tier 3 -- heap/linked-list variant: build a singly-linked list in one exact-size
            reading-node arena, traverse to derive each delta and the integer mean
            delta, then a recursive second pass sums the millisecond conversion
            of only the deltas that are at least the mean (the "above-average
            stalls"). Pointer-linked structure + recursion + explicit free walk.

Every tier: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed) with
a scalar int return, discriminates on seed (>=4 asserts, >=2 distinct expected
from a Python oracle that EXACTLY mirrors the C bit-for-bit including floored
modulo and round-half-away-from-zero), F6-overflow-safe (the seed is mapped into
[0, mod) with mod < 1000 BEFORE any arithmetic, readings are a bounded cumulative
sum of small per-step increments so every reading, delta, and millisecond value
is provably small, and no two unbounded ints are multiplied), and frees every
malloc on every path.
"""

from functools import lru_cache


def family_topic_83(idx, complexity=0):
    """Return a verified strict-C quadruplet for the monotonic-interval family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every body is globally unique.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    n, base_mod, step_mul, step_add = _params(idx)
    # NS_PER_MS is fixed at 1_000_000 (POSIX clock_gettime nanosecond granularity); per-
    # step increments are scaled into nanoseconds via a small whole-ms factor so
    # the millisecond conversion exercises real rounding while staying tiny.
    seeds = _seeds_for_idx(idx)

    params = (idx, fn, n, base_mod, step_mul, step_add, seeds)
    if complexity == 0:
        return _level0(*params)
    if complexity == 1:
        return _level1(*params)
    if complexity == 2:
        return _level2(*params)
    return _level3(*params)


# --------------------------------------------------------------------------- #
# Shared oracle helpers -- these mirror the C bit-for-bit.                     #
# --------------------------------------------------------------------------- #
def _params(idx):
    return (
        6 + (idx % 4),
        50 + (idx % 30),
        1 + (idx % 7),
        idx % 13,
    )


def _floor_mod(x, m):
    """Floored (non-negative) modulo -- matches the C `((x % m) + m) % m`."""
    return ((x % m) + m) % m


def _step_ns(seed, i, base_mod, step_mul, step_add):
    """Per-step nanosecond increment for reading i, bounded and non-negative.

    Mirrors the C exactly: a small step value in [0, base_mod) scaled to
    nanoseconds. Bounded so any cumulative reading stays far below int range.
    """
    s = _floor_mod(seed, base_mod)
    step = _floor_mod(s + i * step_mul + step_add, base_mod)   # [0, base_mod)
    return step * 100000              # whole-100k-ns steps: <= 79 * 1e5 < 8e6


def _readings(seed, n, base_mod, step_mul, step_add):
    """Cumulative monotonic readings r[0..n-1] (non-decreasing -- never jumps back).

    r[0] = 0; r[i] = r[i-1] + step_ns(i). With n<=9 and step<8e6 ns, the last
    reading is < 9 * 8e6 = 7.2e7 ns, comfortably inside int.
    """
    r = [0]
    for i in range(1, n):
        r.append(r[-1] + _step_ns(seed, i, base_mod, step_mul, step_add))
    return r


def _ns_to_ms(ns):
    """Round a nanosecond count to whole ms, ties away from zero (mirrors C)."""
    if ns >= 0:
        return (ns + 500000) // 1000000
    # Truncate-toward-zero for the negative branch (C integer division).
    q = ns - 500000
    return -((-q) // 1000000)


def _oracle_topic_83(seed, idx, complexity):
    """Canonical scalar oracle shared by positives, tests, and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, base_mod, step_mul, step_add = _params(idx)
    readings = _readings(seed, n, base_mod, step_mul, step_add)
    deltas = [readings[i] - readings[i - 1] for i in range(1, n)]
    if complexity == 0:
        return sum(_ns_to_ms(delta) for delta in deltas)
    if complexity == 1:
        return sum(_ns_to_ms(delta) for delta in deltas if delta > 0)
    if complexity == 2:
        max_index = max(range(len(deltas)), key=deltas.__getitem__)
        return sum(_ns_to_ms(delta) for delta in deltas) * 1000 + max_index
    mean = sum(deltas) // len(deltas)
    return sum(_ns_to_ms(delta) for delta in deltas if delta >= mean)


def _oracle_topic_83_narrow_step_to_uint16(seed, idx, complexity):
    """Bug oracle for narrowing each complete nanosecond step to 16 bits."""
    complexity = max(0, min(int(complexity), 3))
    n, base_mod, step_mul, step_add = _params(idx)
    readings = [0]
    for i in range(1, n):
        narrowed_step = (
            _step_ns(seed, i, base_mod, step_mul, step_add) & 0xFFFF
        )
        readings.append(readings[-1] + narrowed_step)
    deltas = [readings[i] - readings[i - 1] for i in range(1, n)]
    if complexity == 0:
        return sum(_ns_to_ms(delta) for delta in deltas)
    if complexity == 1:
        return sum(_ns_to_ms(delta) for delta in deltas if delta > 0)
    if complexity == 2:
        max_index = max(range(len(deltas)), key=deltas.__getitem__)
        return sum(_ns_to_ms(delta) for delta in deltas) * 1000 + max_index
    mean = sum(deltas) // len(deltas)
    return sum(_ns_to_ms(delta) for delta in deltas if delta >= mean)


def _narrow_topic_83_step_to_uint16(source):
    """Narrow only the complete step at the cumulative-reading boundary."""
    include = "#include <stdint.h>\n"
    needle = "        read[i] = read[i - 1] + step_ns;\n"
    if source.count(include) != 0:
        raise ValueError(
            "topic-83 type-width hook requires no existing stdint include")
    if source.count(needle) != 1:
        raise ValueError(
            "topic-83 type-width hook requires one reading update")
    replacement = (
        "        read[i] = read[i - 1] + (uint16_t)step_ns;\n"
    )
    return include + source.replace(needle, replacement, 1)


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark calls whose first raw step addition leaves signed-int range."""
    _n, _base_mod, step_mul, step_add = _params(idx)
    raw_step_units = seed + step_mul + step_add
    if raw_step_units > 2147483647 or raw_step_units < -2147483648:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_83(seed, idx, complexity)


def _move_topic_83_seed_reduction_after_offset(
    source, base_mod, step_mul, step_add,
):
    """Move normalization after the first load-bearing signed addition."""
    bounded_cursor = (
        "    int s = ((seed %% %d) + %d) %% %d;\n" %
        (base_mod, base_mod, base_mod) +
        "    unsigned step_units = (unsigned)s;\n"
        "    step_units += %d;\n"
        "    step_units += %d;\n" % (step_mul, step_add)
    )
    if source.count(bounded_cursor) != 1:
        raise ValueError(
            "topic-83 signed-overflow hook requires one bounded seed cursor")
    return source.replace(
        bounded_cursor,
        "    int raw_step_units = seed + %d + %d;\n" %
        (step_mul, step_add) +
        "    int s = ((raw_step_units %% %d) + %d) %% %d;\n" %
        (base_mod, base_mod, base_mod) +
        "    unsigned step_units = (unsigned)s;\n",
        1,
    )


def _topic_83_branch_states(seed, idx):
    """Observable branch states across all four deterministic interval tiers."""
    n, base_mod, step_mul, step_add = _params(idx)
    readings = _readings(seed, n, base_mod, step_mul, step_add)
    deltas = [readings[i] - readings[i - 1] for i in range(1, n)]
    mean = sum(deltas) // len(deltas)
    max_delta = -1
    max_updates = []
    for delta in deltas:
        updated = delta > max_delta
        max_updates.append(updated)
        if updated:
            max_delta = delta
    return (
        {"round_zero" if _ns_to_ms(delta) == 0 else "round_positive" for delta in deltas},
        {"forward" if delta > 0 else "stationary" for delta in deltas},
        {"max_update" if updated else "max_keep" for updated in max_updates},
        {"at_or_above_mean" if delta >= mean else "below_mean" for delta in deltas},
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight cached witnesses covering every reachable branch state."""
    _n, base_mod, _step_mul, _step_add = _params(idx)
    candidates = (-2147483648, 2147483647, *range(base_mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, states in enumerate(_topic_83_branch_states(seed, idx)):
            reachable[level].update(states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    for seed in selected:
        for level, states in enumerate(_topic_83_branch_states(seed, idx)):
            covered[level].update(states)
    while covered != reachable and len(selected) < 8:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(states - covered[level])
                for level, states in enumerate(_topic_83_branch_states(seed, idx))
            ),
        )
        selected.append(best)
        for level, states in enumerate(_topic_83_branch_states(best, idx)):
            covered[level].update(states)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    return tuple(selected)


# --------------------------------------------------------------------------- #
# Shared C snippet: emit the readings array fill into `read[]`.                #
# --------------------------------------------------------------------------- #
def _emit_readings(base_mod, step_mul, step_add):
    """C lines that fill `read[0..n-1]` with cumulative monotonic readings."""
    return (
        "    read[0] = 0;\n"
        "    int s = ((seed %% %d) + %d) %% %d;\n" %
        (base_mod, base_mod, base_mod) +
        "    unsigned step_units = (unsigned)s;\n"
        "    step_units += %d;\n" % step_mul +
        "    step_units += %d;\n" % step_add +
        "    while (step_units >= %d) step_units -= %d;\n" %
        (base_mod, base_mod) +
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        unsigned step_ns = 0U;\n"
        "        for (unsigned unit = 0U; unit < (unsigned)step_units; ++unit) {\n"
        "            step_ns += 100000U;\n"
        "        }\n"
        "        read[i] = read[i - 1] + step_ns;\n"
        "        step_units += %d;\n" % step_mul +
        "        while (step_units >= %d) step_units -= %d;\n" %
        (base_mod, base_mod) +
        "    }\n"
    )


def _ns_to_ms_helper(idx):
    """C helper: round a bounded nonnegative nanosecond delta to whole ms."""
    return (
        "/* Convert a monotonic-interval delta (ns) to whole ms, ties away from zero.\n"
        "   A delta is timed with CLOCK_MONOTONIC, never the steppable wall clock. */\n"
        "static unsigned ns_to_ms_%d(unsigned ns) {\n" % idx +
        "    unsigned ms = 0U;\n"
        "    while (ns >= 1000000U) {\n"
        "        ns -= 1000000U;\n"
        "        ++ms;\n"
        "    }\n"
        "    if (ns >= 500000U) ++ms;\n"
        "    return ms;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- build readings, difference, convert ns->ms, sum.                  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, base_mod, step_mul, step_add, seeds):
    exps = [_oracle_topic_83(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _ns_to_ms_helper(idx) +
        "/* Sum the per-step elapsed milliseconds of a monotonic-reading sequence.\n"
        "   The deterministic readings model CLOCK_MONOTONIC interval semantics. */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned read[%d];\n" % n
        + _emit_readings(base_mod, step_mul, step_add) +
        "    unsigned total_ms = 0U;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        unsigned delta = read[i] - read[i - 1];\n"
        "        total_ms += ns_to_ms_%d(delta);\n" % idx +
        "    }\n"
        "    return (int)total_ms;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models interval reasoning for POSIX CLOCK_MONOTONIC, not the steppable CLOCK_REALTIME "
        "wall clock. It does not call a clock; it synthesizes %d deterministic non-decreasing "
        "monotonic readings from the seed (each per-step increment is mapped into [0, %d) by a floored "
        "modulo then scaled to whole-100k-ns units, so every reading is < %d*9*1e5 < 8e7 ns and well "
        "inside int per SEI CERT INT30-C/INT32-C -- no reading, delta, or sum can overflow), differences "
        "adjacent readings into deltas, converts each delta from ns to whole ms with ties away from zero "
        "((ns+500000)/1000000), and returns the bounded sum. Division by the nonzero constant 1000000 is "
        "always defined; distinct seeds yield distinct millisecond sums so the testbench discriminates "
        "against any constant-return stub." % (idx, n, base_mod, base_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d non-decreasing monotonic-clock nanosecond readings from "
        "the seed (reading 0 is 0; each step adds ((seed%%%d)+i*%d+%d)%%%d * 100000 ns), difference "
        "adjacent readings, convert each delta to whole milliseconds rounding ties away from zero, and "
        "return the sum of the millisecond deltas. Use a monotonic clock for the interval, never the "
        "wall clock." % (fn, n, base_mod, step_mul, step_add, base_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- level 0 + a monotonicity filter pass (drop non-advancing deltas). #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, base_mod, step_mul, step_add, seeds):
    exps = [_oracle_topic_83(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _ns_to_ms_helper(idx) +
        "/* Policy predicate: retain only an interval that observably advanced.\n"
        "   Equal monotonic readings are valid at finite clock resolution. */\n"
        "static int is_forward_%d(unsigned delta) {\n" % idx +
        "    return delta > 0U;\n"
        "}\n\n"
        "/* Filter to forward-only deltas, then sum their elapsed milliseconds. */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned read[%d];\n" % n
        + _emit_readings(base_mod, step_mul, step_add) +
        "    unsigned delta[%d];\n" % n +
        "    size_t nd = 0;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        delta[nd++] = read[i] - read[i - 1];\n"
        "    }\n"
        "    /* Stage 2: keep only strictly-forward deltas (monotonicity filter). */\n"
        "    unsigned total_ms = 0U;\n"
        "    for (size_t i = 0; i < nd; ++i) {\n"
        "        if (is_forward_%d(delta[i])) {\n" % idx +
        "            total_ms += ns_to_ms_%d(delta[i]);\n" % idx +
        "        }\n"
        "    }\n"
        "    return (int)total_ms;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models POSIX CLOCK_MONOTONIC interval semantics rather than the steppable CLOCK_REALTIME "
        "wall clock, without calling either clock. Its policy filter drops stationary deltas (delta == 0); "
        "equal monotonic readings are valid at finite clock resolution, not corruption. It builds %d "
        "deterministic non-decreasing readings (each per-step increment mapped into [0, %d) "
        "by a floored modulo and scaled to whole-100k-ns units, so every reading < 8e7 ns and no reading, "
        "delta, capped count, or millisecond sum can overflow int per SEI CERT INT30-C/INT32-C), "
        "differences them into a delta array, keeps only the strictly-forward deltas, converts each "
        "survivor from ns to whole ms (ties away from zero), and sums them. Division by 1000000 is "
        "defined; distinct seeds yield distinct filtered sums so the testbench discriminates against any "
        "constant-return stub." % (idx, n, base_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d non-decreasing monotonic-clock readings from the seed "
        "(step i adds ((seed%%%d)+i*%d+%d)%%%d * 100000 ns), difference them into deltas, drop every "
        "delta that does not strictly advance (<= 0), convert each surviving delta to whole milliseconds "
        "(ties away from zero), and return their sum." % (fn, n, base_mod, step_mul, step_add, base_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct of readings + a SECOND statistic (longest-stall index)     #
#            folded into the result.                                           #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, base_mod, step_mul, step_add, seeds):
    exps = [_oracle_topic_83(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Interval_%d {\n" % idx +
        "    unsigned delta;\n"
        "    unsigned ms;\n"
        "};\n\n"
        + _ns_to_ms_helper(idx) +
        "/* Compute BOTH the total elapsed ms and the index of the longest stall\n"
        "   (largest single monotonic delta), packed into one scalar result. */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned read[%d];\n" % n
        + _emit_readings(base_mod, step_mul, step_add) +
        "    struct Interval_%d iv[%d];\n" % (idx, n) +
        "    size_t ni = 0;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        iv[ni].delta = read[i] - read[i - 1];\n"
        "        iv[ni].ms = ns_to_ms_%d(iv[ni].delta);\n" % idx +
        "        ++ni;\n"
        "    }\n"
        "    unsigned total_ms = 0U;\n"
        "    unsigned max_delta = 0U;\n"
        "    unsigned max_idx = 0U;\n"
        "    unsigned have_max = 0U;\n"
        "    for (size_t i = 0; i < ni; ++i) {\n"
        "        total_ms += iv[i].ms;\n"
        "        if (have_max == 0U || iv[i].delta > max_delta) {\n"
        "            max_delta = iv[i].delta;\n"
        "            max_idx = (unsigned)i;\n"
        "            have_max = 1U;\n"
        "        }\n"
        "    }\n"
        "    unsigned packed = max_idx;\n"
        "    for (unsigned unit = 0U; unit < total_ms; ++unit) {\n"
        "        packed += 1000U;\n"
        "    }\n"
        "    return (int)packed;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models POSIX CLOCK_MONOTONIC interval semantics -- not the steppable CLOCK_REALTIME "
        "wall clock, and without calling a clock -- and folds a SECOND statistic into the answer. It builds "
        "%d non-decreasing readings from the seed (each per-step increment mapped into [0, %d) by a "
        "floored modulo and scaled to whole-100k-ns units, so every reading < 8e7 ns), stores each delta "
        "and its ms-conversion in a struct-array, then in a second pass computes both the total elapsed "
        "milliseconds and the index of the largest single delta (the longest stall). It returns "
        "total_ms*1000 + max_idx; total_ms is the sum of at most 9 values each under 80, so total_ms*1000 "
        "is far below INT_MAX and the multiply cannot overflow per SEI CERT INT30-C/INT32-C, and max_idx "
        "< n keeps the packed result unambiguous. Division by 1000000 is defined; distinct seeds yield "
        "distinct packed results so the testbench discriminates against any constant-return stub." %
        (idx, n, base_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d non-decreasing monotonic-clock readings from the seed "
        "(step i adds ((seed%%%d)+i*%d+%d)%%%d * 100000 ns), difference them into a struct array of "
        "{delta, milliseconds}, compute the total elapsed milliseconds and the 0-based index of the "
        "largest delta, and return total_ms*1000 + that index." %
        (fn, n, base_mod, step_mul, step_add, base_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked list of reading nodes + recursive above-mean accumulator.  #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, base_mod, step_mul, step_add, seeds):
    exps = [_oracle_topic_83(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Reading_%d {\n" % idx +
        "    unsigned delta;\n"
        "    struct Reading_%d *next;\n" % idx +
        "};\n\n"
        + _ns_to_ms_helper(idx) +
        "/* Traversal 1: integer mean of the deltas (0 for an empty list). */\n"
        "static unsigned mean_delta_%d(const struct Reading_%d *head) {\n" % (idx, idx) +
        "    unsigned sum = 0U;\n"
        "    unsigned count = 0U;\n"
        "    for (const struct Reading_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        sum += p->delta;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0U;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum the ms of deltas at least the mean. */\n"
        "static unsigned sum_above_%d(const struct Reading_%d *head, unsigned mean) {\n" % (idx, idx) +
        "    if (head == NULL) return 0U;\n"
        "    unsigned rest = sum_above_%d(head->next, mean);\n" % idx +
        "    if (head->delta >= mean) return ns_to_ms_%d(head->delta) + rest;\n" % idx +
        "    return rest;\n"
        "}\n\n"
        "/* Build a linked list of monotonic deltas, then sum the above-mean stalls. */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned read[%d];\n" % n
        + _emit_readings(base_mod, step_mul, step_add) +
        "    struct Reading_%d *nodes = malloc(\n" % idx +
        "        sizeof(struct Reading_%d[%d]));\n" % (idx, n - 1) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Reading_%d *head = NULL;\n" % idx +
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        unsigned delta = read[i] - read[i - 1];\n"
        "        nodes[i - 1u].delta = delta;\n"
        "        nodes[i - 1u].next = head;\n"
        "        head = &nodes[i - 1u];\n"
        "    }\n"
        "    unsigned mean = mean_delta_%d(head);\n" % idx +
        "    unsigned total_ms = sum_above_%d(head, mean);\n" % idx +
        "    free(nodes);\n"
        "    return (int)total_ms;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models POSIX CLOCK_MONOTONIC interval semantics rather than the steppable CLOCK_REALTIME "
        "wall clock, without calling a clock, and uses a pointer-linked structure. It builds %d "
        "deterministic non-decreasing readings (each per-step increment mapped into [0, %d) by a floored "
        "modulo and scaled to whole-100k-ns units, so every reading, delta, and their bounded sum stay "
        "far inside int per SEI CERT INT30-C/INT32-C -- no overflow), links each delta in one exact-size "
        "node arena, then makes two traversals: traversal 1 totals the deltas (ISO C11 6.5.6 "
        "additive ops) to derive the integer mean, and a recursive traversal 2 sums the ms-conversion of "
        "every delta at least the mean (the above-average stalls). The arena is freed on the normal "
        "path and the OOM path owns nothing per SEI CERT MEM31-C. Division by 1000000 and by the nonzero count "
        "are defined; distinct seeds yield distinct above-mean sums so the testbench discriminates "
        "against any constant-return stub." % (idx, n, base_mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d non-decreasing monotonic-clock readings from the seed "
        "(step i adds ((seed%%%d)+i*%d+%d)%%%d * 100000 ns), link each adjacent delta in one exact-size "
        "node arena, compute the integer mean delta, then return the sum of the whole-millisecond "
        "conversions (ties away from zero) of the deltas that are at least the mean, freeing the arena." %
        (fn, n, base_mod, step_mul, step_add, base_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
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
        "topic": "Standard Library & Numerics: <time.h> monotonic vs wall-clock reasoning",
    }


def gen_topic_83_tests(idx, complexity=0):
    """Signed witnesses spanning rounding, stationary, max, and mean states."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_83(seed, idx, complexity),
            discriminates_because="monotonic-interval-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_83.gen_tests = gen_topic_83_tests


def gen_topic_83_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output, width, and sanitizer-bound interval negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_83(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_83(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "type_unsafe_cast": _narrow_topic_83_step_to_uint16,
                "signed_overflow": lambda code: (
                    _move_topic_83_seed_reduction_after_offset(
                        code, *_params(idx)[1:])),
            },
            oracle_mutation_hooks={
                "type_unsafe_cast": lambda seed: (
                    _oracle_topic_83_narrow_step_to_uint16(
                        seed, idx, complexity)),
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "type_unsafe_cast", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_83.gen_negatives = gen_topic_83_negatives
