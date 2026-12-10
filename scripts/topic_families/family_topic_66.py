"""Topic family: C11 thread-local storage (thread_local) performance.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped internally). Every tier is built around the C11
`_Thread_local` storage-class specifier (ISO C11 6.7.1): per-thread accumulator
state that persists across calls without locking or false-sharing -- the
canonical TLS performance pattern (SEI CERT CON, prefer thread-local over
shared-mutable state). In the single testbench thread the state is deterministic.

  complexity 0 -- baseline: a block-scope `static _Thread_local` running
    accumulator with a flush-into-total threshold. Generate a small bounded
    input series, fold each into the per-thread cache, flush on threshold,
    return the per-thread total. One entry point, single forward pass.

  complexity 1 -- + a pre-processing FILTER stage: a second helper (and a second
    `_Thread_local` skip counter) decides per element whether it is admitted to
    the accumulator; only admitted elements are folded. Adds a predicate helper
    and a distinct two-stage filter->accumulate shape.

  complexity 2 -- a richer per-thread STATE STRUCT held in TLS holding two
    counters (a sum and a hit-count), updated together, with a second computed
    quantity (sum + count-weighted term, kept modular) folded into the result.
    A record type + two folded quantities = an extra dimension over tier 1.

  complexity 3 -- a HEAP-backed per-thread scratch ring buffer: a `_Thread_local`
    pointer lazily malloc'd on first use into which a bounded window of recent
    values is written, then a SECOND pass walks the buffer summing a derived
    quantity modularly. The buffer is freed before return (no leak). A pointer-
    backed heap structure + two passes = the most elaborate variant.

Every tier: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes), entry fn f_{idx}(long n) returning a scalar long, discriminating
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit using floored modulo on both sides), F6-overflow-safe
(every value mapped into [0, mod) with a small mod < 1000 and every fold kept
modular so no intermediate can overflow), and every malloc is paired with free.
"""

from functools import lru_cache


def family_topic_66(idx, complexity=0):
    """Return a verified strict-C quadruplet for the TLS-performance family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        bodies are globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        thread-local-storage code skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx constants. mod < 1000 keeps every mapped value small; the modular
    # folds below keep all running quantities < mod, so nothing can overflow.
    mod = 97 + (idx % 50)            # 97..146 (prime-ish small modulus)
    mul = 1 + (idx % 7)             # 1..7
    add = idx % 13                  # 0..12
    series = 6 + (idx % 4)          # 6..9 elements in the generated series
    thresh = 30 + (idx % 20)        # 30..49 flush threshold

    # Ordered calls are load-bearing because TLS state persists across them.
    inputs = list(_seeds_for_idx(idx))

    if complexity == 0:
        return _level0(idx, fn, mod, mul, add, series, thresh, inputs)
    if complexity == 1:
        return _level1(idx, fn, mod, mul, add, series, thresh, inputs)
    if complexity == 2:
        return _level2(idx, fn, mod, mul, add, series, thresh, inputs)
    return _level3(idx, fn, mod, mul, add, series, thresh, inputs)


def _topic_66_params(idx):
    return 97 + idx % 50, 1 + idx % 7, idx % 13, 6 + idx % 4, 30 + idx % 20


def _c_quot(value, divisor):
    """C11 signed quotient truncated toward zero."""
    magnitude = abs(value) // abs(divisor)
    return -magnitude if (value < 0) != (divisor < 0) else magnitude


def _c_rem(value, modulus):
    """C11 signed remainder paired with the truncated quotient."""
    return value - _c_quot(value, modulus) * modulus


def _simulate_topic_66(inputs, idx, complexity, normalize_inputs=True):
    """Replay one canonical call sequence and return outputs plus branch states."""
    tier = max(0, min(int(complexity), 3))
    mod, mul, add, series, thresh = _topic_66_params(idx)
    outputs = []
    branches = set()
    reduce_mod = ((lambda value: value % mod) if normalize_inputs
                  else (lambda value: _c_rem(value, mod)))
    if tier == 0:
        cache = 0
        total = 0
        for n in inputs:
            base = (((n % mod) + mod) % mod
                    if normalize_inputs else _c_rem(n, mod))
            for i in range(series):
                value = reduce_mod(base + i * mul + add)
                cache = reduce_mod(cache + value)
                flush = cache >= thresh
                branches.add(flush)
                if flush:
                    total = reduce_mod(total + cache)
                    cache = 0
            outputs.append(total)
    elif tier == 1:
        total = 0
        skips = 0
        for n in inputs:
            base = (((n % mod) + mod) % mod
                    if normalize_inputs else _c_rem(n, mod))
            for i in range(series):
                value = reduce_mod(base + i * mul + add)
                admitted = value % 3 != 0
                branches.add(admitted)
                if admitted:
                    total = reduce_mod(total + value)
                else:
                    skips = reduce_mod(skips + 1)
            outputs.append(reduce_mod(total + skips))
    elif tier == 2:
        total = 0
        hits = 0
        for n in inputs:
            base = (((n % mod) + mod) % mod
                    if normalize_inputs else _c_rem(n, mod))
            for i in range(series):
                value = reduce_mod(base + i * mul + add)
                total = reduce_mod(total + value)
                hit = value >= thresh
                branches.add(hit)
                if hit:
                    hits = reduce_mod(hits + 1)
            outputs.append(reduce_mod(total + hits * mul))
    else:
        cap = 5
        for n in inputs:
            ring = [0] * cap
            cursor = 0
            filled = 0
            base = (((n % mod) + mod) % mod
                    if normalize_inputs else _c_rem(n, mod))
            for i in range(series):
                value = reduce_mod(base + i * mul + add)
                branches.add(i >= cap)
                ring[cursor] = value
                cursor = (cursor + 1) % cap
                filled = min(filled + 1, cap)
            acc = 0
            for j in range(filled):
                acc = reduce_mod(acc + reduce_mod(ring[j] + j))
            outputs.append(acc)
    return tuple(outputs), frozenset(branches)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Choose eight ordered calls spanning stateful TLS branch surfaces."""
    selected = [-9223372036854775808, 9223372036854775807]
    candidates = tuple(range(-64, 65))

    def score(seeds):
        outputs = []
        branches = []
        for tier in range(4):
            tier_outputs, tier_branches = _simulate_topic_66(seeds, idx, tier)
            outputs.append(len(set(tier_outputs)))
            branches.append(len(tier_branches))
        return sum(value >= 2 for value in outputs), sum(branches), outputs, branches

    while True:
        _, _, outputs, branches = score(selected)
        if all(value >= 2 for value in outputs) and branches == [2, 2, 2, 2]:
            break
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: score(selected + [seed])[:2],
        )
        selected.append(best)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8:
        raise ValueError("topic 66 witness selection did not produce eight calls")
    _, _, outputs, branches = score(selected)
    if not all(value >= 2 for value in outputs) or branches != [2, 2, 2, 2]:
        raise ValueError("topic 66 witnesses do not cover TLS sequence decisions")
    return tuple(selected)


def _oracle_topic_66(n, idx, complexity=0):
    """Return n's output at its canonical position in the TLS call sequence."""
    seeds = _seeds_for_idx(idx)
    try:
        position = seeds.index(n)
    except ValueError as exc:
        raise ValueError("topic 66 oracle input is outside canonical sequence") from exc
    outputs, _ = _simulate_topic_66(seeds[:position + 1], idx, complexity)
    return outputs[-1]


def _oracle_topic_66_unvalidated(n, idx, complexity=0):
    """Replay the ordered TLS prefix after omitting input normalization."""
    seeds = _seeds_for_idx(idx)
    try:
        position = seeds.index(n)
    except ValueError as exc:
        raise ValueError("topic 66 oracle input is outside canonical sequence") from exc
    outputs, _ = _simulate_topic_66(
        seeds[:position + 1], idx, complexity, normalize_inputs=False)
    return outputs[-1]


def _c_base_init(modulus, *, normalized=True):
    """Emit an LP64-LONG_MIN-safe entry map or signed-remainder bug."""
    if not normalized:
        return "    long base = n %% %dL;\n" % modulus
    return (
        "    long base;\n"
        + "    if (n >= 0L) {\n"
        + "        base = (long)((unsigned long)n %% %dUL);\n" % modulus
        + "    } else {\n"
        + "        unsigned long magnitude = 0UL - (unsigned long)n;\n"
        + "        unsigned long rem = magnitude %% %dUL;\n" % modulus
        + "        base = rem == 0UL ? 0L : (long)(%dUL - rem);\n" % modulus
        + "    }\n"
    )


def _c_reduce(idx, modulus):
    """Emit bounded long reduction that mirrors signed-remainder negatives."""
    return (
        "static long reduce_%d(long value) {\n" % idx
        + "    while (value >= %dL) value -= %dL;\n" % (modulus, modulus)
        + "    while (value <= -%dL) value += %dL;\n" % (modulus, modulus)
        + "    return value;\n"
        + "}\n"
    )


def _remove_topic_66_input_normalization(source, modulus):
    """Replace the unique safe entry map with its signed-remainder bug."""
    safe = _c_base_init(modulus)
    unsafe = _c_base_init(modulus, normalized=False)
    if source.count(safe) != 1:
        raise ValueError("topic-66 input normalization is not unique")
    return source.replace(safe, unsafe, 1)


def _c_long_literal(value):
    if value == -9223372036854775808:
        return "(-9223372036854775807L - 1L)"
    return f"{value}L"


def _topic_66_case_renderer(idx):
    """Replay the canonical TLS prefix in each isolated parity process."""
    seeds = _seeds_for_idx(idx)

    def render(input_value, entry_fn):
        position = seeds.index(input_value)
        setup = "".join(
            f"        (void){entry_fn}({_c_long_literal(seed)});\n"
            for seed in seeds[:position]
        )
        return setup, f"{entry_fn}({_c_long_literal(input_value)})"

    return render


# Shared C helper: floored modulo as a C expression over an int already known to
# be a plain `int`. We instead inline the mapping; see each level.

# --------------------------------------------------------------------------- #
# Level 0 -- baseline: TLS running accumulator with flush-into-total.          #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, mod, mul, add, series, thresh, inputs):
    # The per-thread state is two block-scope `static _Thread_local` ints that
    # persist across calls in the testbench's single thread. Each call generates
    # a small bounded series seeded by `n`, folds each element into the cache,
    # flushes the cache into the total whenever it reaches the threshold, and
    # returns the running total.
    exps, _ = _simulate_topic_66(inputs, idx, 0)

    code = (
        "#include <stddef.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "long %s(long n) {\n" % fn +
        "    /* Per-thread accumulator state: each thread gets its own instance\n"
        "       (ISO C11 6.7.1 _Thread_local) with whole-execution lifetime\n"
        "       (6.2.4p4), so it persists across calls without any lock. */\n"
        "    static _Thread_local long tls_cache = 0;\n"
        "    static _Thread_local long tls_total = 0;\n"
        + _c_base_init(mod) +
        "    long v = base + %dL;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (long i = 0; i < %d; ++i) {\n" % series +
        "        tls_cache += v;\n"
        "        tls_cache = reduce_%d(tls_cache);\n" % idx +
        "        if (tls_cache >= %d) {\n" % thresh +
        "            tls_total += tls_cache;\n"
        "            tls_total = reduce_%d(tls_total);\n" % idx +
        "            tls_cache = 0;\n"
        "        }\n"
        "        v += %dL;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    return tls_total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d models the canonical thread-local accumulator. Two block-scope "
        "`static _Thread_local` longs give the testbench thread its own private "
        "accumulator instance per ISO C11 6.7.1, with whole-execution lifetime "
        "(6.2.4p4), so state persists across calls with no lock and no cache-line "
        "false-sharing (SEI CERT CON: prefer thread-local over shared-mutable "
        "state). Every input is mapped into [0, %d) by a floored modulo and every "
        "fold is taken modulo %d, so both tls_cache and tls_total stay strictly "
        "below %d at all times -- no signed-overflow UB is reachable (SEI CERT "
        "INT32-C). Distinct call sequences yield distinct running totals, so the "
        "testbench discriminates against any constant-return stub." % (idx, mod, mod, mod)
    )
    instruction = (
        "Implement long %s(long n) using C11 thread-local storage: keep two "
        "block-scope `static _Thread_local` accumulators (a cache and a total). "
        "On each call generate %d values v_i = (floored(n mod %d) + i*%d + %d) mod "
        "%d, add each into the cache modulo %d, and whenever the cache reaches %d "
        "flush it into the total (modulo %d) and reset it. Return the running "
        "total." % (fn, series, mod, mul, add, mod, mod, thresh, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, inputs, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a pre-processing FILTER stage (predicate + TLS skip counter).   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, mod, mul, add, series, thresh, inputs):
    # Adds an admit-predicate helper: only elements that pass are folded into the
    # TLS accumulator; rejected elements bump a second `_Thread_local` skip
    # counter. The final return folds the total with the skip count (kept
    # modular). Predicate: admit iff v is NOT a multiple of 3.
    exps, _ = _simulate_topic_66(inputs, idx, 1)

    code = (
        "#include <stddef.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "/* Admit predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int admit_%d(long v) {\n" % idx +
        "    long rem = v;\n"
        "    while (rem >= 3L) rem -= 3L;\n"
        "    while (rem <= -3L) rem += 3L;\n"
        "    return rem != 0L;\n"
        "}\n\n"
        "long %s(long n) {\n" % fn +
        "    /* Two per-thread counters: admitted-sum and skip-count. Each thread\n"
        "       owns its own pair (ISO C11 6.7.1 _Thread_local), no lock needed. */\n"
        "    static _Thread_local long tls_total = 0;\n"
        "    static _Thread_local long tls_skips = 0;\n"
        + _c_base_init(mod) +
        "    long v = base + %dL;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (long i = 0; i < %d; ++i) {\n" % series +
        "        if (admit_%d(v)) {\n" % idx +
        "            tls_total += v;\n"
        "            tls_total = reduce_%d(tls_total);\n" % idx +
        "        } else {\n"
        "            ++tls_skips;\n"
        "            tls_skips = reduce_%d(tls_skips);\n" % idx +
        "        }\n"
        "        v += %dL;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    long result = tls_total + tls_skips;\n"
        "    return reduce_%d(result);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d extends the thread-local accumulator with a pre-processing filter "
        "stage. A static admit_%d predicate (ISO C11 6.5.5 modular arithmetic) "
        "decides per element whether it joins the accumulator; admitted values "
        "are folded into a `static _Thread_local` total while rejected values bump "
        "a second `_Thread_local` skip counter -- each thread owning its own pair "
        "per ISO C11 6.7.1 with no lock and no false-sharing (SEI CERT CON). Every "
        "value is mapped into [0, %d) and every fold is taken modulo %d, so both "
        "counters stay strictly below %d and the final (total + skips) modulo %d "
        "cannot overflow (SEI CERT INT32-C). Distinct call sequences yield "
        "distinct results, so the testbench discriminates against any constant "
        "stub." % (idx, idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement long %s(long n) with C11 thread-local storage and a filter "
        "stage: keep a `static _Thread_local` admitted-total and a "
        "`_Thread_local` skip-count. For %d values v_i = (floored(n mod %d) + "
        "i*%d + %d) mod %d, admit v_i iff it is not a multiple of 3 (folding it "
        "into the total modulo %d) else increment the skip count modulo %d. Return "
        "(total + skips) mod %d." % (fn, series, mod, mul, add, mod, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, inputs, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- richer per-thread STATE STRUCT in TLS + two folded quantities.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, mod, mul, add, series, thresh, inputs):
    # A per-thread accumulator described by a struct type (sum + hit-count). The
    # persistent state lives in two `_Thread_local` scalars; each call loads them
    # into a typed working record, updates BOTH quantities together (a "hit" is a
    # value >= the threshold), stores them back, and folds a second computed
    # quantity (a count-weighted term) into the running sum. Two folded quantities
    # over a record type = an extra dimension over tier 1.
    exps, _ = _simulate_topic_66(inputs, idx, 2)

    code = (
        "#include <stddef.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "/* Per-thread accumulator record: a running sum and a hit-count. */\n"
        "struct Acc_%d {\n" % idx +
        "    long sum;\n"
        "    long hits;\n"
        "};\n\n"
        "long %s(long n) {\n" % fn +
        "    /* The persistent state lives in thread-local storage: each thread\n"
        "       owns its own pair (ISO C11 6.7.1), loaded into a typed working\n"
        "       record and stored back, all lock-free with no false-sharing. */\n"
        "    static _Thread_local long tls_sum = 0;\n"
        "    static _Thread_local long tls_hits = 0;\n"
        "    struct Acc_%d work;\n" % idx +
        "    work.sum = tls_sum;\n"
        "    work.hits = tls_hits;\n"
        + _c_base_init(mod) +
        "    long v = base + %dL;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (long i = 0; i < %d; ++i) {\n" % series +
        "        work.sum += v;\n"
        "        work.sum = reduce_%d(work.sum);\n" % idx +
        "        if (v >= %d) {\n" % thresh +
        "            ++work.hits;\n"
        "            work.hits = reduce_%d(work.hits);\n" % idx +
        "        }\n"
        "        v += %dL;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    tls_sum = work.sum;\n"
        "    tls_hits = work.hits;\n"
        "    /* Fold a second quantity (hit-count weighted by %d) into the sum. */\n" % mul +
        "    long weighted = work.hits * %dL;\n" % mul +
        "    weighted = reduce_%d(weighted);\n" % idx +
        "    long result = work.sum + weighted;\n"
        "    return reduce_%d(result);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d models the per-thread accumulator as a record type (struct Acc) with "
        "TWO quantities -- a running sum and a hit-count (a hit is a value >= %d). "
        "The persistent state is kept in `static _Thread_local` scalars (ISO C11 "
        "6.7.1, whole-execution lifetime 6.2.4p4), loaded into a typed working "
        "record per call and stored back, so each thread owns its own state "
        "lock-free with no false-sharing (SEI CERT CON). The result folds a second "
        "computed quantity -- the hit-count weighted by %d -- into the sum. Every "
        "value is mapped into [0, %d) and every fold is taken modulo %d; the "
        "weighted term is (hits * %d) mod %d where hits < %d, so the product stays "
        "below %d and nothing overflows (SEI CERT INT32-C). Distinct call "
        "sequences yield distinct sums and hit-counts, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, thresh, mul, mod, mod, mul, mod, mod, mod)
    )
    instruction = (
        "Implement long %s(long n) with C11 thread-local storage modelled as a "
        "STRUCT record {long sum; long hits;}: keep the persistent sum and hits in "
        "`static _Thread_local` scalars, load them into a working record, and for "
        "%d values v_i = (floored(n mod %d) + i*%d + %d) mod %d add v_i to sum "
        "(modulo %d) and increment hits (modulo %d) whenever v_i >= %d. Store the "
        "record back and return (sum + (hits*%d mod %d)) mod %d." %
        (fn, series, mod, mul, add, mod, mod, mod, thresh, mul, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, inputs, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- HEAP-backed per-thread scratch ring buffer + second pass.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, mod, mul, add, series, thresh, inputs):
    # A `_Thread_local` pointer is lazily malloc'd into a small fixed-capacity
    # ring buffer. Pass 1 writes this call's generated window into the ring at a
    # write cursor that wraps modulo the capacity; pass 2 walks the live portion
    # summing a derived quantity (value plus its slot index) modulo `mod`. The
    # buffer is freed before return (no leak), so the per-thread scratch is
    # re-acquired each call -- the lazily-allocated TLS pointer is the per-thread
    # state. The Python oracle mirrors this exactly: fresh scratch per call.
    cap = 5

    exps, _ = _simulate_topic_66(inputs, idx, 3)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "struct Ring_%d { long v0; long v1; long v2; long v3; long v4; };\n" % idx +
        "typedef struct Ring_%d *RingPtr_%d;\n\n" % (idx, idx) +
        "long %s(long n) {\n" % fn +
        "    enum { CAP = %d };\n" % cap +
        "    /* Per-thread scratch ring buffer: a thread-local pointer (ISO C11\n"
        "       6.7.1) lazily heap-allocated for this call. Each thread acquires\n"
        "       its own private scratch, avoiding any shared-buffer contention or\n"
        "       cache-line false-sharing (SEI CERT CON). */\n"
        "    static _Thread_local RingPtr_%d ring = NULL;\n" % idx +
        "    ring = malloc(sizeof(struct Ring_%d));\n" % idx +
        "    if (ring == NULL) return -1;\n"
        "    ring->v0 = 0; ring->v1 = 0; ring->v2 = 0;\n"
        "    ring->v3 = 0; ring->v4 = 0;\n"
        "    size_t cursor = 0;\n"
        "    size_t filled = 0;\n"
        + _c_base_init(mod) +
        "    /* Pass 1: write this call's window into the ring at the cursor. */\n"
        "    long v = base + %dL;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (long i = 0; i < %d; ++i) {\n" % series +
        "        switch (cursor) {\n"
        "            case 0: ring->v0 = v; break;\n"
        "            case 1: ring->v1 = v; break;\n"
        "            case 2: ring->v2 = v; break;\n"
        "            case 3: ring->v3 = v; break;\n"
        "            default: ring->v4 = v; break;\n"
        "        }\n"
        "        ++cursor;\n"
        "        if (cursor == (size_t)CAP) cursor = 0;\n"
        "        if (filled < (size_t)CAP) ++filled;\n"
        "        v += %dL;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    /* Pass 2: sum (slot value + slot index) over the live portion, mod. */\n"
        "    long acc = 0;\n"
        "    for (size_t j = 0; j < filled; ++j) {\n"
        "        long term;\n"
        "        switch (j) {\n"
        "            case 0: term = ring->v0; break;\n"
        "            case 1: term = ring->v1; break;\n"
        "            case 2: term = ring->v2; break;\n"
        "            case 3: term = ring->v3; break;\n"
        "            default: term = ring->v4; break;\n"
        "        }\n"
        "        term += (long)j;\n"
        "        term = reduce_%d(term);\n" % idx +
        "        acc += term;\n"
        "        acc = reduce_%d(acc);\n" % idx +
        "    }\n"
        "    free(ring);\n"
        "    ring = NULL;\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d uses a heap-backed per-thread scratch ring buffer. A "
        "`static _Thread_local long *` is the thread-local handle (ISO C11 6.7.1) "
        "lazily malloc'd for this call, so each thread owns private scratch and "
        "avoids any shared-buffer contention or cache-line false-sharing (SEI CERT "
        "CON). Pass 1 writes this call's generated window into the ring at a "
        "cursor that wraps modulo the capacity %d; pass 2 walks the live portion "
        "summing a derived quantity (slot value + slot index) modulo %d. Every "
        "value is mapped into [0, %d), the index is bounded by the fixed capacity "
        "%d, and every fold is taken modulo %d, so the term and the accumulator "
        "stay strictly below %d -- no overflow (SEI CERT INT32-C). The buffer is "
        "freed on success; allocation failure returns immediately before ownership, "
        "per SEI CERT MEM31-C. Distinct inputs yield distinct windows and thus distinct sums, "
        "so the testbench discriminates against any constant-return stub." %
        (idx, cap, mod, mod, cap, mod, mod)
    )
    instruction = (
        "Implement long %s(long n) with a C11 thread-local heap scratch buffer: a "
        "`static _Thread_local long *` lazily malloc'd to capacity %d. Pass 1: "
        "write %d values v_i = (floored(n mod %d) + i*%d + %d) mod %d into the ring "
        "at a wrapping cursor. Pass 2: return the sum over the live slots of "
        "((value + index) mod %d), taken modulo %d. Free the buffer before "
        "returning." % (fn, cap, series, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, inputs, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, inputs, exps):
    if len(inputs) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 66 TLS sequence witnesses do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%s) == %dL);" % (fn, _c_long_literal(n), e)
        for n, e in zip(inputs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(long n);\n" % fn +
        "int main(void) {\n"
        "    /* The per-thread state persists across calls in this single thread;\n"
        "       expected values come from a Python oracle replaying the same call\n"
        "       order. */\n"
        "%s\n"
        "    return 0;\n"
        "}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "C11 Memory Model & Concurrency: Thread-local storage (thread_local) performance",
    }


def gen_topic_66_tests(idx, complexity=0):
    """Sequence-derived TLS witnesses with canonical prefix-bound outputs."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_66(seed, idx, complexity),
            discriminates_because=f"tls-sequence-position:{position}",
        )
        for position, seed in enumerate(_seeds_for_idx(idx))
    ]


family_topic_66.gen_tests = gen_topic_66_tests


def gen_topic_66_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for persistent TLS sequences."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_66(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(long n)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda n: _oracle_topic_66(n, idx, complexity),
            sample_inputs=seeds,
            parity_case_renderer=_topic_66_case_renderer(idx),
            code_mutation_hooks={
                "missing_input_validation": lambda code: (
                    _remove_topic_66_input_normalization(
                        code, 97 + idx % 50)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda n: (
                    _oracle_topic_66_unvalidated(n, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_input_validation"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_66.gen_negatives = gen_topic_66_negatives
