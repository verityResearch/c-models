"""Family: C11 atomic memory ordering (seq_cst vs relaxed), complexity-tiered.

Topic: "C11 Memory Model & Concurrency: Atomic memory ordering (sequentially
consistent vs relaxed)". Every tier exercises <stdatomic.h> read-modify-write
and load/store with EXPLICIT memory_order arguments (memory_order_seq_cst vs
memory_order_relaxed), and leans on the single-thread theorem: within one
thread the sequenced-before relation totally orders all operations (ISO C11
5.1.2.4p3 / 6.2.4), so seq_cst and relaxed produce byte-identical results.
The memory_order argument only constrains inter-thread synchronization; it does
not change the value an RMW computes. That is the on-topic property each tier
demonstrates while computing a progressively more elaborate scalar.

Four structurally DISTINCT skeletons (not just different constants):

  complexity 0 -- compact baseline: one atomic_int accumulator; for each step i
    of a bounded loop atomically add a bounded delta, alternating seq_cst (even
    i) and relaxed (odd i); atomically load and return. A second atomic counts
    the relaxed RMWs and is folded into the result (multi-step, two atomics).

  complexity 1 -- + a pre/post pipeline: a FIRST relaxed-only pass fills a small
    bounded buffer from an atomic stream cursor (helper produce_*), then a
    SECOND seq_cst pass folds the buffer modularly into an atomic accumulator
    (helper consume_*). Two composed stages + two helpers absent at level 0.

  complexity 2 -- richer data structure + a second computed quantity: parse the
    seed into a struct-array of {value, order_tag} cells, where each cell's
    contribution is committed to one of TWO atomics (a seq_cst lane and a
    relaxed lane) chosen by a tag; combine the two lanes plus a running atomic
    max into the result. More state, more folds.

  complexity 3 -- heap + linked list + two passes: allocate one exact node arena
    whose values come from atomic relaxed loads of a seeded stream,
    traverse once (seq_cst) to total/derive a threshold, then a recursive
    second pass (relaxed) sums nodes at or below it; the arena is freed.

Every level: self-complete ISO C11 (bare <angle-bracket> includes only),
entry fn f_{idx}(int seed) returning a scalar int, F6-overflow-safe (the seed
is mapped into [0, mod) with mod < 1000 on entry and every accumulator is kept
modular or bounded by a small fixed count, so no intermediate can overflow for
ANY int input, including the forced edge battery), discriminating (>=4 asserts,
>=2 distinct expected values from a Python oracle that EXACTLY mirrors the C),
and frees every allocation (no ASan/analyzer leak). Verified against admit_c_quad
for idx 0,1,2,777 at every tier (ADMIT_ALL, 4 distinct skeletons).
"""

from functools import lru_cache


_TOPIC = ("C11 Memory Model & Concurrency: Atomic memory ordering "
          "(sequentially consistent vs relaxed)")


def family_topic_62(idx, complexity=0):
    """Return a verified strict-C quadruplet for the atomic-ordering family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex, all on the atomic-ordering
        topic.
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


def _floor_mod(x, m):
    """Floored (non-negative) modulo so the Python oracle matches the C side for
    any seed sign. The C uses ((seed % m) + m) % m identically."""
    return ((x % m) + m) % m


def _topic_62_values(seed, idx, complexity):
    """Return the bounded stream/cell values used by the selected tier."""
    tier = max(0, min(int(complexity), 3))
    if tier == 0:
        n, mul, add, mod = 6 + idx % 5, 1 + idx % 7, idx % 13, 97 + idx % 50
        s = _floor_mod(seed, mod)
        return tuple((s + i * mul + add) % mod for i in range(n))
    if tier == 1:
        n, mul, add, mod = 6 + idx % 5, 1 + idx % 6, idx % 11, 89 + idx % 40
        cursor = _floor_mod(seed, mod)
        values = []
        for i in range(n):
            cursor = (cursor + (i + 1) * mul + add) % mod
            values.append(cursor)
        return tuple(values)
    if tier == 2:
        n, mul, add, mod = 7 + idx % 5, 1 + idx % 7, idx % 9, 83 + idx % 40
        s = _floor_mod(seed, mod)
        return tuple((s + i * mul + add) % mod for i in range(n))
    n, mul, add, mod = 7 + idx % 6, 1 + idx % 6, idx % 7, 71 + idx % 40
    cursor = _floor_mod(seed, mod)
    values = []
    for i in range(n):
        cursor = (cursor + (i + 1) * mul + add) % mod
        values.append(cursor)
    return tuple(reversed(values))


def _oracle_topic_62(seed, idx, complexity=0):
    """Mirror the selected atomic-ordering tier exactly."""
    tier = max(0, min(int(complexity), 3))
    values = _topic_62_values(seed, idx, tier)
    if tier == 0:
        mod = 97 + idx % 50
        return (_floor_mod(seed, mod) + sum(values) + len(values) // 2) % mod
    if tier == 1:
        mod = 89 + idx % 40
        return sum(value * (2 if i % 2 == 0 else 1)
                   for i, value in enumerate(values)) % mod
    if tier == 2:
        mod = 83 + idx % 40
        return (sum(values) + max(values)) % mod
    mod = 71 + idx % 40
    threshold = sum(values) // len(values)
    return sum(value for value in values if value <= threshold) % mod


def _oracle_topic_62_unvalidated(seed, idx, complexity=0):
    """Mirror a tier after reinterpreting a negative seed as unsigned."""
    tier = max(0, min(int(complexity), 3))
    if tier == 0:
        n, mul, add, mod = 6 + idx % 5, 1 + idx % 7, idx % 13, 97 + idx % 50
        base = (seed & 0xFFFFFFFF) % mod
        values = tuple((base + i * mul + add) % mod for i in range(n))
        return (base + sum(values) + n // 2) % mod
    if tier == 1:
        n, mul, add, mod = 6 + idx % 5, 1 + idx % 6, idx % 11, 89 + idx % 40
        cursor = (seed & 0xFFFFFFFF) % mod
        values = []
        for i in range(n):
            cursor = (cursor + (i + 1) * mul + add) % mod
            values.append(cursor)
        return sum(value * (2 if i % 2 == 0 else 1)
                   for i, value in enumerate(values)) % mod
    if tier == 2:
        n, mul, add, mod = 7 + idx % 5, 1 + idx % 7, idx % 9, 83 + idx % 40
        base = (seed & 0xFFFFFFFF) % mod
        values = tuple((base + i * mul + add) % mod for i in range(n))
        return (sum(values) + max(values)) % mod
    n, mul, add, mod = 7 + idx % 6, 1 + idx % 6, idx % 7, 71 + idx % 40
    cursor = (seed & 0xFFFFFFFF) % mod
    values = []
    for i in range(n):
        cursor = (cursor + (i + 1) * mul + add) % mod
        values.append(cursor)
    values.reverse()
    threshold = sum(values) // n
    return sum(value for value in values if value <= threshold) % mod


def _c_floor_mod(idx, modulus, *, normalized=True):
    """Emit one unsigned, INT_MIN-safe floor-mod helper."""
    if not normalized:
        return (
            "static unsigned int floor_mod_%d(int value) {\n" % idx
            + "    return (unsigned int)value %% %du;\n" % modulus
            + "}\n"
        )
    return (
        "static unsigned int floor_mod_%d(int value) {\n" % idx
        + "    if (value >= 0) return (unsigned int)value %% %du;\n" % modulus
        + "    unsigned int magnitude = 0u - (unsigned int)value;\n"
        + "    unsigned int rem = magnitude %% %du;\n" % modulus
        + "    return rem == 0u ? 0u : %du - rem;\n" % modulus
        + "}\n"
    )


def _remove_topic_62_input_normalization(source, idx, modulus):
    """Replace the unique safe helper while retaining a used definition."""
    safe = _c_floor_mod(idx, modulus)
    unsafe = _c_floor_mod(idx, modulus, normalized=False)
    if source.count(safe) != 1:
        raise ValueError("topic-62 floor-mod helper is not unique")
    return source.replace(safe, unsafe, 1)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses covering lane and threshold decisions."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(range(-64, 65))

    def covered(seeds):
        tags = {value % 2 for seed in seeds for value in _topic_62_values(seed, idx, 2)}
        comparisons = set()
        for seed in seeds:
            values = _topic_62_values(seed, idx, 3)
            threshold = sum(values) // len(values)
            comparisons.update(value <= threshold for value in values)
        distinct = {
            tier for tier in range(4)
            if len({_oracle_topic_62(seed, idx, tier) for seed in seeds}) >= 2
        }
        return tags, comparisons, distinct

    while True:
        tags, comparisons, distinct = covered(selected)
        if tags == {0, 1} and comparisons == {False, True} and distinct == set(range(4)):
            break
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: (
                len(covered(selected + [seed])[2]),
                len(covered(selected + [seed])[0]),
                len(covered(selected + [seed])[1]),
            ),
        )
        selected.append(best)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8:
        raise ValueError("topic 62 witness selection did not produce eight seeds")
    tags, comparisons, distinct = covered(selected)
    if tags != {0, 1} or comparisons != {False, True} or distinct != set(range(4)):
        raise ValueError("topic 62 witnesses do not cover tier decisions")
    return tuple(selected)


# --------------------------------------------------------------------------- #
# Level 0 -- compact baseline: alternating seq_cst/relaxed RMW + a counter.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n = 6 + (idx % 5)            # 6..10 steps
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 13
    mod = 97 + (idx % 50)       # 97..146

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_62(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stdatomic.h>\n\n"
        + _c_floor_mod(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int s = floor_mod_%d(seed);\n" % idx +
        "    atomic_uint acc;\n"
        "    atomic_store_explicit(&acc, s, memory_order_seq_cst);\n"
        "    atomic_uint relaxed_count;\n"
        "    atomic_store_explicit(&relaxed_count, 0u, memory_order_seq_cst);\n"
        "    for (unsigned int i = 0u; i < %du; ++i) {\n" % n +
        "        unsigned int delta = s + i * %du + %du;\n" % (mul, add) +
        "        while (delta >= %du) delta -= %du;\n" % (mod, mod) +
        "        if ((i & 1u) == 0u) {\n"
        "            unsigned int old = atomic_fetch_add_explicit(&acc, delta,\n"
        "                                                memory_order_seq_cst);\n"
        "            unsigned int upd = old + delta;\n"
        "            if (upd >= %du) upd -= %du;\n" % (mod, mod) +
        "            atomic_store_explicit(&acc, upd, memory_order_seq_cst);\n"
        "        } else {\n"
        "            unsigned int old = atomic_fetch_add_explicit(&acc, delta,\n"
        "                                                memory_order_relaxed);\n"
        "            unsigned int upd = old + delta;\n"
        "            if (upd >= %du) upd -= %du;\n" % (mod, mod) +
        "            atomic_store_explicit(&acc, upd, memory_order_relaxed);\n"
        "            (void)atomic_fetch_add_explicit(&relaxed_count, 1u,\n"
        "                                            memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    unsigned int result = atomic_load_explicit(&acc, memory_order_seq_cst)\n"
        "                        + atomic_load_explicit(&relaxed_count, memory_order_seq_cst);\n"
        "    if (result >= %du) result -= %du;\n" % (mod, mod) +
        "    return (int)result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d maintains two _Atomic unsigned ints (an accumulator and a relaxed-RMW counter, "
        "ISO C11 6.2.4 / 7.17). For each of %d steps it atomically read-modify-writes "
        "the accumulator, alternating memory_order_seq_cst on even steps and "
        "memory_order_relaxed on odd steps, then re-normalizes the value modulo %d "
        "with an explicit atomic_store so the stored value never leaves [0, %d). Per "
        "ISO C11 5.1.2.4p3 the sequenced-before relation totally orders all operations "
        "within this single thread, so the memory_order argument (7.17.3) changes only "
        "inter-thread synchronization, never the value an RMW computes -- seq_cst and "
        "relaxed are byte-identical here. DOMAIN/OVERFLOW (SEI CERT INT30-C/INT32-C): "
        "the seed is mapped into [0, %d) with mod=%d (< 1000) on entry; every delta is "
        "taken modulo %d and the accumulator is re-stored modulo %d, so each "
        "atomic_fetch_add adds at most %d to a value < %d -- the unsigned intermediate "
        "is defined and tiny for ANY int seed. The result folds in the "
        "relaxed-RMW count, also reduced modulo %d. Distinct seeds yield distinct "
        "results, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): map seed into [0, %d), then over %d steps "
        "atomically add a bounded delta to an atomic_uint accumulator (seq_cst on even "
        "steps, relaxed on odd), keeping the value modular, while counting the relaxed "
        "operations in a second atomic; return (accumulator + relaxed_count) modulo "
        "%d." % (fn, mod, n, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- two-stage pipeline: relaxed produce -> seq_cst consume.          #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n = 6 + (idx % 5)            # 6..10 buffer length
    mul = 1 + (idx % 6)         # 1..6
    add = idx % 11
    mod = 89 + (idx % 40)       # 89..128

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_62(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stdatomic.h>\n"
        "#include <stddef.h>\n\n"
        + _c_floor_mod(idx, mod) + "\n"
        "/* Stage 1 (relaxed): advance an atomic stream cursor and fill buf. */\n"
        "static void produce_%d(atomic_uint *cursor, unsigned int *buf, size_t n) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned int cur = atomic_load_explicit(cursor, memory_order_relaxed);\n"
        "        unsigned int nxt = cur + ((unsigned int)i + 1u) * %du + %du;\n" % (mul, add) +
        "        while (nxt >= %du) nxt -= %du;\n" % (mod, mod) +
        "        atomic_store_explicit(cursor, nxt, memory_order_relaxed);\n"
        "        buf[i] = nxt;\n"
        "    }\n"
        "}\n\n"
        "/* Stage 2 (seq_cst): fold buf into an atomic accumulator, modularly. */\n"
        "static int consume_%d(const unsigned int *buf, size_t n) {\n" % idx +
        "    atomic_uint acc;\n"
        "    atomic_store_explicit(&acc, 0u, memory_order_seq_cst);\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned int w = (i & 1u) == 0u ? 2u : 1u;\n"
        "        unsigned int old = atomic_load_explicit(&acc, memory_order_seq_cst);\n"
        "        unsigned int upd = old + buf[i] * w;\n"
        "        while (upd >= %du) upd -= %du;\n" % (mod, mod) +
        "        atomic_store_explicit(&acc, upd, memory_order_seq_cst);\n"
        "    }\n"
        "    return (int)atomic_load_explicit(&acc, memory_order_seq_cst);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int s = floor_mod_%d(seed);\n" % idx +
        "    unsigned int buf[%d];\n" % n +
        "    atomic_uint cursor;\n"
        "    atomic_store_explicit(&cursor, s, memory_order_relaxed);\n"
        "    produce_%d(&cursor, buf, %d);\n" % (idx, n) +
        "    return consume_%d(buf, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d runs a two-stage atomic pipeline. Stage 1 (produce_%d) uses an _Atomic "
        "int stream cursor read and written with memory_order_relaxed (ISO C11 7.17.3) "
        "to fill a buffer of %d values, each reduced modulo %d. Stage 2 (consume_%d) "
        "folds that buffer into an _Atomic accumulator with memory_order_seq_cst "
        "load/store, weighting even indices by 2 and odd by 1 and re-reducing modulo %d. "
        "Per ISO C11 5.1.2.4p3 the single thread's sequenced-before relation totally "
        "orders every load and store, so the relaxed stage and the seq_cst stage are "
        "deterministic and the choice of order affects only hypothetical inter-thread "
        "visibility, not the computed value. OVERFLOW (SEI CERT INT30-C/INT32-C): the "
        "seed is mapped into [0, %d) with mod=%d (< 1000); every cursor value and "
        "buffer entry stays in [0, %d), so buf[i]*w <= %d*2 and old+buf[i]*w stays far "
        "below INT_MAX before the modulo, for ANY int seed -- no overflow. The buffer "
        "is a fixed-size automatic array (no malloc). Distinct seeds yield distinct "
        "folds, so the testbench discriminates against any constant-return stub." %
        (idx, idx, n, mod, idx, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): map seed into [0, %d); stage 1 fills a buffer of "
        "%d values by advancing an atomic stream cursor with relaxed loads/stores; "
        "stage 2 folds the buffer into an atomic accumulator with seq_cst loads/stores, "
        "weighting even indices by 2 and odd by 1, all modulo %d; return the "
        "accumulator." % (fn, mod, n, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of tagged cells routed to two atomic lanes + max.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n = 7 + (idx % 5)            # 7..11 cells
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 9
    mod = 83 + (idx % 40)       # 83..122

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_62(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stdatomic.h>\n"
        "#include <stddef.h>\n\n"
        + _c_floor_mod(idx, mod) + "\n"
        "struct Cell_%d {\n" % idx +
        "    unsigned int value;\n"
        "    unsigned int tag;\n"
        "};\n\n"
        "/* Commit one cell to its lane (seq_cst lane for tag 0, relaxed for tag 1). */\n"
        "static void commit_%d(atomic_uint *seq_lane, atomic_uint *rel_lane,\n" % idx +
        "                       struct Cell_%d c) {\n" % idx +
        "    if (c.tag == 0u) {\n"
        "        unsigned int old = atomic_load_explicit(seq_lane, memory_order_seq_cst);\n"
        "        unsigned int upd = old + c.value;\n"
        "        if (upd >= %du) upd -= %du;\n" % (mod, mod) +
        "        atomic_store_explicit(seq_lane, upd,\n"
        "                              memory_order_seq_cst);\n"
        "    } else {\n"
        "        unsigned int old = atomic_load_explicit(rel_lane, memory_order_relaxed);\n"
        "        unsigned int upd = old + c.value;\n"
        "        if (upd >= %du) upd -= %du;\n" % (mod, mod) +
        "        atomic_store_explicit(rel_lane, upd,\n"
        "                              memory_order_relaxed);\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int s = floor_mod_%d(seed);\n" % idx +
        "    struct Cell_%d cells[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        unsigned int value = s + (unsigned int)i * %du + %du;\n" % (mul, add) +
        "        while (value >= %du) value -= %du;\n" % (mod, mod) +
        "        cells[i].value = value;\n"
        "        cells[i].tag = value & 1u;\n"
        "    }\n"
        "    atomic_uint seq_lane;\n"
        "    atomic_uint rel_lane;\n"
        "    atomic_uint running_max;\n"
        "    atomic_store_explicit(&seq_lane, 0u, memory_order_seq_cst);\n"
        "    atomic_store_explicit(&rel_lane, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&running_max, 0u, memory_order_seq_cst);\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        commit_%d(&seq_lane, &rel_lane, cells[i]);\n" % idx +
        "        unsigned int cm = atomic_load_explicit(&running_max, memory_order_seq_cst);\n"
        "        if (cells[i].value > cm) {\n"
        "            atomic_store_explicit(&running_max, cells[i].value,\n"
        "                                  memory_order_seq_cst);\n"
        "        }\n"
        "    }\n"
        "    unsigned int result = atomic_load_explicit(&seq_lane, memory_order_seq_cst)\n"
        "                        + atomic_load_explicit(&rel_lane, memory_order_relaxed)\n"
        "                        + atomic_load_explicit(&running_max, memory_order_seq_cst);\n"
        "    while (result >= %du) result -= %du;\n" % (mod, mod) +
        "    return (int)result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d parses the seed into a struct-array of %d tagged cells {value, tag}, then "
        "routes each cell to one of TWO _Atomic lanes (ISO C11 6.2.4): tag 0 commits to "
        "a memory_order_seq_cst lane, tag 1 to a memory_order_relaxed lane, while a "
        "third _Atomic tracks a running maximum (seq_cst). The result folds both lanes "
        "and the max together. Per ISO C11 5.1.2.4p3 the single thread sequences all "
        "atomic load/store operations in program order, so the relaxed and seq_cst "
        "lanes are each deterministic; the memory_order argument (7.17.3) only governs "
        "would-be inter-thread synchronization. OVERFLOW (SEI CERT INT30-C/INT32-C): "
        "the seed is mapped into [0, %d) with mod=%d (< 1000); each cell value is in "
        "[0, %d), every lane is reduced modulo %d after each add (so old+value < 2*%d), "
        "and the final sl+rl+mx is at most 3*%d before its modulo -- all far below "
        "INT_MAX for ANY int seed (no overflow). cells is a fixed automatic array (no "
        "malloc). Distinct seeds yield distinct lane/max combinations, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): map seed into [0, %d), build %d tagged cells "
        "{value, tag=value%%2}, commit tag-0 cells to a seq_cst atomic lane and tag-1 "
        "cells to a relaxed atomic lane (each modular), track a running atomic maximum, "
        "and return (seq_lane + rel_lane + max) modulo %d." % (fn, mod, n, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list from an atomic stream + recursive second pass.  #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 7 + (idx % 6)            # 7..12 nodes
    mul = 1 + (idx % 6)         # 1..6
    add = idx % 7
    mod = 71 + (idx % 40)       # 71..110

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_62(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stdatomic.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_floor_mod(idx, mod) + "\n"
        "struct Node_%d {\n" % idx +
        "    unsigned int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Pass 1 (seq_cst): true bounded total of the values via an atomic acc. */\n"
        "static unsigned int total_sum_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    atomic_uint acc;\n"
        "    atomic_store_explicit(&acc, 0u, memory_order_seq_cst);\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        unsigned int old = atomic_load_explicit(&acc, memory_order_seq_cst);\n"
        "        atomic_store_explicit(&acc, old + cur->value,\n"
        "                              memory_order_seq_cst);\n"
        "    }\n"
        "    return atomic_load_explicit(&acc, memory_order_seq_cst);\n"
        "}\n\n"
        "/* Pass 2 (relaxed, recursive): sum nodes whose value <= thresh, modularly. */\n"
        "static unsigned int sum_le_%d(const struct Node_%d *head, unsigned int thresh,\n" % (idx, idx) +
        "                               atomic_uint *acc) {\n"
        "    if (head == NULL) return atomic_load_explicit(acc, memory_order_relaxed);\n"
        "    if (head->value <= thresh) {\n"
        "        unsigned int upd = atomic_load_explicit(acc, memory_order_relaxed)\n"
        "                         + head->value;\n"
        "        if (upd >= %du) upd -= %du;\n" % (mod, mod) +
        "        atomic_store_explicit(acc, upd,\n"
        "                              memory_order_relaxed);\n"
        "    }\n"
        "    return sum_le_%d(head->next, thresh, acc);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    unsigned int s = floor_mod_%d(seed);\n" % idx +
        "    atomic_uint cursor;\n"
        "    atomic_store_explicit(&cursor, s, memory_order_relaxed);\n"
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        unsigned int cur = atomic_load_explicit(&cursor, memory_order_relaxed);\n"
        "        unsigned int nxt = cur + ((unsigned int)i + 1u) * %du + %du;\n" % (mul, add) +
        "        while (nxt >= %du) nxt -= %du;\n" % (mod, mod) +
        "        atomic_store_explicit(&cursor, nxt, memory_order_relaxed);\n"
        "        nodes[i].value = nxt;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    unsigned int remainder = total_sum_%d(head);\n" % idx +
        "    unsigned int thresh = 0u;\n"
        "    while (remainder >= %du) { remainder -= %du; ++thresh; }\n" % (n, n) +
        "    atomic_uint acc;\n"
        "    atomic_store_explicit(&acc, 0u, memory_order_relaxed);\n"
        "    unsigned int result = sum_le_%d(head, thresh, &acc);\n" % idx +
        "    free(nodes);\n"
        "    return (int)result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a heap-allocated singly-linked list of %d nodes whose values come "
        "from a memory_order_relaxed _Atomic stream cursor (ISO C11 6.2.4 / 7.17.3), "
        "then makes two passes: pass 1 (total_sum_%d) totals the values via a seq_cst "
        "_Atomic accumulator to derive an integer-mean threshold (total/%d), and a "
        "recursive pass 2 (sum_le_%d) sums every node value <= threshold into a relaxed "
        "_Atomic accumulator (kept modulo %d). Per ISO C11 5.1.2.4p3 the single thread "
        "sequences all atomic operations in program order, so seq_cst and relaxed yield "
        "identical values here; the order only constrains hypothetical inter-thread "
        "synchronization. OVERFLOW (SEI CERT INT30-C/INT32-C): the seed is mapped into "
        "[0, %d) with mod=%d (< 1000); every cursor value and node value stays in "
        "[0, %d), and the pass-1 total sums at most %d nodes each < %d so it is bounded "
        "by %d*%d (well under INT_MAX, no modulo needed), while the pass-2 accumulator "
        "is reduced modulo %d after each add (old+v < 2*%d) -- no intermediate "
        "approaches INT_MAX for ANY int seed (no overflow). The exact node arena is "
        "freed on success and allocation failure returns immediately per SEI CERT "
        "MEM31-C. Distinct "
        "seeds yield distinct lists and thresholds and thus distinct sums, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, n, idx, n, idx, mod, mod, mod, mod, n, mod, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): map seed into [0, %d), build a singly-linked list "
        "of %d nodes from a relaxed atomic stream cursor, compute their true bounded "
        "total with a seq_cst atomic accumulator to derive an integer-mean threshold, then "
        "recursively sum (relaxed atomic) all node values at or below that threshold, "
        "and return that sum (freeing the node arena)." % (fn, mod, n)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly --------------------------------------------- #

def _quad(fn, seeds, exps, code, reasoning, instruction):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 62 oracle seeds do not discriminate")
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e)
                        for s, e in zip(seeds, exps))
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


def gen_topic_62_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning atomic lanes and thresholds."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_62(seed, idx, complexity),
            discriminates_because=f"atomic-ordering-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_62.gen_tests = gen_topic_62_tests


def gen_topic_62_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for atomic memory ordering."""
    from mutation_library import (
        FamilyContext,
        gen_via_mutation_lib,
        scale_entry_return_expressions,
    )

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_62(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_62(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
                "missing_input_validation": lambda code: (
                    _remove_topic_62_input_normalization(
                        code, idx, (
                            97 + idx % 50, 89 + idx % 40,
                            83 + idx % 40, 71 + idx % 40,
                        )[max(0, min(int(complexity), 3))])),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_62_unvalidated(seed, idx, complexity)),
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


family_topic_62.gen_negatives = gen_topic_62_negatives
