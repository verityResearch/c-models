"""Topic family: Systems & POSIX multi-threading (pthreads / mutex / cond).

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped). Every tier spawns real POSIX threads, protects a
shared reduction with a pthread mutex (tiers 2/3 also rendezvous on a condition
variable), and is bounded so the result is deterministic regardless of thread
interleaving:

  tier 0 -- baseline parallel reduction: N worker threads each fold a bounded
            modular slice of values into a shared accumulator under a mutex;
            return the accumulator modulo `mod`.
  tier 1 -- + a PRE-processing build stage and a POST-processing filter pass:
            a helper precomputes a bounded values array, each thread sums its
            slice into a per-thread partial, then a second (serial) pass keeps
            only partials >= a threshold and folds those modularly.
  tier 2 -- richer structure + a SECOND computed quantity + a condition-variable
            barrier: each thread records both a slice-sum and a slice-max into a
            struct-array slot, signalling a cond var as it finishes; the main
            thread waits on the cond until all have reported, then folds sum and
            max together modulo `mod`.
  tier 3 -- heap-allocated result arena + a singly-linked result list built
            under mutex+cond (producer/consumer rendezvous), a second
            traversal that re-folds the list, and an explicit free walk.

Every tier: self-complete ISO C11 (only bare <angle-bracket> system includes),
entry fn f_{idx}(int seed) returning a scalar int, discriminating (>=4 asserts,
>=2 distinct expected values from a Python oracle that EXACTLY mirrors the C),
F6-overflow-safe (all values bounded in [0, mod) with mod < 100, thread/slice
counts small and fixed, every accumulator reduced modulo `mod` so it stays in
[0, mod) -- no two-param multiply of unbounded values, no unbounded sum), and
every malloc is paired with free on every path (no ASan/analyzer leak). The
mutex serialises the critical section (data-race free per ISO C11 5.1.2.4) and
sum/max are commutative+associative so the verdict is interleaving-independent.
Thread creation and joins fail closed instead of returning an oracle-incompatible
partial reduction.
"""

from functools import lru_cache


def family_topic_56(idx, complexity=0):
    """Return a verified strict-C quadruplet for the pthreads reduction family.

    Args:
      idx: sample index; parameterizes the entry-fn / helper names and constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    nthreads = 3 + (idx % 4)        # 3..6 worker threads
    items = 4 + (idx % 3)           # 4..6 items per thread
    mul = 1 + (idx % 7)            # 1..7
    add = idx % 11                  # 0..10
    mod = 41 + (idx % 30)          # 41..70

    if complexity == 0:
        return _level0(idx, fn, nthreads, items, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, nthreads, items, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, nthreads, items, mul, add, mod)
    return _level3(idx, fn, nthreads, items, mul, add, mod)


def _topic_56_partials(seed, idx):
    """Return parameters, per-thread sums, and maxima for one signed seed."""
    nthreads = 3 + (idx % 4)
    items = 4 + (idx % 3)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 41 + (idx % 30)
    base = ((seed % mod) + mod) % mod

    def value(global_index):
        return (base + global_index * mul + add) % mod

    partials = tuple(
        sum(value(thread * items + offset) for offset in range(items))
        for thread in range(nthreads)
    )
    maxima = tuple(
        max(value(thread * items + offset) for offset in range(items))
        for thread in range(nthreads)
    )
    return items, mod, partials, maxima


def _oracle_topic_56(seed, idx, complexity=0):
    """Mirror each complete-thread reduction tier exactly."""
    tier = max(0, min(int(complexity), 3))
    items, mod, partials, maxima = _topic_56_partials(seed, idx)
    if tier == 0:
        return sum(partials) % mod
    if tier == 1:
        threshold = items * (mod // 2)
        return sum(partial for partial in partials if partial >= threshold) % mod
    if tier == 2:
        return (sum(partials) + max(maxima)) % mod
    node_values = [partial % mod for partial in partials]
    mean = sum(node_values) // len(node_values)
    at_or_above = sum(node >= mean for node in node_values)
    return (sum(node_values) + at_or_above) % mod


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed seeds discriminating all pthread tiers."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -1000, -100, -42, -17, -8, -3,
                  -1, 0, 1, 3, 8, 17, 42, 100, 1000)
    items, mod, _, _ = _topic_56_partials(0, idx)
    threshold = items * (mod // 2)
    branch_candidates = tuple(range(mod))
    if not any(
        any(partial < threshold for partial in _topic_56_partials(seed, idx)[2])
        for seed in selected
    ):
        selected.append(next(
            seed for seed in branch_candidates
            if any(partial < threshold for partial in _topic_56_partials(seed, idx)[2])
        ))
    if not any(
        any(partial >= threshold for partial in _topic_56_partials(seed, idx)[2])
        for seed in selected
    ):
        selected.append(next(
            seed for seed in branch_candidates
            if any(partial >= threshold for partial in _topic_56_partials(seed, idx)[2])
        ))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_56(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_56(seed, idx, tier)
                != _oracle_topic_56(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_56(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates + branch_candidates:
        if len(selected) == 8:
            seeds = tuple(selected)
            partial_sets = [_topic_56_partials(seed, idx)[2] for seed in seeds]
            if not any(any(partial < threshold for partial in row) for row in partial_sets):
                raise ValueError("topic 56 seeds do not witness filtered partials")
            if not any(any(partial >= threshold for partial in row) for row in partial_sets):
                raise ValueError("topic 56 seeds do not witness kept partials")
            return seeds
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 56 cannot find eight signed seeds")


# C snippet shared by all tiers: compute the bounded modular value for global
# index `gi` (an int already in scope). Mirrors field_val exactly.
def _val_expr(mod, mul, add):
    return "((((seed %% %d) + %d) %% %d + gi * %d + %d) %% %d)" % (mod, mod, mod, mul, add, mod)


# --------------------------------------------------------------------------- #
# tier 0 -- baseline parallel reduction under one mutex.                       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, nthreads, items, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_56(seed, idx, 0) for seed in seeds]
    code = (
        "#include <pthread.h>\n"
        "#include <stddef.h>\n\n"
        "struct Work_%d {\n" % idx +
        "    int seed;\n"
        "    int base;\n"
        "    int items;\n"
        "    int mod;\n"
        "    long *total;\n"
        "    pthread_mutex_t *lock;\n"
        "};\n\n"
        "/* One worker: fold a bounded modular slice into the shared accumulator. */\n"
        "static void *worker_%d(void *arg) {\n" % idx +
        "    struct Work_%d *w = (struct Work_%d *)arg;\n" % (idx, idx) +
        "    long partial = 0;\n"
        "    for (int j = 0; j < w->items; ++j) {\n"
        "        int gi = w->base + j;\n"
        "        int seed = w->seed;\n"
        "        int v = %s;\n" % _val_expr(mod, mul, add) +
        "        partial += v;\n"
        "    }\n"
        "    pthread_mutex_lock(w->lock);\n"
        "    long next_total = *(w->total) + partial;\n"
        "    while (next_total >= w->mod) next_total -= w->mod;\n"
        "    *(w->total) = next_total;\n"
        "    pthread_mutex_unlock(w->lock);\n"
        "    return NULL;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    enum { NT = %d, ITEMS = %d };\n" % (nthreads, items) +
        "    pthread_t tids[NT];\n"
        "    struct Work_%d works[NT];\n" % idx +
        "    pthread_mutex_t lock;\n"
        "    long total = 0;\n"
        "    if (pthread_mutex_init(&lock, NULL) != 0) return -1;\n"
        "    int started = 0;\n"
        "    int create_failed = 0;\n"
        "    for (int t = 0; t < NT; ++t) {\n"
        "        works[t].seed = seed;\n"
        "        works[t].base = t * ITEMS;\n"
        "        works[t].items = ITEMS;\n"
        "        works[t].mod = %d;\n" % mod +
        "        works[t].total = &total;\n"
        "        works[t].lock = &lock;\n"
        "        if (pthread_create(&tids[t], NULL, worker_%d, &works[t]) != 0) {\n" % idx +
        "            create_failed = 1;\n"
        "            break;\n"
        "        }\n"
        "        ++started;\n"
        "    }\n"
        "    int join_failed = 0;\n"
        "    for (int t = 0; t < started; ++t) {\n"
        "        if (pthread_join(tids[t], NULL) != 0) join_failed = 1;\n"
        "    }\n"
        "    int destroy_failed = pthread_mutex_destroy(&lock) != 0;\n"
        "    if (create_failed || join_failed || destroy_failed) return -1;\n"
        "    return (int)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d spawns %d POSIX worker threads; each folds a fixed slice of %d values, every value "
        "bounded in [0, %d) by a modular map, into a thread-local partial, then adds it to a shared "
        "long accumulator inside a pthread_mutex critical section. The mutex serialises the "
        "read-modify-write so the program is data-race free (ISO C11 5.1.2.4 / SEI CERT CON43-C), "
        "and because addition is commutative and associative the final total is identical for every "
        "thread interleaving. With %d threads x %d items, each value < %d, the maximum total is well "
        "under LONG_MAX so per SEI CERT INT32-C no overflow occurs; the result is reduced modulo %d, "
        "keeping it in [0, %d). The mutex is initialised and destroyed and every created thread is "
        "joined; creation, join, initialization, and destruction failures return -1 rather than an "
        "oracle-incompatible partial reduction. Distinct seeds yield distinct totals, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, nthreads, items, mod, nthreads, items, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): spawn %d pthreads, each summing a bounded slice of values "
        "((seed%%%d)+i*%d+%d)%%%d into a shared accumulator under a mutex, then return the total "
        "modulo %d." % (fn, nthreads, mod, mul, add, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 1 -- pre-build array stage + per-thread partials + post filter pass.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, nthreads, items, mul, add, mod):
    n = nthreads * items
    thr = items * (mod // 2)         # half-capacity slice threshold

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_56(seed, idx, 1) for seed in seeds]
    code = (
        "#include <pthread.h>\n"
        "#include <stddef.h>\n\n"
        "struct Work_%d {\n" % idx +
        "    const int *vals;\n"
        "    int base;\n"
        "    int items;\n"
        "    long partial;\n"
        "};\n\n"
        "/* Pre-build the bounded values array (one entry per global index). */\n"
        "static void build_vals_%d(unsigned base, int *vals, int n) {\n" % idx +
        "    for (int gi = 0; gi < n; ++gi) {\n"
        "        unsigned value = base;\n"
        "        value += (unsigned)gi * %dU;\n" % mul +
        "        value += %dU;\n" % add +
        "        while (value >= %dU) value -= %dU;\n" % (mod, mod) +
        "        vals[gi] = (int)value;\n"
        "    }\n"
        "}\n\n"
        "/* One worker: sum its slice of the precomputed array into a per-thread partial. */\n"
        "static void *worker_%d(void *arg) {\n" % idx +
        "    struct Work_%d *w = (struct Work_%d *)arg;\n" % (idx, idx) +
        "    long p = 0;\n"
        "    for (int j = 0; j < w->items; ++j) {\n"
        "        p += w->vals[w->base + j];\n"
        "    }\n"
        "    w->partial = p;\n"
        "    return NULL;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    enum { NT = %d, ITEMS = %d, N = %d };\n" % (nthreads, items, n) +
        "    int vals[N];\n"
        "    pthread_t tids[NT];\n"
        "    struct Work_%d works[NT];\n" % idx +
        "    int seed_rem = seed %% %d;\n" % mod +
        "    if (seed_rem < 0) seed_rem += %d;\n" % mod +
        "    build_vals_%d((unsigned)seed_rem, vals, N);\n" % idx +
        "    int started = 0;\n"
        "    int create_failed = 0;\n"
        "    for (int t = 0; t < NT; ++t) {\n"
        "        works[t].vals = vals;\n"
        "        works[t].base = t * ITEMS;\n"
        "        works[t].items = ITEMS;\n"
        "        works[t].partial = 0;\n"
        "        if (pthread_create(&tids[t], NULL, worker_%d, &works[t]) != 0) {\n" % idx +
        "            create_failed = 1;\n"
        "            break;\n"
        "        }\n"
        "        ++started;\n"
        "    }\n"
        "    int join_failed = 0;\n"
        "    for (int t = 0; t < started; ++t) {\n"
        "        if (pthread_join(tids[t], NULL) != 0) join_failed = 1;\n"
        "    }\n"
        "    if (create_failed || join_failed) return -1;\n"
        "    /* Post-processing: keep partials >= threshold and fold them modularly. */\n"
        "    long acc = 0;\n"
        "    for (int t = 0; t < started; ++t) {\n"
        "        if (works[t].partial >= %d) {\n" % thr +
        "            long next_acc = acc + works[t].partial;\n"
        "            while (next_acc >= %d) next_acc -= %d;\n" % (mod, mod) +
        "            acc = next_acc;\n"
        "        }\n"
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d first runs a serial PRE-processing stage that builds an array of %d values each bounded "
        "in [0, %d) by a modular map, then spawns %d POSIX worker threads, each of which sums its "
        "disjoint slice of that array into its own per-thread partial (no shared write, so no race -- "
        "ISO C11 5.1.2.4). After joining, a POST-processing pass keeps only the partials that reach "
        "the threshold %d and folds them modulo %d, so the accumulator stays in [0, %d). Each partial "
        "is bounded by %d items x (<%d) < LONG_MAX, so per SEI CERT INT32-C no overflow occurs; every "
        "created thread is joined, failures return -1 instead of folding a partial worker set, and "
        "no memory is allocated, so there is no leak. Distinct seeds "
        "yield distinct filtered folds, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, nthreads, thr, mod, mod, items, mod)
    )
    instruction = (
        "Implement int %s(int seed): precompute %d bounded values, have %d pthreads each sum their "
        "slice into a per-thread partial, then return the modulo-%d fold of the partials that are "
        ">= %d." % (fn, n, nthreads, mod, thr)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-array slots + slice-sum AND slice-max + cond-var barrier.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, nthreads, items, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_56(seed, idx, 2) for seed in seeds]
    code = (
        "#include <pthread.h>\n"
        "#include <stddef.h>\n\n"
        "struct Slot_%d {\n" % idx +
        "    int seed;\n"
        "    int base;\n"
        "    int items;\n"
        "    long ssum;\n"
        "    int smax;\n"
        "    int done;\n"
        "};\n\n"
        "struct Sync_%d {\n" % idx +
        "    pthread_mutex_t lock;\n"
        "    pthread_cond_t cv;\n"
        "    int finished;\n"
        "};\n\n"
        "struct Arg_%d {\n" % idx +
        "    struct Slot_%d *slot;\n" % idx +
        "    struct Sync_%d *sync;\n" % idx +
        "};\n\n"
        "/* Worker: record slice-sum AND slice-max, then signal completion on the cond var. */\n"
        "static void *worker_%d(void *arg) {\n" % idx +
        "    struct Arg_%d *a = (struct Arg_%d *)arg;\n" % (idx, idx) +
        "    struct Slot_%d *s = a->slot;\n" % idx +
        "    long ssum = 0;\n"
        "    int smax = 0;\n"
        "    for (int j = 0; j < s->items; ++j) {\n"
        "        int gi = s->base + j;\n"
        "        int seed = s->seed;\n"
        "        int v = %s;\n" % _val_expr(mod, mul, add) +
        "        ssum += v;\n"
        "        if (v > smax) smax = v;\n"
        "    }\n"
        "    s->ssum = ssum;\n"
        "    s->smax = smax;\n"
        "    pthread_mutex_lock(&a->sync->lock);\n"
        "    s->done = 1;\n"
        "    a->sync->finished += 1;\n"
        "    pthread_cond_signal(&a->sync->cv);\n"
        "    pthread_mutex_unlock(&a->sync->lock);\n"
        "    return NULL;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    enum { NT = %d, ITEMS = %d };\n" % (nthreads, items) +
        "    pthread_t tids[NT];\n"
        "    struct Slot_%d slots[NT];\n" % idx +
        "    struct Arg_%d args[NT];\n" % idx +
        "    struct Sync_%d sync;\n" % idx +
        "    if (pthread_mutex_init(&sync.lock, NULL) != 0) return -1;\n"
        "    if (pthread_cond_init(&sync.cv, NULL) != 0) {\n"
        "        (void)pthread_mutex_destroy(&sync.lock);\n"
        "        return -1;\n"
        "    }\n"
        "    sync.finished = 0;\n"
        "    int started = 0;\n"
        "    int create_failed = 0;\n"
        "    for (int t = 0; t < NT; ++t) {\n"
        "        slots[t].seed = seed;\n"
        "        slots[t].base = t * ITEMS;\n"
        "        slots[t].items = ITEMS;\n"
        "        slots[t].ssum = 0;\n"
        "        slots[t].smax = 0;\n"
        "        slots[t].done = 0;\n"
        "        args[t].slot = &slots[t];\n"
        "        args[t].sync = &sync;\n"
        "        if (pthread_create(&tids[t], NULL, worker_%d, &args[t]) != 0) {\n" % idx +
        "            create_failed = 1;\n"
        "            break;\n"
        "        }\n"
        "        ++started;\n"
        "    }\n"
        "    /* Barrier: wait on the cond var until every started worker has reported. */\n"
        "    int lock_acquired = pthread_mutex_lock(&sync.lock) == 0;\n"
        "    int wait_failed = !lock_acquired;\n"
        "    while (!wait_failed && sync.finished < started) {\n"
        "        if (pthread_cond_wait(&sync.cv, &sync.lock) != 0) wait_failed = 1;\n"
        "    }\n"
        "    if (lock_acquired && pthread_mutex_unlock(&sync.lock) != 0) wait_failed = 1;\n"
        "    int join_failed = 0;\n"
        "    for (int t = 0; t < started; ++t) {\n"
        "        if (pthread_join(tids[t], NULL) != 0) join_failed = 1;\n"
        "    }\n"
        "    /* Fold the two computed quantities: modular sum of slice-sums + overall max. */\n"
        "    long sum_acc = 0;\n"
        "    int max_acc = 0;\n"
        "    for (int t = 0; t < started; ++t) {\n"
        "        long next_sum = sum_acc + slots[t].ssum;\n"
        "        while (next_sum >= %d) next_sum -= %d;\n" % (mod, mod) +
        "        sum_acc = next_sum;\n"
        "        if (slots[t].smax > max_acc) max_acc = slots[t].smax;\n"
        "    }\n"
        "    int cond_destroy_failed = pthread_cond_destroy(&sync.cv) != 0;\n"
        "    int mutex_destroy_failed = pthread_mutex_destroy(&sync.lock) != 0;\n"
        "    if (create_failed || wait_failed || join_failed ||\n"
        "        cond_destroy_failed || mutex_destroy_failed) return -1;\n"
        "    long result = sum_acc + max_acc;\n"
        "    while (result >= %d) result -= %d;\n" % (mod, mod) +
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d spawns %d POSIX worker threads; each computes TWO quantities over its bounded slice -- a "
        "slice-sum and a slice-max (every value in [0, %d) by a modular map) -- writes them into its "
        "own struct slot, then under a pthread_mutex marks itself done, increments a shared counter "
        "and signals a condition variable. The main thread rendezvouses at a cond-var barrier "
        "(pthread_cond_wait in a while-loop guarding against spurious wakeups, ISO C11 / SEI CERT "
        "CON40-C) until all started workers have reported, then joins them and folds the slice-sums "
        "modulo %d together with the overall maximum, keeping the result in [0, %d). The mutex makes "
        "all shared accesses data-race free (ISO C11 5.1.2.4); each slice-sum is bounded by %d items "
        "x (<%d) < LONG_MAX so per SEI CERT INT32-C no overflow occurs. The mutex and cond var are "
        "destroyed and every thread is joined; lifecycle failures return -1 rather than folding a "
        "partial worker set. Distinct seeds yield distinct "
        "sum+max folds, so the testbench discriminates against any constant-return stub." %
        (idx, nthreads, mod, mod, mod, items, mod)
    )
    instruction = (
        "Implement int %s(int seed): have %d pthreads each record a slice-sum and a slice-max of "
        "bounded values, rendezvous on a condition-variable barrier, then return (sum of slice-sums "
        "mod %d + overall max) mod %d." % (fn, nthreads, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# tier 3 -- one heap result arena + linked list via mutex+cond +                #
#           a second traversal + explicit free walk.                           #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, nthreads, items, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_56(seed, idx, 3) for seed in seeds]
    code = (
        "#include <pthread.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "struct Queue_%d {\n" % idx +
        "    pthread_mutex_t lock;\n"
        "    pthread_cond_t cv;\n"
        "    struct Node_%d *head;\n" % idx +
        "    int finished;\n"
        "};\n\n"
        "struct Work_%d {\n" % idx +
        "    int seed;\n"
        "    int base;\n"
        "    int items;\n"
        "    struct Node_%d *node;\n" % idx +
        "    struct Queue_%d *q;\n" % idx +
        "};\n\n"
        "/* Producer: compute a bounded slice-sum, push its owned arena node. */\n"
        "static void *worker_%d(void *arg) {\n" % idx +
        "    struct Work_%d *w = (struct Work_%d *)arg;\n" % (idx, idx) +
        "    long ssum = 0;\n"
        "    for (int j = 0; j < w->items; ++j) {\n"
        "        int gi = w->base + j;\n"
        "        int seed = w->seed;\n"
        "        int v = %s;\n" % _val_expr(mod, mul, add) +
        "        ssum += v;\n"
        "    }\n"
        "    while (ssum >= %d) ssum -= %d;\n" % (mod, mod) +
        "    w->node->value = (int)ssum;\n"
        "    pthread_mutex_lock(&w->q->lock);\n"
        "    w->node->next = w->q->head;\n"
        "    w->q->head = w->node;\n"
        "    w->q->finished += 1;\n"
        "    pthread_cond_signal(&w->q->cv);\n"
        "    pthread_mutex_unlock(&w->q->lock);\n"
        "    return NULL;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    enum { NT = %d, ITEMS = %d };\n" % (nthreads, items) +
        "    pthread_t tids[NT];\n"
        "    struct Work_%d works[NT];\n" % idx +
        "    struct Queue_%d q;\n" % idx +
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" %
        (idx, idx, nthreads) +
        "    if (nodes == NULL) return -1;\n"
        "    if (pthread_mutex_init(&q.lock, NULL) != 0) { free(nodes); return -1; }\n"
        "    if (pthread_cond_init(&q.cv, NULL) != 0) {\n"
        "        (void)pthread_mutex_destroy(&q.lock);\n"
        "        free(nodes);\n"
        "        return -1;\n"
        "    }\n"
        "    q.head = NULL;\n"
        "    q.finished = 0;\n"
        "    int started = 0;\n"
        "    int create_failed = 0;\n"
        "    for (int t = 0; t < NT; ++t) {\n"
        "        works[t].seed = seed;\n"
        "        works[t].base = t * ITEMS;\n"
        "        works[t].items = ITEMS;\n"
        "        works[t].node = &nodes[t];\n"
        "        works[t].q = &q;\n"
        "        if (pthread_create(&tids[t], NULL, worker_%d, &works[t]) != 0) {\n" % idx +
        "            create_failed = 1;\n"
        "            break;\n"
        "        }\n"
        "        ++started;\n"
        "    }\n"
        "    /* Real cond-var rendezvous: every started producer must publish. */\n"
        "    int lock_acquired = pthread_mutex_lock(&q.lock) == 0;\n"
        "    int wait_failed = !lock_acquired;\n"
        "    while (!wait_failed && q.finished < started) {\n"
        "        if (pthread_cond_wait(&q.cv, &q.lock) != 0) wait_failed = 1;\n"
        "    }\n"
        "    if (lock_acquired && pthread_mutex_unlock(&q.lock) != 0) wait_failed = 1;\n"
        "    int join_failed = 0;\n"
        "    for (int t = 0; t < started; ++t) {\n"
        "        if (pthread_join(tids[t], NULL) != 0) join_failed = 1;\n"
        "    }\n"
        "    /* Traversal 1: count nodes and modular-sum their values. */\n"
        "    long sum_total = 0;\n"
        "    long sum_mod = 0;\n"
        "    int cnt = 0;\n"
        "    for (struct Node_%d *p = q.head; p != NULL; p = p->next) {\n" % idx +
        "        sum_total += p->value;\n"
        "        sum_mod += p->value;\n"
        "        while (sum_mod >= %d) sum_mod -= %d;\n" % (mod, mod) +
        "        ++cnt;\n"
        "    }\n"
        "    int mean = 0;\n"
        "    long mean_remainder = sum_total;\n"
        "    while (cnt > 0 && mean_remainder >= (long)cnt) {\n"
        "        mean_remainder -= (long)cnt;\n"
        "        ++mean;\n"
        "    }\n"
        "    /* Traversal 2: count nodes whose value is at or above the mean. */\n"
        "    int ge = 0;\n"
        "    for (struct Node_%d *p = q.head; p != NULL; p = p->next) {\n" % idx +
        "        if (p->value >= mean) ++ge;\n"
        "    }\n"
        "    free(nodes);\n"
        "    int cond_destroy_failed = pthread_cond_destroy(&q.cv) != 0;\n"
        "    int mutex_destroy_failed = pthread_mutex_destroy(&q.lock) != 0;\n"
        "    if (create_failed || wait_failed || join_failed ||\n"
        "        cond_destroy_failed || mutex_destroy_failed) return -1;\n"
        "    long result = sum_mod + ge;\n"
        "    while (result >= %d) result -= %d;\n" % (mod, mod) +
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a producer/consumer pipeline over %d POSIX threads. Each producer computes a "
        "bounded slice-sum (every value in [0, %d) by a modular map), reduces it modulo %d to a node "
        "value, then under a pthread_mutex+condition-variable critical section splices its owned "
        "node from one exact arena onto a shared singly-linked list and signals completion. The "
        "mutex makes the list mutation data-race free (ISO C11 5.1.2.4 / SEI CERT CON43-C). After "
        "joining all threads the main thread makes TWO traversals of the list: traversal 1 "
        "modular-sums the node values and derives their integer mean; traversal 2 counts the nodes at "
        "or above that mean. Although the list ORDER depends on interleaving, both folds (a modular "
        "sum and a count) are order-independent, so the verdict is deterministic. Each slice-sum is "
        "bounded by %d items x (<%d) < LONG_MAX and every accumulator is reduced modulo %d, so per "
        "SEI CERT INT32-C nothing overflows. One fixed-size typed arena replaces per-worker allocation; "
        "bounded repeated subtraction derives the mean without a signed division surface, and creation/"
        "join/wait failures return -1 rather than accepting a partial "
        "worker set. The arena is freed and mutex/cond var are destroyed, per SEI CERT MEM31-C. Distinct "
        "seeds yield distinct folds, so the testbench discriminates against any constant-return stub." %
        (idx, nthreads, mod, mod, items, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): allocate one result-node arena and have %d pthreads each push its "
        "node holding a slice-sum (mod %d) onto a shared linked list under mutex+cond, then traverse twice -- once to "
        "modular-sum the values and derive their mean, once to count nodes at or above the mean -- "
        "free the list, and return (modular sum + that count) mod %d." % (fn, nthreads, mod, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(fn, seeds, exps, code, reasoning, instruction):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 56 oracle seeds do not discriminate")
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
        "topic": "Systems & POSIX: Multi-threading (pthreads/mutex/cond)",
    }


def gen_topic_56_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every pthread reduction tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_56(seed, idx, complexity),
            discriminates_because=f"pthread-reduction-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_56.gen_tests = gen_topic_56_tests


def gen_topic_56_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for complete pthread reductions."""
    from mutation_library import (
        FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions,
    )

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_56(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_56(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_56.gen_negatives = gen_topic_56_negatives
