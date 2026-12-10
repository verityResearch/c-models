"""C11 mutex-via-atomic_compare_exchange family, COMPLEXITY-TIERED into four
structurally distinct skeletons (complexity 0..3, clamped internally).

Every tier builds a single-threaded spinlock mutex on an `atomic_int` using
`atomic_compare_exchange_strong` (the canonical C11 lock-free primitive,
ISO C11 7.17.7.4), then drives a deterministic, seed-derived workload through
the try_lock / unlock protocol so the entry function f_{idx}(int seed) returns a
SCALAR int that varies with the seed (probeable / discriminating against any
constant-return stub).

  Level 0 -- baseline critical section: lock a mutex, mutate a single
    lock-protected accumulator across a bounded run of seed-derived steps, each
    step guarded by an acquire/release pair, then return the accumulator.

  Level 1 -- + a pre-pass that classifies each step (a second helper / filter):
    a first pass marks which seed-derived steps are "active" (a predicate); the
    locked critical section then folds only the active steps. Two stages.

  Level 2 -- two lock-protected quantities folded together: the critical section
    maintains BOTH a running accumulator AND a parallel max-tracker over the
    seed-derived stream, and the result folds the two (a richer in-lock state).

  Level 3 -- heap-backed event queue + try-lock contention accounting: build a
    malloc'd array of seed-derived events, then drain it through the mutex; each
    drain first does a deliberately-contended try_lock that MUST fail (proving
    the lock invariant) and is counted, before the real acquire/critical
    section/release. The result folds the drained accumulator with the
    contention count. Every malloc is freed on every path.

Each level: self-complete warning-clean ISO C11 (only <angle-bracket> system
includes, own helpers, unique idx-suffixed names), entry fn f_{idx}(int seed)
returning a scalar int, discriminating (>=3 asserts, >=2 distinct expected from
a Python oracle that EXACTLY mirrors the C, floored modulo on both sides),
F6-overflow-safe (all per-step values bounded in [0, mod) with mod < 64 and the
accumulator reduced modulo `mod` every step so it stays in [0, mod) -- no
unbounded accumulation, no two-unbounded-operand multiply), and frees every
allocation. CERT CON40-C: the atomic object is never referenced twice in one
expression -- `expected` is a plain local and each CAS / store / load is its own
statement.
"""

from functools import lru_cache


def family_topic_63(idx, complexity=0):
    """Return a verified strict-C quadruplet for the CAS-mutex family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 6 + (idx % 5)          # 6..10 steps
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 11             # 0..10
    mod = 17 + (idx % 30)      # 17..46  (< 64, keeps everything tiny)
    ctx = (idx, fn, n, mul, add, mod)
    if complexity == 0:
        return _level0(*ctx)
    if complexity == 1:
        return _level1(*ctx)
    if complexity == 2:
        return _level2(*ctx)
    return _level3(*ctx)


def _topic_63_params(idx):
    return 6 + idx % 5, 1 + idx % 7, idx % 11, 17 + idx % 30


def _topic_63_values(seed, idx):
    """Return the bounded step stream used by every CAS-lock tier."""
    n, mul, add, mod = _topic_63_params(idx)
    normalized = ((seed % mod) + mod) % mod
    return tuple((normalized + i * mul + add) % mod for i in range(n))


def _oracle_topic_63(seed, idx, complexity=0):
    """Mirror the selected CAS-lock tier exactly."""
    tier = max(0, min(int(complexity), 3))
    values = _topic_63_values(seed, idx)
    mod = 17 + idx % 30
    if tier == 0:
        return sum(values) % mod
    if tier == 1:
        return sum(value + i for i, value in enumerate(values)
                   if value % 3 != 0) % mod
    if tier == 2:
        return (sum(values) + max(values)) % mod
    return (sum(values) + len(values)) % mod


def _c_remainder(value, modulus):
    """ISO C truncated remainder for a positive modulus."""
    return value % modulus if value >= 0 else -(abs(value) % modulus)


def _topic_63_unvalidated_values(seed, idx):
    """Step stream when signed floor-mod input normalization is omitted."""
    n, mul, add, mod = _topic_63_params(idx)
    base = _c_remainder(seed, mod)
    return tuple(
        _c_remainder(base + i * mul + add, mod) for i in range(n))


def _oracle_topic_63_unvalidated(seed, idx, complexity=0):
    """Mirror the exact C behavior after removing the input-domain gate."""
    tier = max(0, min(int(complexity), 3))
    values = _topic_63_unvalidated_values(seed, idx)
    mod = _topic_63_params(idx)[3]
    if tier == 0:
        return _c_remainder(sum(values), mod)
    if tier == 1:
        return _c_remainder(sum(
            value + i for i, value in enumerate(values)
            if _c_remainder(value, 3) != 0), mod)
    if tier == 2:
        return _c_remainder(sum(values) + max((0, *values)), mod)
    acc = 0
    for value in values:
        acc = _c_remainder(acc + value, mod)
    return _c_remainder(acc + len(values), mod)


def _c_seed_init(modulus, *, normalized=True):
    """Emit an entry-local INT_MIN-safe map or signed-remainder bug."""
    if not normalized:
        return "    int v = seed %% %d;\n" % modulus
    return (
        "    int v;\n"
        + "    if (seed >= 0) {\n"
        + "        v = (int)((unsigned int)seed %% %du);\n" % modulus
        + "    } else {\n"
        + "        unsigned int magnitude = 0u - (unsigned int)seed;\n"
        + "        unsigned int rem = magnitude %% %du;\n" % modulus
        + "        v = rem == 0u ? 0 : (int)(%du - rem);\n" % modulus
        + "    }\n"
    )


def _c_reduce(idx, modulus):
    """Emit a bounded reduction that also mirrors signed-remainder negatives."""
    return (
        "static int reduce_%d(int value) {\n" % idx
        + "    while (value >= %d) value -= %d;\n" % (modulus, modulus)
        + "    while (value <= -%d) value += %d;\n" % (modulus, modulus)
        + "    return value;\n"
        + "}\n"
    )


def _remove_topic_63_input_normalization(source, modulus):
    """Replace the unique safe entry map with its signed-remainder bug."""
    safe = _c_seed_init(modulus)
    unsafe = _c_seed_init(modulus, normalized=False)
    if source.count(safe) != 1:
        raise ValueError("topic-63 seed normalization is not unique")
    return source.replace(safe, unsafe, 1)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses spanning classifier decisions."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(range(-64, 65))

    def coverage(seeds):
        active = {
            value % 3 != 0
            for seed in seeds
            for value in _topic_63_values(seed, idx)
        }
        distinct = {
            tier for tier in range(4)
            if len({_oracle_topic_63(seed, idx, tier) for seed in seeds}) >= 2
        }
        return active, distinct

    while True:
        active, distinct = coverage(selected)
        if active == {False, True} and distinct == set(range(4)):
            break
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: (
                len(coverage(selected + [seed])[1]),
                len(coverage(selected + [seed])[0]),
            ),
        )
        selected.append(best)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8:
        raise ValueError("topic 63 witness selection did not produce eight seeds")
    active, distinct = coverage(selected)
    if active != {False, True} or distinct != set(range(4)):
        raise ValueError("topic 63 witnesses do not cover tier decisions")
    return tuple(selected)


# Shared C: a spinlock mutex on an atomic_int via atomic_compare_exchange_strong.
# CON40-C: `expected` is a plain local; the atomic is referenced once per stmt.
def _mutex_helpers(idx):
    return (
        "/* try_lock: CAS 0->1; true on acquire, false if already held. */\n"
        "static int try_lock_%d(atomic_int *lock) {\n" % idx +
        "    int expected = 0;\n"
        "    return atomic_compare_exchange_strong_explicit(\n"
        "        lock, &expected, 1, memory_order_acquire, memory_order_relaxed);\n"
        "}\n\n"
        "/* unlock: release the mutex. */\n"
        "static void unlock_%d(atomic_int *lock) {\n" % idx +
        "    atomic_store_explicit(lock, 0, memory_order_release);\n"
        "}\n\n"
        "/* Spin until the mutex is acquired (single-thread: succeeds at once). */\n"
        "static void lock_%d(atomic_int *lock) {\n" % idx +
        "    while (!try_lock_%d(lock)) { /* spin */ }\n" % idx +
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: one lock-protected accumulator over seed-derived steps. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_63(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdatomic.h>\n\n"
        + _mutex_helpers(idx)
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        "    atomic_int lock = 0;\n"
        "    int acc = 0;\n"
        "    int n = %d;\n" % n +
        _c_seed_init(mod) +
        "    v += %d;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        lock_%d(&lock);\n" % idx +
        "        /* critical section: mutate the shared accumulator. */\n"
        "        acc += v;\n"
        "        acc = reduce_%d(acc);\n" % idx +
        "        unlock_%d(&lock);\n" % idx +
        "        v += %d;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "\n"
        "f_%d builds a single-threaded spinlock mutex on an atomic_int via "
        "atomic_compare_exchange_strong, the canonical C11 lock-free primitive "
        "(ISO C11 7.17.7.4): try_lock loads expected=0 into a plain local and "
        "CAS-swaps 0->1, lock spins until it succeeds, unlock atomic_stores 0. "
        "It then runs %d seed-derived steps, each one bounded in [0, %d) by a "
        "floored modular map, and folds each step into a shared accumulator "
        "INSIDE the critical section (acquire/mutate/release). The accumulator "
        "is reduced modulo %d every step so it stays in [0, %d): per SEI CERT "
        "INT30-C/INT32-C no signed overflow can occur (no value or partial sum "
        "ever leaves [0, %d), and there is no two-unbounded-operand multiply). "
        "CERT CON40-C is honoured: the atomic object is never referenced twice "
        "in one expression -- expected is a plain local and each CAS/store/load "
        "is its own statement. Distinct seeds yield distinct accumulators, so "
        "the testbench discriminates against any constant-return stub.\n"
        "" % (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11: build a spinlock mutex on "
        "an atomic_int using atomic_compare_exchange_strong, then for %d steps "
        "(step i = ((seed%%%d)+i*%d+%d)%%%d) acquire the lock, add the step value "
        "into a shared accumulator modulo %d, and release. Return the "
        "accumulator. Cite the C11 memory model (ISO C11 7.17 atomics) and SEI "
        "CERT CON40-C." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-pass classifier + locked fold of only the "active" steps.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_63(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdatomic.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "/* Predicate: a step is active iff its value is not a multiple of 3. */\n"
        "static int active_%d(int v) {\n" % idx +
        "    int rem = v;\n"
        "    while (rem >= 3) rem -= 3;\n"
        "    while (rem <= -3) rem += 3;\n"
        "    return rem != 0;\n"
        "}\n\n"
        + _mutex_helpers(idx) +
        "int %s(int seed) {\n" % fn +
        "    atomic_int lock = 0;\n"
        "    int n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    int flags[%d];\n" % n +
        "    /* Stage 1: compute each step value and classify it (pre-pass). */\n"
        + _c_seed_init(mod) +
        "    v += %d;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        vals[i] = v;\n"
        "        flags[i] = active_%d(v);\n" % idx +
        "        v += %d;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    /* Stage 2: locked fold of (value + index) over active steps only. */\n"
        "    int acc = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        if (flags[i]) {\n"
        "            lock_%d(&lock);\n" % idx +
        "            acc += vals[i] + i;\n"
        "            acc = reduce_%d(acc);\n" % idx +
        "            unlock_%d(&lock);\n" % idx +
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "\n"
        "f_%d builds a single-threaded spinlock mutex on an atomic_int via "
        "atomic_compare_exchange_strong (ISO C11 7.17.7.4 -- CAS 0->1 to "
        "acquire, atomic_store 0 to release), then runs a TWO-STAGE pipeline. "
        "Stage 1 (pre-pass) computes %d seed-derived step values, each bounded "
        "in [0, %d) by a floored modular map, and classifies each step active "
        "iff its value is not a multiple of 3 (ISO C11 6.5.5 modular "
        "arithmetic). Stage 2 acquires the mutex and folds (value + index) into "
        "a shared accumulator for ONLY the active steps, reducing modulo %d each "
        "time so the accumulator stays in [0, %d). Per SEI CERT "
        "INT30-C/INT32-C nothing overflows: every value, the index addend, and "
        "every partial sum stay tiny and bounded (no two-unbounded-operand "
        "multiply). CERT CON40-C: the atomic is referenced once per statement "
        "(expected is a plain local). Distinct seeds activate different steps "
        "and yield distinct accumulators, so the testbench discriminates "
        "against any constant-return stub.\n"
        "" % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11: build a spinlock mutex on "
        "an atomic_int with atomic_compare_exchange_strong. First classify each "
        "of %d steps (step i = ((seed%%%d)+i*%d+%d)%%%d) as active iff its value "
        "is not a multiple of 3; then under the lock fold (value + index) of the "
        "active steps into an accumulator modulo %d and return it. Cite ISO C11 "
        "7.17 atomics and SEI CERT CON40-C." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- two lock-protected quantities (accumulator + max) folded together.#
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_63(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdatomic.h>\n\n"
        + _mutex_helpers(idx)
        + _c_reduce(idx, mod) + "\n"
        "/* Shared state guarded by the mutex: a running sum and a running max. */\n"
        "struct state_%d {\n" % idx +
        "    int acc;\n"
        "    int mx;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    atomic_int lock = 0;\n"
        "    struct state_%d st;\n" % idx +
        "    st.acc = 0;\n"
        "    st.mx = 0;\n"
        "    int n = %d;\n" % n +
        _c_seed_init(mod) +
        "    v += %d;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        lock_%d(&lock);\n" % idx +
        "        /* critical section: update BOTH protected quantities. */\n"
        "        st.acc += v;\n"
        "        st.acc = reduce_%d(st.acc);\n" % idx +
        "        if (v > st.mx) {\n"
        "            st.mx = v;\n"
        "        }\n"
        "        unlock_%d(&lock);\n" % idx +
        "        v += %d;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    /* Fold the two protected quantities (both in [0, %d)). */\n" % mod +
        "    int result = st.acc + st.mx;\n"
        "    return reduce_%d(result);\n" % idx +
        "}\n"
    )
    reasoning = (
        "\n"
        "f_%d builds a single-threaded spinlock mutex on an atomic_int via "
        "atomic_compare_exchange_strong (ISO C11 7.17.7.4), then maintains a "
        "RICHER shared state -- a struct with both a running accumulator and a "
        "running max -- guarded by the mutex. For each of %d seed-derived steps "
        "(value bounded in [0, %d) by a floored modular map) it acquires the "
        "lock, adds the value into acc modulo %d AND updates the max, then "
        "releases. The result folds the two protected quantities, (acc + mx) "
        "modulo %d. Both quantities live in [0, %d) by construction, so per SEI "
        "CERT INT30-C/INT32-C no signed overflow occurs (acc is reduced each "
        "step, mx is a single bounded value, and their sum is reduced once more; "
        "no two-unbounded-operand multiply). CERT CON40-C: the atomic is "
        "referenced once per statement, expected is a plain local. Distinct "
        "seeds yield distinct (acc, mx) and thus distinct results, so the "
        "testbench discriminates against any constant-return stub.\n"
        "" % (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11: build a spinlock mutex on "
        "an atomic_int with atomic_compare_exchange_strong guarding a struct of "
        "{acc, max}. For each of %d steps (step i = ((seed%%%d)+i*%d+%d)%%%d) "
        "acquire the lock, add the value into acc modulo %d and update the max, "
        "then release. Return (acc + max) modulo %d. Cite ISO C11 7.17 atomics "
        "and SEI CERT CON40-C." % (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap event queue drained through the mutex + contention counting. #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_63(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stdatomic.h>\n"
        "#include <stdlib.h>\n\n"
        + _mutex_helpers(idx)
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        "    int n = %d;\n" % n +
        "    /* Heap-backed event queue of seed-derived values. */\n"
        "    int *events = malloc(sizeof(int[%d]));\n" % n +
        "    if (events == NULL) {\n"
        "        return -1;\n"
        "    }\n"
        + _c_seed_init(mod) +
        "    v += %d;\n" % add +
        "    v = reduce_%d(v);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        events[i] = v;\n"
        "        v += %d;\n" % mul +
        "        v = reduce_%d(v);\n" % idx +
        "    }\n"
        "    atomic_int lock = 0;\n"
        "    int acc = 0;\n"
        "    int contended = 0;\n"
        "    /* Drain the queue through the mutex. */\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        lock_%d(&lock);\n" % idx +
        "        /* With the lock HELD, a contended try_lock MUST fail -- count it\n"
        "           (proves the CAS-mutex invariant: no double-acquire). */\n"
        "        if (!try_lock_%d(&lock)) {\n" % idx +
        "            ++contended;\n"
        "        }\n"
        "        /* critical section: consume the event. */\n"
        "        acc += events[i];\n"
        "        acc = reduce_%d(acc);\n" % idx +
        "        unlock_%d(&lock);\n" % idx +
        "    }\n"
        "    free(events);\n"
        "    /* Fold the drained accumulator with the contention count. */\n"
        "    int result = acc + contended;\n"
        "    return reduce_%d(result);\n" % idx +
        "}\n"
    )
    reasoning = (
        "\n"
        "f_%d builds a single-threaded spinlock mutex on an atomic_int via "
        "atomic_compare_exchange_strong (ISO C11 7.17.7.4), then allocates a "
        "heap-backed event queue of %d seed-derived values (each bounded in "
        "[0, %d) by a floored modular map) and drains it through the mutex. For "
        "each event it acquires the lock, then -- while the lock is HELD -- "
        "issues a deliberately-contended try_lock that MUST fail (the CAS "
        "0->1 cannot succeed because the lock is already 1), proving the mutual-"
        "exclusion invariant; that failure is counted. The event is then "
        "consumed in the critical section (acc reduced modulo %d) and the lock "
        "released. The result folds the drained accumulator with the contention "
        "count, both reduced modulo %d, so per SEI CERT INT30-C/INT32-C "
        "everything stays in [0, %d) and no signed overflow occurs (no two-"
        "unbounded-operand multiply). The malloc'd queue is freed on every path "
        "including the OOM early-return, per SEI CERT MEM31-C (no leak). CERT "
        "CON40-C: the atomic is referenced once per statement, expected is a "
        "plain local. Distinct seeds yield distinct drained accumulators and "
        "thus distinct results, so the testbench discriminates against any "
        "constant-return stub.\n"
        "" % (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) in strict ISO C11: malloc an event queue of "
        "%d seed-derived values (event i = ((seed%%%d)+i*%d+%d)%%%d), then build "
        "a spinlock mutex on an atomic_int with atomic_compare_exchange_strong "
        "and drain the queue: per event acquire the lock, do a contended "
        "try_lock that must fail (count it), consume the event into an "
        "accumulator modulo %d, and release. Free the queue and return "
        "(acc + contended) modulo %d. Cite ISO C11 7.17 atomics and SEI CERT "
        "CON40-C / MEM31-C." % (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 63 oracle seeds do not discriminate")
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
        "topic": "C11 Memory Model & Concurrency: Implementing mutexes using atomic_compare_exchange",
    }


def gen_topic_63_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning CAS-lock classifier decisions."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_63(seed, idx, complexity),
            discriminates_because=f"cas-mutex-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_63.gen_tests = gen_topic_63_tests


def gen_topic_63_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for CAS mutexes."""
    from mutation_library import (
        FamilyContext, gen_via_mutation_lib,
        scale_entry_return_expressions,
    )

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_63(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_63(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: (
                    scale_entry_return_expressions(code, "f_%d" % idx)),
                "missing_input_validation": lambda code: (
                    _remove_topic_63_input_normalization(
                        code, 17 + idx % 30)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_63_unvalidated(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "missing_input_validation"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_63.gen_negatives = gen_topic_63_negatives
