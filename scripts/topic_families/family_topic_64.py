"""Topic-64 family: C11 memory model & happens-before, COMPLEXITY-TIERED.

TOPIC: "C11 Memory Model & Concurrency: Reasoning about happens-before
relationships".

Four structurally DISTINCT skeletons (different code shapes, not just constants).
Every level models the C11 release/acquire synchronization machinery
DETERMINISTICALLY in a single thread: a producer release-stores a publication
token after a relaxed data store, a consumer acquire-loads that exact token,
and the synchronizes-with edge (ISO C11 5.1.2.4 / 7.17.3) establishes
happens-before so the data store is visible. A zero token is an application-level
"dropped" sentinel; it does not cancel the synchronization edge. Because
everything is sequenced-before within one thread the replay is deterministic.

  complexity 0 -- baseline: replay ONE handshake over a small array of (payload,
                  flag) message slots, folding the visible payloads modularly.
                  Uses atomic_uint + explicit memory orders; single forward pass.
  complexity 1 -- + a pre-filter stage: a first pass classifies each slot's flag
                  as "published" (release of a non-zero flag) vs dropped, then a
                  SECOND pass folds only the published slots. Extra helper + an
                  extra traversal (filter -> fold pipeline).
  complexity 2 -- a causal-clock chain: each published slot carries forward a
                  running release/acquire clock, and we fold a SECOND
                  computed quantity (a happens-before clock total) into the result
                  alongside the payload fold -- a richer record + two accumulators.
  complexity 3 -- heap message queue: allocate one linked-list node arena,
                  replay the handshake node-by-node propagating an acquire clock,
                  then a recursive traversal sums the payloads that are causally
                  visible (clock-ordered). Pointer-linked structure + recursion +
                  exact-arena free on every path.

Every level: self-complete ISO C11 (only bare <angle-bracket> includes), entry fn
f_{idx}(int seed) returning a scalar int, discriminating (>=4 asserts, >=2
distinct expected values from a Python oracle that EXACTLY mirrors the C bit for
bit), F6-overflow-safe (the seed is floored-modulo reduced into [0, mod) with
mod < 1000 on the FIRST line, every fold is taken modulo mod so no accumulator
can overflow, no two-param multiply of unbounded values), and every allocation
is paired with free (no ASan/analyzer leak).
"""

from functools import lru_cache


def family_topic_64(idx, complexity=0):
    """Return a verified strict-C quadruplet for the happens-before family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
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


_TOPIC = "C11 Memory Model & Concurrency: Reasoning about happens-before relationships"


# --- shared oracle helper: floored modulo, mirrors C ((x % m) + m) % m ------
def _fmod(x, m):
    return ((x % m) + m) % m


def _topic_64_params(idx):
    return 5 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30


def _topic_64_payloads_flags(seed, idx):
    """Return the bounded payload/token stream shared by every tier."""
    n, mul, add, mod = _topic_64_params(idx)
    normalized = _fmod(seed, mod)
    payloads = tuple((normalized + i * mul + add) % mod for i in range(n))
    flags = tuple((normalized + i * 3 + 1) % mod for i in range(n))
    return payloads, flags


def _oracle_topic_64(seed, idx, complexity=0):
    """Mirror the selected publication-policy tier exactly."""
    tier = max(0, min(int(complexity), 3))
    payloads, flags = _topic_64_payloads_flags(seed, idx)
    mod = 40 + idx % 30
    if tier == 0:
        return sum(payload for payload, flag in zip(payloads, flags) if flag != 0) % mod
    if tier == 1:
        return sum((payload + i) % mod
                   for i, (payload, flag) in enumerate(zip(payloads, flags))
                   if flag != 0 and payload != 0) % mod
    if tier == 2:
        clock = 0
        payload_acc = 0
        clock_acc = 0
        for payload, flag in zip(payloads, flags):
            if flag != 0:
                clock = (clock + 1) % mod
                payload_acc = (payload_acc + payload) % mod
                clock_acc = (clock_acc + clock) % mod
        return (payload_acc + clock_acc) % mod
    intact = True
    total = 0
    for payload, flag in zip(payloads, flags):
        visible = intact and flag != 0
        if visible:
            total = (total + payload) % mod
        if flag == 0:
            intact = False
    return total


def _c_quot(value, divisor):
    """C11 signed quotient truncated toward zero."""
    magnitude = abs(value) // abs(divisor)
    return -magnitude if (value < 0) != (divisor < 0) else magnitude


def _c_rem(value, modulus):
    """C11 signed remainder paired with the truncated quotient."""
    return value - _c_quot(value, modulus) * modulus


def _topic_64_unvalidated_payloads_flags(seed, idx):
    """Build streams after omitting only the entry floor-mod guard."""
    n, mul, add, mod = _topic_64_params(idx)
    raw = _c_rem(seed, mod)
    payloads = tuple(_c_rem(raw + i * mul + add, mod) for i in range(n))
    flags = tuple(_c_rem(raw + i * 3 + 1, mod) for i in range(n))
    return payloads, flags


def _oracle_topic_64_unvalidated(seed, idx, complexity=0):
    """Mirror a publication tier with the signed-input guard omitted."""
    tier = max(0, min(int(complexity), 3))
    payloads, flags = _topic_64_unvalidated_payloads_flags(seed, idx)
    mod = 40 + idx % 30
    if tier == 0:
        total = 0
        for payload, flag in zip(payloads, flags):
            if flag != 0:
                total = _c_rem(total + payload, mod)
        return total
    if tier == 1:
        total = 0
        for i, (payload, flag) in enumerate(zip(payloads, flags)):
            if flag != 0 and payload != 0:
                total = _c_rem(total + _c_rem(payload + i, mod), mod)
        return total
    if tier == 2:
        clock = payload_acc = clock_acc = 0
        for payload, flag in zip(payloads, flags):
            if flag != 0:
                clock = _c_rem(clock + 1, mod)
                payload_acc = _c_rem(payload_acc + payload, mod)
                clock_acc = _c_rem(clock_acc + clock, mod)
        return _c_rem(payload_acc + clock_acc, mod)
    intact = True
    total = 0
    for payload, flag in zip(payloads, flags):
        if intact and flag != 0:
            total = _c_rem(total + payload, mod)
        if flag == 0:
            intact = False
    return total


def _c_seed_init(modulus, *, normalized=True):
    """Emit an entry-local INT_MIN-safe map or signed-remainder bug."""
    if not normalized:
        return "    int s = seed %% %d;\n" % modulus
    return (
        "    int s;\n"
        + "    if (seed >= 0) {\n"
        + "        s = (int)((unsigned int)seed %% %du);\n" % modulus
        + "    } else {\n"
        + "        unsigned int magnitude = 0u - (unsigned int)seed;\n"
        + "        unsigned int rem = magnitude %% %du;\n" % modulus
        + "        s = rem == 0u ? 0 : (int)(%du - rem);\n" % modulus
        + "    }\n"
    )


def _c_reduce(idx, modulus):
    """Emit bounded reduction that also mirrors signed-remainder negatives."""
    return (
        "static int reduce_%d(int value) {\n" % idx
        + "    while (value >= %d) value -= %d;\n" % (modulus, modulus)
        + "    while (value <= -%d) value += %d;\n" % (modulus, modulus)
        + "    return value;\n"
        + "}\n"
    )


def _remove_topic_64_input_normalization(source, modulus):
    """Replace the unique safe entry map with its signed-remainder bug."""
    safe = _c_seed_init(modulus)
    unsafe = _c_seed_init(modulus, normalized=False)
    if source.count(safe) != 1:
        raise ValueError("topic-64 seed normalization is not unique")
    return source.replace(safe, unsafe, 1)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses spanning dropped tokens and chain states."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(range(-128, 129))

    def coverage(seeds):
        token_states = set()
        chain_states = set()
        for seed in seeds:
            _, flags = _topic_64_payloads_flags(seed, idx)
            intact = True
            for flag in flags:
                token_states.add(flag != 0)
                chain_states.add(intact and flag != 0)
                if flag == 0:
                    intact = False
        distinct = {
            tier for tier in range(4)
            if len({_oracle_topic_64(seed, idx, tier) for seed in seeds}) >= 2
        }
        return token_states, chain_states, distinct

    while True:
        tokens, chain, distinct = coverage(selected)
        if tokens == {False, True} and chain == {False, True} and distinct == set(range(4)):
            break
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: tuple(
                len(part) for part in reversed(coverage(selected + [seed]))
            ),
        )
        selected.append(best)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 8:
        raise ValueError("topic 64 witness selection did not produce eight seeds")
    tokens, chain, distinct = coverage(selected)
    if tokens != {False, True} or chain != {False, True} or distinct != set(range(4)):
        raise ValueError("topic 64 witnesses do not cover publication decisions")
    return tuple(selected)


# === complexity 0 : baseline single-handshake fold ==========================

def _level0(idx, fn):
    n = 5 + (idx % 4)          # 5..8 message slots
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 11             # 0..10
    mod = 40 + (idx % 30)      # 40..69

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_64(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stdatomic.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "/* Single-threaded replay of a release/acquire handshake on slot i:\n"
        "   relaxed-store the data, release-store the flag, then acquire-load the\n"
        "   flag. The acquire reads the release-store value, so synchronization\n"
        "   holds regardless of its bits (ISO C11 5.1.2.4). Application policy\n"
        "   accepts a non-zero publication token; zero means dropped. */\n"
        "static int handshake_%d(int data, int flag) {\n" % idx +
        "    atomic_int slot_data = 0;\n"
        "    atomic_int slot_flag = 0;\n"
        "    atomic_store_explicit(&slot_data, data, memory_order_relaxed);\n"
        "    atomic_store_explicit(&slot_flag, flag, memory_order_release);\n"
        "    int seen = atomic_load_explicit(&slot_flag, memory_order_acquire);\n"
        "    if (seen != 0) {\n"
        "        return atomic_load_explicit(&slot_data, memory_order_relaxed);\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    int n = %d;\n" % n +
        "    int acc = 0;\n"
        "    int data = s + %d;\n" % add +
        "    data = reduce_%d(data);\n" % idx +
        "    int flag = s + 1;\n"
        "    flag = reduce_%d(flag);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        int got = handshake_%d(data, flag);\n" % idx +
        "        acc += got;\n"
        "        acc = reduce_%d(acc);\n" % idx +
        "        data += %d;\n" % mul +
        "        data = reduce_%d(data);\n" % idx +
        "        flag += 3;\n"
        "        flag = reduce_%d(flag);\n" % idx +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d replays a C11 release/acquire handshake over %d message slots in a single thread. For each "
        "slot the producer relaxed-stores the data then release-stores the flag, and the consumer "
        "acquire-loads the flag; per ISO C11 5.1.2.4 and 7.17.3 a release store that is read by an acquire "
        "load synchronizes-with it, and combined with sequenced-before this yields a happens-before edge "
        "that makes the relaxed data store visible regardless of the token's numeric value. Application "
        "policy folds the payload only when the acquired publication token is non-zero; zero is a dropped "
        "sentinel, not an absent synchronization edge. The seed is reduced to s in [0, %d) on the first "
        "line and every payload, flag, and "
        "the accumulator are taken modulo %d (a compile-time constant < 1000), so per SEI CERT INT30-C/INT32-C "
        "no value or fold can overflow regardless of the forced input. Distinct seeds yield distinct folds, so "
        "the testbench discriminates against any constant-return stub." % (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) modelling a single-threaded C11 release/acquire handshake over %d "
        "message slots: for slot i the data is ((seed%%%d)+i*%d+%d)%%%d and the flag is "
        "((seed%%%d)+i*3+1)%%%d; replay relaxed-store data, release-store flag, acquire-load flag, and when "
        "the acquired publication token is non-zero fold the visible payload into a running sum "
        "modulo %d; return that sum." % (fn, n, mod, mul, add, mod, mod, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# === complexity 1 : pre-filter (classify published) then fold ===============

def _level1(idx, fn):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_64(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stdatomic.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    int n = %d;\n" % n +
        "    int pubp[%d];\n" % n +
        "    int published[%d];\n" % n +
        "    /* Stage 1: classify which slots actually publish a visible payload. */\n"
        "    int data = s + %d;\n" % add +
        "    data = reduce_%d(data);\n" % idx +
        "    int flag = s + 1;\n"
        "    flag = reduce_%d(flag);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        atomic_int slot_data = 0;\n"
        "        atomic_int slot_flag = 0;\n"
        "        atomic_store_explicit(&slot_data, data, memory_order_relaxed);\n"
        "        atomic_store_explicit(&slot_flag, flag, memory_order_release);\n"
        "        int seen = atomic_load_explicit(&slot_flag, memory_order_acquire);\n"
        "        int got = 0;\n"
        "        if (seen != 0) {\n"
        "            got = atomic_load_explicit(&slot_data, memory_order_relaxed);\n"
        "        }\n"
        "        pubp[i] = got;\n"
        "        published[i] = seen != 0 && got != 0;\n"
        "        data += %d;\n" % mul +
        "        data = reduce_%d(data);\n" % idx +
        "        flag += 3;\n"
        "        flag = reduce_%d(flag);\n" % idx +
        "    }\n"
        "    /* Stage 2: fold only the published slots, index-weighted, modulo %d. */\n" % mod +
        "    int acc = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        if (published[i]) {\n"
        "            int term = pubp[i] + i;\n"
        "            term = reduce_%d(term);\n" % idx +
        "            acc += term;\n"
        "            acc = reduce_%d(acc);\n" % idx +
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d runs a two-stage pipeline over %d C11 handshake slots. Stage 1 replays each slot's "
        "release/acquire handshake (relaxed data store, release flag store, acquire flag load) and "
        "classifies the slot as published iff the acquire observes a non-zero token AND the now-visible "
        "payload is non-zero. The acquire reads the release store and therefore synchronizes even for a "
        "zero token; this filter is application policy, not an edge-existence test. Stage 2 folds only the "
        "published slots, weighting each visible payload by its "
        "slot index, into a sum taken modulo %d. The seed is reduced to [0, %d) on the first line and every "
        "payload, flag, weighted term, and the accumulator is taken modulo %d (< 1000), so per SEI CERT "
        "INT30-C/INT32-C nothing overflows for any forced input. Distinct seeds yield distinct published "
        "sets and folds, so the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): over %d C11 handshake slots (slot i data=((seed%%%d)+i*%d+%d)%%%d, "
        "flag=((seed%%%d)+i*3+1)%%%d), first classify each slot as published iff its acquire sees a non-zero "
        "flag and a non-zero payload, then fold only the published slots' (payload+index) into a running sum "
        "modulo %d and return it." % (fn, n, mod, mul, add, mod, mod, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# === complexity 2 : causal-clock chain, two folded quantities ===============

def _level2(idx, fn):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_64(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stdatomic.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "struct hb_slot_%d {\n" % idx +
        "    int payload;\n"
        "    int clock;   /* happens-before clock value at this slot */\n"
        "};\n\n"
        "/* Replay slot i's handshake against a shared causal clock. The acquire\n"
        "   reads the release-store token, establishing happens-before (ISO C11\n"
        "   5.1.2.4); application policy advances the clock for non-zero tokens.\n"
        "   (visible payload, clock) into *rec.  Returns 1 iff the edge held. */\n"
        "static int handshake_%d(int data, int flag, atomic_int *clock,\n" % idx +
        "                        struct hb_slot_%d *rec) {\n" % idx +
        "    rec->payload = 0;\n"
        "    rec->clock = 0;\n"
        "    atomic_int slot_data = 0;\n"
        "    atomic_int slot_flag = 0;\n"
        "    atomic_store_explicit(&slot_data, data, memory_order_relaxed);\n"
        "    atomic_store_explicit(&slot_flag, flag, memory_order_release);\n"
        "    int seen = atomic_load_explicit(&slot_flag, memory_order_acquire);\n"
        "    if (seen != 0) {\n"
        "        int c = atomic_load_explicit(clock, memory_order_acquire);\n"
        "        ++c;\n"
        "        c = reduce_%d(c);\n" % idx +
        "        atomic_store_explicit(clock, c, memory_order_release);\n"
        "        rec->payload = atomic_load_explicit(&slot_data, memory_order_relaxed);\n"
        "        rec->clock = c;\n"
        "        return 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    int n = %d;\n" % n +
        "    atomic_int clock = 0;\n"
        "    int payload_acc = 0;\n"
        "    int clock_acc = 0;\n"
        "    int data = s + %d;\n" % add +
        "    data = reduce_%d(data);\n" % idx +
        "    int flag = s + 1;\n"
        "    flag = reduce_%d(flag);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        struct hb_slot_%d rec;\n" % idx +
        "        if (handshake_%d(data, flag, &clock, &rec)) {\n" % idx +
        "            payload_acc += rec.payload;\n"
        "            payload_acc = reduce_%d(payload_acc);\n" % idx +
        "            clock_acc += rec.clock;\n"
        "            clock_acc = reduce_%d(clock_acc);\n" % idx +
        "        }\n"
        "        data += %d;\n" % mul +
        "        data = reduce_%d(data);\n" % idx +
        "        flag += 3;\n"
        "        flag = reduce_%d(flag);\n" % idx +
        "    }\n"
        "    /* Fold BOTH the visible-payload sum and the happens-before clock sum. */\n"
        "    int result = payload_acc + clock_acc;\n"
        "    return reduce_%d(result);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d models a causal clock over %d C11 handshake slots. Every acquire reads its release-store token "
        "and therefore synchronizes per ISO C11 5.1.2.4; application policy advances the shared atomic clock "
        "for each non-zero publication token, recording (visible payload, clock) in a struct. This is not a "
        "formal C11 release sequence, which has stricter modification-sequence requirements. The "
        "routine folds TWO computed quantities -- the sum of visible payloads and the sum of the happens-before "
        "clock values -- and returns their combined sum. The seed is reduced to [0, %d) on the first line, the "
        "clock is kept modulo %d, and every accumulator is taken modulo %d (a compile-time constant < 1000), so "
        "per SEI CERT INT30-C/INT32-C no value, clock bump, or fold can overflow for any forced input. Distinct "
        "seeds advance the clock differently and visit different payloads, yielding distinct combined sums, so "
        "the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): over %d C11 handshake slots (data=((seed%%%d)+i*%d+%d)%%%d, "
        "flag=((seed%%%d)+i*3+1)%%%d), thread a shared causal clock through the handshakes -- each "
        "slot whose acquire sees a non-zero flag bumps the clock (mod %d) and records (payload, clock) -- then "
        "return the sum (mod %d) of the visible payloads plus the sum (mod %d) of the recorded clock values." %
        (fn, n, mod, mul, add, mod, mod, mod, mod, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# === complexity 3 : heap message queue + acquire-clock + recursion ==========

def _level3(idx, fn):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_64(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "#include <stdatomic.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "struct msg_%d {\n" % idx +
        "    int payload;\n"
        "    int visible;   /* 1 iff selected by the intact publication chain */\n"
        "    struct msg_%d *next;\n" % idx +
        "};\n\n"
        "/* Replay node's handshake; synchronization always holds because the\n"
        "   acquire reads this release. Zero is an application drop sentinel. */\n"
        "static int acquire_flag_%d(int data, int flag, int *out_data) {\n" % idx +
        "    atomic_int slot_data = 0;\n"
        "    atomic_int slot_flag = 0;\n"
        "    atomic_store_explicit(&slot_data, data, memory_order_relaxed);\n"
        "    atomic_store_explicit(&slot_flag, flag, memory_order_release);\n"
        "    int seen = atomic_load_explicit(&slot_flag, memory_order_acquire);\n"
        "    *out_data = atomic_load_explicit(&slot_data, memory_order_relaxed);\n"
        "    return seen;\n"
        "}\n\n"
        "/* Recursive traversal: sum payloads selected by the publication chain. */\n"
        "static int rec_sum_%d(const struct msg_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = rec_sum_%d(head->next);\n" % idx +
        "    if (head->visible) {\n"
        "        int result = head->payload + rest;\n"
        "        return reduce_%d(result);\n" % idx +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    int n = %d;\n" % n +
        "    struct msg_%d *nodes = malloc(sizeof(struct msg_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct msg_%d *head = NULL;\n" % idx +
        "    struct msg_%d *tail = NULL;\n" % idx +
        "    int clock = 0;        /* next intact application-chain position */\n"
        "    int data = s + %d;\n" % add +
        "    data = reduce_%d(data);\n" % idx +
        "    int flag = s + 1;\n"
        "    flag = reduce_%d(flag);\n" % idx +
        "    for (int i = 0; i < n; ++i) {\n"
        "        int got = 0;\n"
        "        int seen = acquire_flag_%d(data, flag, &got);\n" % idx +
        "        struct msg_%d *node = &nodes[i];\n" % idx +
        "        node->payload = got;\n"
        "        node->next = NULL;\n"
        "        if (seen != 0 && clock == i) {\n"
        "            /* application chain intact through every prior position */\n"
        "            node->visible = 1;\n"
        "            ++clock;\n"
        "        } else {\n"
        "            node->visible = 0;\n"
        "        }\n"
        "        if (head == NULL) { head = node; tail = node; }\n"
        "        else { tail->next = node; tail = node; }\n"
        "        data += %d;\n" % mul +
        "        data = reduce_%d(data);\n" % idx +
        "        flag += 3;\n"
        "        flag = reduce_%d(flag);\n" % idx +
        "    }\n"
        "    int result = rec_sum_%d(head);\n" % idx +
        "    free(nodes);\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds one exact arena holding %d linked C11 handshake nodes and propagates an application "
        "causal clock node by node. Every acquire reads its release-store token and thus synchronizes per "
        "ISO C11 5.1.2.4/7.17.3, including for a zero token. A node is selected iff its token is non-zero "
        "and every earlier position also published; the first zero sentinel therefore breaks the application "
        "chain for all later nodes without falsely denying the underlying happens-before edge. A recursive "
        "traversal then sums the payloads of the selected nodes "
        "modulo %d. The seed is reduced to [0, %d) on the first line; the clock and the recursive sum are kept "
        "modulo %d (< 1000), so per SEI CERT INT30-C/INT32-C nothing overflows for any forced input. The "
        "node arena is freed on success and allocation failure returns immediately per SEI CERT MEM31-C. "
        "Distinct seeds yield distinct selected chains "
        "and thus distinct sums, so the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a heap linked list of %d C11 handshake nodes (node i "
        "data=((seed%%%d)+i*%d+%d)%%%d, flag=((seed%%%d)+i*3+1)%%%d), replay each handshake propagating an "
        "application causal clock so a node is selected iff its token is non-zero and every earlier token "
        "was non-zero, then recursively sum (mod %d) the payloads of the selected nodes; free the exact "
        "node arena before returning." % (fn, n, mod, mul, add, mod, mod, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, code, reasoning, instruction):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 64 oracle seeds do not discriminate")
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


def gen_topic_64_tests(idx, complexity=0):
    """Spec-derived signed witnesses spanning publication-chain decisions."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_64(seed, idx, complexity),
            discriminates_because=f"happens-before-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_64.gen_tests = gen_topic_64_tests


def gen_topic_64_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for happens-before publication policy."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_64(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_64(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
                "missing_input_validation": lambda code: (
                    _remove_topic_64_input_normalization(
                        code, 40 + idx % 30)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_64_unvalidated(seed, idx, complexity)),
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


family_topic_64.gen_negatives = gen_topic_64_negatives
