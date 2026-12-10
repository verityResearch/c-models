"""Family: Systems & POSIX -- Signal Handling, complexity-tiered.

Four structurally DISTINCT skeletons (not just different constants). Every tier
drives the ISO C11 <signal.h> machinery (signal/raise/sig_atomic_t) as the
on-topic core, then folds the synchronously-observed handler counts through a
progressively richer data pipeline to produce a discriminating scalar.

  complexity 0 -- baseline: install a SIGTERM handler that bumps a volatile
                  sig_atomic_t counter, raise the signal a seed-derived bounded
                  number of times, then bucket each handler tick into a small
                  fixed array by (tick % buckets) and return the largest bucket.
  complexity 1 -- + a pre/post stage: same raise loop, but a SECOND filter pass
                  keeps only buckets whose count passes a predicate (odd count),
                  and a transform stage sums (count + bucket-index) of the kept
                  buckets. Adds a helper + an extra traversal.
  complexity 2 -- a richer structure + a second computed quantity: record each
                  bucket as a {count, weight} struct, fold a weighted score AND a
                  parity tally, then combine the two computed quantities modularly
                  into the result.
  complexity 3 -- heap + singly-linked list + recursion: push each handler tick
                  into one exact linked-list arena (newest first), traverse once to
                  derive an integer-mean threshold, then recursively sum the ticks
                  at or below that threshold modulo a small base; free every node.

Every level: self-complete POSIX C11 (bare <angle-bracket> includes, own helpers),
entry fn f_{idx}(int seed) returning a scalar int, discriminates (>=4 asserts,
>=2 distinct expected from a Python oracle that EXACTLY mirrors the C),
F6-overflow-safe (the seed is mapped to a bounded count in [0, raises_cap] with
raises_cap < 64 before any work, every bucket/tick/score is reduced modulo a
small base < 1000, no two-param multiply of unbounded values, no unbounded
accumulation), and every malloc is paired with free on every path (no ASan
leak). Handlers touch only a volatile sig_atomic_t (SEI CERT SIG30-C/SIG31-C).
"""

from functools import lru_cache


def family_topic_54(idx, complexity=0):
    """Return a verified strict-C quadruplet for the signal-handling family.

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


# --------------------------------------------------------------------------- #
# Shared parameterization + oracle building blocks (mirror the C exactly).    #
# --------------------------------------------------------------------------- #

def _params(idx):
    """Deterministic-in-idx constants. raises_cap < 64 bounds the raise loop so
    the synchronously-observed handler count can never overflow; buckets/base are
    small moduli so every accumulator stays well inside int range."""
    raises_cap = 12 + (idx % 24)       # 12..35 handler ticks max
    buckets = 3 + (idx % 4)            # 3..6 buckets
    step = 1 + (idx % 5)               # 1..5 stride applied per tick
    add = idx % 7                      # 0..6 offset
    base = 50 + (idx % 30)             # 50..79 final modulus
    return raises_cap, buckets, step, add, base


def _raise_count(seed, raises_cap):
    """How many times the C raises the signal: seed mapped to [0, raises_cap].
    Floored modulo so the Python oracle matches C's truncated `%` for ANY seed
    sign (identical to `seed % m` for the positive seeds the bench uses)."""
    m = raises_cap + 1
    return ((seed % m) + m) % m


def _ticks(seed, raises_cap, step, add):
    """The per-tick bucket index sequence the C produces. Tick t (1-based, as the
    handler increments BEFORE recording) lands in bucket ((t*step + add) % B) at
    the call site; here we just return the raw tick values 1..count."""
    count = _raise_count(seed, raises_cap)
    return [t for t in range(1, count + 1)]


def _oracle_topic_54(seed, idx, complexity=0):
    """Mirror every signal-count post-processing tier exactly."""
    tier = max(0, min(int(complexity), 3))
    raises_cap, buckets, step, add, base = _params(idx)
    ticks = _ticks(seed, raises_cap, step, add)
    if tier < 3:
        counts = [0] * buckets
        for tick in ticks:
            counts[(tick * step + add) % buckets] += 1
        if tier == 0:
            return max(counts)
        if tier == 1:
            return sum(
                count + index for index, count in enumerate(counts)
                if count % 2 != 0
            )
        score = sum(
            count * (index + 1) % base
            for index, count in enumerate(counts)
        ) % base
        parity = sum(count % 2 == 0 for count in counts)
        return (score + parity * 7) % base

    values = [(tick * step + add) % base for tick in ticks]
    if not values:
        return 0
    mean = sum(values) // len(values)
    return sum(value for value in values if value <= mean) % base


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_54(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_54(seed, idx, tier)
                != _oracle_topic_54(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_54(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 54 cannot find eight signed seeds")


# --------------------------------------------------------------------------- #
# Shared C snippet: the signal handler + the seed-bounded raise loop.          #
# Produces `int count` = number of handler invocations (== _raise_count).      #
# --------------------------------------------------------------------------- #

def _emit_handler(idx):
    return (
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <signal.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "static volatile sig_atomic_t g_count_%d = 0;\n\n" % idx +
        "/* Signal-safe handler: touches only a volatile sig_atomic_t. */\n"
        "static void handler_%d(int sig) {\n" % idx +
        "    (void)sig;\n"
        "    g_count_%d = (sig_atomic_t)(g_count_%d + 1);\n" % (idx, idx) +
        "}\n\n"
    )


def _emit_raise_loop(idx, raises_cap):
    """Emit the body that maps seed -> bounded raise count and runs the raise loop.
    Leaves `int count` holding the synchronously-observed handler-invocation count
    (-1 on install, delivery, or restoration failure, propagated by caller)."""
    return (
        "    int raises = ((seed %% %d) + %d) %% %d;\n" % (raises_cap + 1, raises_cap + 1, raises_cap + 1) +
        "    g_count_%d = 0;\n" % idx +
        "    struct sigaction action;\n"
        "    struct sigaction previous;\n"
        "    action.sa_handler = handler_%d;\n" % idx +
        "    if (sigemptyset(&action.sa_mask) != 0) return -1;\n"
        "    action.sa_flags = 0;\n"
        "    if (sigaction(SIGTERM, &action, &previous) != 0) return -1;\n"
        "    for (int i = 0; i < raises; ++i) {\n"
        "        if (raise(SIGTERM) != 0) {\n"
        "            (void)sigaction(SIGTERM, &previous, NULL);\n"
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    if (sigaction(SIGTERM, &previous, NULL) != 0) return -1;\n"
        "    int count = (int)g_count_%d;\n" % idx
    )


# --------------------------------------------------------------------------- #
# Level 0 -- bucket the handler ticks, return the largest bucket count.        #
# --------------------------------------------------------------------------- #

def _level0(idx, fn):
    raises_cap, buckets, step, add, base = _params(idx)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_54(seed, idx, 0) for seed in seeds]

    code = (
        _emit_handler(idx) +
        "/* Bucket each handler tick by (tick*step+add) %% buckets; return the\n"
        "   largest bucket count. */\n"
        "int %s(int seed) {\n" % fn +
        _emit_raise_loop(idx, raises_cap) +
        "    int counts[%d];\n" % buckets +
        "    for (int j = 0; j < %d; ++j) counts[j] = 0;\n" % buckets +
        "    for (int t = 1; t <= count; ++t) {\n"
        "        counts[(t * %d + %d) %% %d] += 1;\n" % (step, add, buckets) +
        "    }\n"
        "    int best = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % buckets +
        "        if (counts[j] > best) best = counts[j];\n"
        "    }\n"
        "    return best;\n"
        "}\n"
    )

    reasoning = (
        "f_%d installs a persistent SIGTERM handler with POSIX sigaction(); the handler increments a "
        "volatile sig_atomic_t and does nothing else (SEI CERT SIG30-C/SIG31-C). The seed is "
        "mapped to a bounded raise count in [0, %d] before any work, and raise() (C11 7.14.2.1) delivers "
        "SIGTERM synchronously so in this single-threaded program the observed count equals that bounded "
        "value exactly. Each of the at most %d ticks is bucketed by (tick*%d+%d) %% %d into a fixed array; "
        "because the tick count is < 64 and each bucket counter is bounded by it, no counter can overflow "
        "(SEI CERT INT30-C/INT32-C). The function returns the largest bucket count; distinct seeds yield "
        "distinct tick counts and thus distinct maxima, so the testbench discriminates against any "
        "constant-return stub." % (idx, raises_cap, raises_cap, step, add, buckets)
    )
    instruction = (
        "Implement int %s(int seed): install a SIGTERM handler that counts invocations via a volatile "
        "sig_atomic_t, raise SIGTERM ((seed%%%d)) times, bucket each handler tick by (tick*%d+%d)%%%d, and "
        "return the largest bucket count." % (fn, raises_cap + 1, step, add, buckets)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Systems & POSIX: Signal Handling")


# --------------------------------------------------------------------------- #
# Level 1 -- + filter (odd-count buckets) -> transform (sum count+index).      #
# --------------------------------------------------------------------------- #

def _level1(idx, fn):
    raises_cap, buckets, step, add, base = _params(idx)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_54(seed, idx, 1) for seed in seeds]

    code = (
        _emit_handler(idx) +
        "/* Keep only buckets with an ODD count, then sum (count + index) of those. */\n"
        "static int keep_bucket_%d(int c) {\n" % idx +
        "    return c %% 2 != 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_raise_loop(idx, raises_cap) +
        "    int counts[%d];\n" % buckets +
        "    for (int j = 0; j < %d; ++j) counts[j] = 0;\n" % buckets +
        "    for (int t = 1; t <= count; ++t) {\n"
        "        counts[(t * %d + %d) %% %d] += 1;\n" % (step, add, buckets) +
        "    }\n"
        "    /* Filter -> transform pipeline over the bucket counts. */\n"
        "    int total = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % buckets +
        "        if (keep_bucket_%d(counts[j])) total += counts[j] + j;\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d installs a persistent SIGTERM handler with sigaction() that increments only a volatile "
        "sig_atomic_t (SEI CERT SIG30-C/SIG31-C). The seed is mapped "
        "to a bounded raise count in [0, %d] before any work and raise() delivers synchronously (C11 7.14.2.1), "
        "so the observed count equals that bounded value exactly. The at most %d ticks are bucketed into a "
        "fixed array, then a two-stage pipeline runs: a filter keeps only buckets whose count is odd, and a "
        "transform sums (count + index) of the kept buckets. Every count is bounded by the < 64 tick total and "
        "the small bucket index, so no sum can overflow (SEI CERT INT30-C/INT32-C). Distinct seeds yield "
        "distinct bucket parities and totals, so the testbench discriminates against any constant-return "
        "stub." % (idx, raises_cap, raises_cap)
    )
    instruction = (
        "Implement int %s(int seed): install a counting SIGTERM handler, raise SIGTERM ((seed%%%d)) times, "
        "bucket each tick by (tick*%d+%d)%%%d, keep only buckets with an odd count, and return the sum of "
        "(count + bucket-index) over the kept buckets." % (fn, raises_cap + 1, step, add, buckets)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Systems & POSIX: Signal Handling")


# --------------------------------------------------------------------------- #
# Level 2 -- {count, weight} struct + two computed quantities combined.        #
# --------------------------------------------------------------------------- #

def _level2(idx, fn):
    raises_cap, buckets, step, add, base = _params(idx)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_54(seed, idx, 2) for seed in seeds]

    code = (
        _emit_handler(idx) +
        "struct Bucket_%d {\n" % idx +
        "    int count;\n"
        "    int weight;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_raise_loop(idx, raises_cap) +
        "    struct Bucket_%d bk[%d];\n" % (idx, buckets) +
        "    for (int j = 0; j < %d; ++j) { bk[j].count = 0; bk[j].weight = 0; }\n" % buckets +
        "    for (int t = 1; t <= count; ++t) {\n"
        "        bk[(t * %d + %d) %% %d].count += 1;\n" % (step, add, buckets) +
        "    }\n"
        "    /* Two computed quantities: a modular weighted score and an even-count tally. */\n"
        "    int score = 0;\n"
        "    int parity = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % buckets +
        "        bk[j].weight = (bk[j].count * (j + 1)) %% %d;\n" % base +
        "        score = (score + bk[j].weight) %% %d;\n" % base +
        "        if (bk[j].count %% 2 == 0) parity += 1;\n"
        "    }\n"
        "    return (score + parity * 7) %% %d;\n" % base +
        "}\n"
    )

    reasoning = (
        "f_%d installs a persistent SIGTERM handler with sigaction(), touching only a volatile sig_atomic_t "
        "(SEI CERT SIG30-C/SIG31-C), and raises SIGTERM a seed-bounded number of times in "
        "[0, %d]; raise() delivers synchronously (C11 7.14.2.1) so the observed count is exact. The at most %d "
        "ticks fill a `struct Bucket {count, weight}` array, then TWO quantities are computed in one pass: a "
        "weighted score, where each bucket weight = (count*(index+1)) %% %d stays in [0, %d) so the running "
        "score never overflows, and a parity tally counting buckets with an even count (bounded by the bucket "
        "count). The result folds both quantities as (score + parity*7) %% %d, every factor small and bounded "
        "(SEI CERT INT30-C/INT32-C). Distinct seeds yield distinct scores and parities, so the testbench "
        "discriminates against any constant-return stub." % (idx, raises_cap, raises_cap, base, base, base)
    )
    instruction = (
        "Implement int %s(int seed): install a counting SIGTERM handler, raise SIGTERM ((seed%%%d)) times, "
        "bucket each tick into a {count,weight} struct array, compute a modular weighted score (weight = "
        "count*(index+1) mod %d) and an even-count tally, and return (score + tally*7) mod %d." %
        (fn, raises_cap + 1, base, base)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Systems & POSIX: Signal Handling")


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list of ticks + mean threshold + recursive sum.       #
# --------------------------------------------------------------------------- #

def _level3(idx, fn):
    raises_cap, buckets, step, add, base = _params(idx)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_54(seed, idx, 3) for seed in seeds]

    code = (
        _emit_handler(idx) +
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Integer mean of the list values (0 for an empty list). */\n"
        "static int mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int n = 0;\n"
        "    for (const struct Node_%d *c = head; c != NULL; c = c->next) { sum += c->value; ++n; }\n" % idx +
        "    if (n == 0) return 0;\n"
        "    return sum / n;\n"
        "}\n\n"
        "/* Recursive sum (mod base) of nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return (head->value + rest) %% %d;\n" % base +
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_raise_loop(idx, raises_cap) +
        "    if (count <= 0) return 0;\n"
        "    struct Node_%d *nodes = malloc((size_t)count * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    /* Link one exact node arena newest-first. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (int t = 1; t <= count; ++t) {\n"
        "        int value = (t * %d + %d) %% %d;\n" % (step, add, base) +
        "        nodes[t - 1].value = value;\n"
        "        nodes[t - 1].next = head;\n"
        "        head = &nodes[t - 1];\n"
        "    }\n"
        "    int thresh = mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d installs a persistent SIGTERM handler with sigaction() that updates only a volatile "
        "sig_atomic_t (SEI CERT SIG30-C/SIG31-C) and raises SIGTERM a seed-bounded number of times in "
        "[0, %d]; raise() delivers synchronously (C11 7.14.2.1) so the observed count is exact. Each of the at "
        "most %d ticks contributes value (tick*%d+%d) %% %d, kept in [0, %d), and is linked in one exact "
        "node arena (newest first). One traversal totals the values to derive an integer-mean threshold "
        "(the total is bounded by 64 values each < %d, so it cannot overflow, SEI CERT INT30-C/INT32-C), then a "
        "recursive traversal sums modulo %d the nodes at or below that threshold. The arena is freed on the "
        "owning path; OOM returns before ownership (SEI CERT MEM31-C). Distinct seeds yield distinct "
        "lists, thresholds and sums, so the testbench discriminates against any constant-return "
        "stub." % (idx, raises_cap, raises_cap, step, add, base, base, base, base)
    )
    instruction = (
        "Implement int %s(int seed): install a counting SIGTERM handler, raise SIGTERM ((seed%%%d)) times, "
        "push each tick's value (tick*%d+%d)%%%d onto a singly-linked list, compute the integer mean of the "
        "values, and return (modulo %d) the sum of all node values at or below that mean." %
        (fn, raises_cap + 1, step, add, base, base)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Systems & POSIX: Signal Handling")


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #

def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 54 oracle seeds do not discriminate")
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
        "topic": topic,
    }


def gen_topic_54_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every signal-processing tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_54(seed, idx, complexity),
            discriminates_because=f"signal-count-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_54.gen_tests = gen_topic_54_tests


def gen_topic_54_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for signal-count computations."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_54(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_54(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_54.gen_negatives = gen_topic_54_negatives
