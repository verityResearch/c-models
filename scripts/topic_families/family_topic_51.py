"""Family: Memory Management: Buffer Overflow Prevention -- COMPLEXITY-TIERED.

Four structurally DISTINCT skeletons (complexity 0..3, clamped internally). Each
level is on-topic for buffer-overflow PREVENTION: every write into a buffer is
guarded by an explicit capacity bound derived from the destination, never from an
untrusted length. The entry point is f_{idx}(int seed) returning a scalar int.

  Level 0 -- bounded fill + capacity-guarded safe-copy: synthesize a bounded byte
    sequence from the seed into a source buffer, safe-copy it into a SMALLER fixed
    destination through a helper whose loop bound is `cap - 1` (the load-bearing
    overflow guard), then fold the destination bytes into a modular checksum.
    One static helper + the entry point; single forward pass.

  Level 1 -- + a bounded-append FILTER stage: after the safe-copy, run a SECOND
    pass that appends only bytes passing a predicate into a separate capped buffer
    via a bounds-checked append helper (refuses to write when full), then folds the
    filtered buffer. Adds a second helper and a filter->fold shape absent at L0.

  Level 2 -- struct slot-table + a SECOND computed quantity: store a bounded
    byte prefix into a `struct Slot {int value; int tag;}` table guarded by a
    slot count < capacity check, compute BOTH a tagged-byte checksum and a max-run-length
    statistic, and fold the two together modularly. A record type and a second
    derived quantity -- a different control-flow shape.

  Level 3 -- HEAP dynamic buffer with safe grow + two passes + free-on-every-path:
    malloc a small dynamic buffer and safe-append bytes, doubling capacity (via a
    realloc-style grow with overflow-checked size) only when the guard says it is
    full, then traverse twice (sum, then sum the bytes <= the integer mean). Every
    allocation is freed on every return path (including the OOM path).

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), scalar return from f_{idx}(int seed), discriminating (>=3 asserts, >=2
distinct expected values from a Python oracle that EXACTLY mirrors the C, floored
modulo on both sides), F6-overflow-safe (all bytes bounded in [0, mod) with
mod < 256, fixed small counts, accumulators kept modular so no intermediate can
overflow), and every malloc paired with free on every path (no ASan leak).
"""

from functools import lru_cache


def _params(idx):
    """Return shared deterministic parameters for every topic-51 tier."""
    mod = 32 + idx % 90
    return {
        "n": 10 + idx % 6,
        "cap": 6 + idx % 4,
        "fcap": 2 + idx % 2,
        "slots": 7 + idx % 4,
        "n_heap": 12 + idx % 6,
        "init_cap": 2 + idx % 3,
        "mul": 1 + idx % 7,
        "add": idx % 11,
        "mod": mod,
        "thr": idx % (mod // 2) + 1,
    }


def _values(seed, idx, count):
    p = _params(idx)
    reduced = ((seed % p["mod"]) + p["mod"]) % p["mod"]
    return [
        (reduced + i * p["mul"] + p["add"]) % p["mod"]
        for i in range(count)
    ]


def _oracle_topic_51(seed, idx, complexity=0):
    """Mirror all four buffer-capacity computations exactly."""
    tier = max(0, min(int(complexity), 3))
    p = _params(idx)
    if tier == 3:
        values = _values(seed, idx, p["n_heap"])
        mean = sum(values) // len(values)
        return sum(value for value in values if value <= mean) % p["mod"]

    values = _values(seed, idx, p["n"])
    if tier == 0:
        copied = values[:p["cap"] - 1]
        return sum(value * (i + 1) for i, value in enumerate(copied)) % p["mod"]
    if tier == 1:
        copied = values[:p["cap"] - 1]
        kept = [value for value in copied if value >= p["thr"]][:p["fcap"]]
        return sum(value + i for i, value in enumerate(kept)) % p["mod"]

    table = values[:p["slots"]]
    tags = [value >= p["thr"] for value in table]
    checksum = sum(value for value, tag in zip(table, tags) if tag) % p["mod"]
    best = run = 0
    for tag in tags:
        run = run + 1 if tag else 0
        best = max(best, run)
    return (checksum + best * 7) % p["mod"]


def _tier1_refusal_exercised(seed, idx):
    p = _params(idx)
    copied = _values(seed, idx, p["n"])[:p["cap"] - 1]
    return sum(value >= p["thr"] for value in copied) > p["fcap"]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed seeds that discriminate every tier and fill tier 1."""
    p = _params(idx)
    selected = [-2147483648, 2147483647]
    candidates = list(range(-p["mod"], p["mod"] + 1))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_51(seed, idx, tier) for seed in selected}) < 2
    }
    need_refusal = not any(_tier1_refusal_exercised(seed, idx) for seed in selected)
    while unresolved or need_refusal:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: (
                sum(
                    _oracle_topic_51(seed, idx, tier)
                    != _oracle_topic_51(selected[0], idx, tier)
                    for tier in unresolved
                ) + (2 if need_refusal and _tier1_refusal_exercised(seed, idx) else 0),
                -abs(seed),
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_51(seed, idx, tier) for seed in selected}) < 2
        }
        need_refusal = not any(_tier1_refusal_exercised(seed, idx) for seed in selected)
        if len(selected) > 8:
            raise ValueError("topic 51 cannot find eight complete witnesses")
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 51 cannot find eight signed seeds")


def family_topic_51(idx, complexity=0):
    """Return a verified strict-C quadruplet for the buffer-overflow-prevention family.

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


_TOPIC = "Memory Management: Buffer Overflow Prevention"


# === complexity 0 : bounded fill + capacity-guarded safe-copy ===============

def _level0(idx, fn):
    p = _params(idx)
    n_src, cap = p["n"], p["cap"]
    mul, add, mod = p["mul"], p["add"], p["mod"]
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_51(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Safe-copy at most cap-1 bytes from src[0..n) into dst; the loop bound\n"
        "   `copied < cap - 1` is the load-bearing buffer-overflow guard. Returns\n"
        "   the number of bytes actually copied. */\n"
        "static size_t safe_copy_%d(const int *src, size_t n, int *dst, size_t cap) {\n" % idx +
        "    size_t copied = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (cap == 0 || copied >= cap - 1) break;\n"
        "        dst[copied] = src[i];\n"
        "        ++copied;\n"
        "    }\n"
        "    return copied;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int src[%d];\n" % n_src +
        "    int dst[%d];\n" % cap +
        "    size_t n_src = %d;\n" % n_src +
        "    size_t cap = %d;\n" % cap +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t i = 0; i < n_src; ++i) {\n"
        "        src[i] = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
        "    size_t copied = safe_copy_%d(src, n_src, dst, cap);\n" % idx +
        "    int chk = 0;\n"
        "    for (size_t i = 0; i < copied; ++i) {\n"
        "        chk = (chk + dst[i] * (int)(i + 1)) %% %d;\n" % mod +
        "    }\n"
        "    return chk;\n"
        "}\n"
    )

    reasoning = (
        "f_%d synthesizes %d source bytes from the seed, each bounded in [0, %d) by a modular map "
        "(so per SEI CERT INT30-C/INT32-C no value overflows), then safe-copies them into a SMALLER "
        "fixed destination of capacity %d. Buffer-overflow prevention (SEI CERT ARR30-C, ISO C11 "
        "6.5.6 array-subscript constraints) is enforced by the helper's loop guard `copied < cap - 1`: "
        "the destination index is provably in [0, cap-2], so no write can pass the end of dst even when "
        "the source is longer than the destination. The folded checksum is kept modulo %d so each "
        "intermediate stays in [0, %d) and the multiply byte*(i+1) (both factors < %d * 16) cannot "
        "overflow a 32-bit int. Distinct seeds yield distinct checksums, so the testbench discriminates "
        "against any constant-return stub." % (idx, n_src, mod, cap, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): synthesize %d bytes ((seed%%%d)+i*%d+%d)%%%d, safe-copy them into "
        "a destination of capacity %d (writing at most cap-1 bytes, never overflowing), and return the "
        "weighted checksum (sum of dst[i]*(i+1)) modulo %d of the copied bytes." %
        (fn, n_src, mod, mul, add, mod, cap, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# === complexity 1 : safe-copy + bounded-append FILTER stage =================

def _level1(idx, fn):
    p = _params(idx)
    n_src, cap, fcap = p["n"], p["cap"], p["fcap"]
    mul, add, mod, thr = p["mul"], p["add"], p["mod"], p["thr"]
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_51(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Safe-copy at most cap-1 bytes; loop guard `copied < cap-1` prevents overflow. */\n"
        "static size_t safe_copy_%d(const int *src, size_t n, int *dst, size_t cap) {\n" % idx +
        "    size_t copied = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (cap == 0 || copied >= cap - 1) break;\n"
        "        dst[copied] = src[i];\n"
        "        ++copied;\n"
        "    }\n"
        "    return copied;\n"
        "}\n\n"
        "/* Bounds-checked append: write v at *len iff there is room; refuse when full.\n"
        "   Returns 1 if appended, 0 if the buffer was full (no overflow either way). */\n"
        "static int try_append_%d(int *buf, size_t *len, size_t cap, int v) {\n" % idx +
        "    if (*len >= cap) return 0;\n"
        "    buf[*len] = v;\n"
        "    ++(*len);\n"
        "    return 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int src[%d];\n" % n_src +
        "    int dst[%d];\n" % cap +
        "    int kept[%d];\n" % fcap +
        "    size_t n_src = %d;\n" % n_src +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t i = 0; i < n_src; ++i) {\n"
        "        src[i] = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
        "    size_t copied = safe_copy_%d(src, n_src, dst, %d);\n" % (idx, cap) +
        "    /* Filter stage: bounded-append bytes >= threshold into a capped buffer. */\n"
        "    size_t klen = 0;\n"
        "    for (size_t i = 0; i < copied; ++i) {\n"
        "        if (dst[i] >= %d) {\n" % thr +
        "            try_append_%d(kept, &klen, %d, dst[i]);\n" % (idx, fcap) +
        "        }\n"
        "    }\n"
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < klen; ++i) {\n"
        "        acc = (acc + kept[i] + (int)i) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d synthesizes %d seed-derived bytes (each in [0, %d), so per SEI CERT INT30-C/INT32-C no "
        "value overflows) and runs a two-stage buffer pipeline. Stage 1 safe-copies into a destination "
        "of capacity %d behind the guard `copied < cap-1` (SEI CERT ARR30-C; the destination index is "
        "provably in [0, cap-2]). Stage 2 is a bounded-append FILTER: try_append refuses to write once "
        "the separate capped buffer (capacity %d) is full (`*len >= cap` -> return 0), so even an "
        "all-passing input cannot overflow it -- this is the explicit bounds check that prevents the "
        "overflow before it happens. The fold is kept modulo %d so every accumulator stays in [0, %d). "
        "Distinct seeds yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, n_src, mod, cap, fcap, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): synthesize %d bytes ((seed%%%d)+i*%d+%d)%%%d, safe-copy them into a "
        "buffer of capacity %d, then bounded-append only the bytes >= %d into a second buffer of capacity "
        "%d (refusing to write when full), and return the sum of (kept[i]+i) modulo %d." %
        (fn, n_src, mod, mul, add, mod, cap, thr, fcap, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# === complexity 2 : struct slot-table + a second computed quantity ==========

def _level2(idx, fn):
    p = _params(idx)
    n_src, slots = p["n"], p["slots"]
    mul, add, mod, thr = p["mul"], p["add"], p["mod"], p["thr"]
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_51(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "struct Slot_%d {\n" % idx +
        "    int value;\n"
        "    int tag;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    int src[%d];\n" % n_src +
        "    struct Slot_%d table[%d];\n" % (idx, slots) +
        "    size_t n_src = %d;\n" % n_src +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t i = 0; i < n_src; ++i) {\n"
        "        src[i] = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
        "    /* Fill the slot table guarded by `used < slots` -- the overflow guard\n"
        "       that keeps every table write in [0, slots-1]. */\n"
        "    size_t used = 0;\n"
        "    for (size_t i = 0; i < n_src; ++i) {\n"
        "        if (used >= %d) break;\n" % slots +
        "        table[used].value = src[i];\n"
        "        table[used].tag = (src[i] >= %d) ? 1 : 0;\n" % thr +
        "        ++used;\n"
        "    }\n"
        "    /* Quantity 1: checksum of the tagged (tag==1) values, modular. */\n"
        "    int chk = 0;\n"
        "    for (size_t i = 0; i < used; ++i) {\n"
        "        if (table[i].tag == 1) chk = (chk + table[i].value) %% %d;\n" % mod +
        "    }\n"
        "    /* Quantity 2: longest run of consecutive tagged slots. */\n"
        "    int best = 0;\n"
        "    int run = 0;\n"
        "    for (size_t i = 0; i < used; ++i) {\n"
        "        if (table[i].tag == 1) {\n"
        "            ++run;\n"
        "            if (run > best) best = run;\n"
        "        } else {\n"
        "            run = 0;\n"
        "        }\n"
        "    }\n"
        "    /* Fold the two quantities together modularly. */\n"
        "    return (chk + best * 7) %% %d;\n" % mod +
        "}\n"
    )

    reasoning = (
        "f_%d synthesizes %d seed-derived bytes (each in [0, %d), so per SEI CERT INT30-C/INT32-C no "
        "value overflows) and stores a capacity-bounded prefix, with a per-slot tag, into a `struct "
        "Slot` table. "
        "Buffer-overflow prevention follows SEI CERT ARR30-C / ISO C11 6.5.6: the fill loop breaks once "
        "`used >= slots` (capacity %d), so every `table[used]` write is provably in [0, slots-1] even "
        "though the source is longer. Two quantities are then derived: a modular checksum of the tagged "
        "values, and the longest run of consecutive tagged slots (bounded by slots). They are folded as "
        "(chk + best*7) %% %d; best <= %d so best*7 < %d and the final modulo keeps the result in "
        "[0, %d) -- no intermediate overflows. Distinct seeds yield distinct folded results, so the "
        "testbench discriminates against any constant-return stub." % (idx, n_src, mod, slots, mod, slots, slots * 7 + 1, mod)
    )
    instruction = (
        "Implement int %s(int seed): synthesize %d bytes ((seed%%%d)+i*%d+%d)%%%d, store up to %d of them "
        "(with a tag = byte>=%d) into a struct slot table without overflowing it, then return "
        "(checksum-of-tagged-values + 7*longest-run-of-tagged-slots) modulo %d." %
        (fn, n_src, mod, mul, add, mod, slots, thr, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# === complexity 3 : HEAP dynamic buffer + safe grow + two passes ============

def _level3(idx, fn):
    p = _params(idx)
    n_src, init_cap = p["n_heap"], p["init_cap"]
    mul, add, mod = p["mul"], p["add"], p["mod"]
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_51(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Safe-append v into a heap buffer, growing (doubling) BEFORE the write\n"
        "   when full. The grow size is overflow-checked (SEI CERT MEM35-C-style):\n"
        "   refuses if the new capacity would overflow size_t. Returns 1 on success,\n"
        "   0 on allocation failure (caller cleans up). No write is ever out of bounds\n"
        "   because growth happens before len reaches cap. */\n"
        "static int safe_push_%d(int **buf, size_t *len, size_t *cap, int v) {\n" % idx +
        "    if (*len == *cap) {\n"
        "        size_t newcap = (*cap == 0) ? 1 : *cap * 2;\n"
        "        if (*cap != 0 && newcap / 2 != *cap) return 0;        /* size_t overflow guard */\n"
        "        if (newcap > (size_t)-1 / sizeof(int)) return 0;      /* byte-size overflow guard */\n"
        "        int *grown = realloc(*buf, newcap * sizeof(int));\n"
        "        if (grown == NULL) return 0;\n"
        "        *buf = grown;\n"
        "        *cap = newcap;\n"
        "    }\n"
        "    (*buf)[*len] = v;\n"
        "    ++(*len);\n"
        "    return 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n_src = %d;\n" % n_src +
        "    size_t cap = %d;\n" % init_cap +
        "    size_t len = 0;\n"
        "    int *buf = malloc(cap * sizeof(int));\n"
        "    if (buf == NULL) return -1;\n"
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t i = 0; i < n_src; ++i) {\n"
        "        int v = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        if (!safe_push_%d(&buf, &len, &cap, v)) {\n" % idx +
        "            free(buf);\n"
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    /* Pass 1: total the bytes and derive the integer mean. */\n"
        "    int total_sum = 0;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        total_sum += buf[i];\n"
        "    }\n"
        "    int thresh = (len > 0) ? (total_sum / (int)len) : 0;\n"
        "    /* Pass 2: sum the bytes that are at most the mean, modular. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        if (buf[i] <= thresh) total = (total + buf[i]) %% %d;\n" % mod +
        "    }\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d safe-appends %d seed-derived bytes (each in [0, %d), so per SEI CERT INT30-C/INT32-C no "
        "value overflows) into a HEAP buffer that starts at capacity %d and grows by doubling. Buffer-"
        "overflow prevention is structural: safe_push checks `len == cap` and grows BEFORE writing, so "
        "every `(*buf)[*len]` write is provably in bounds (SEI CERT ARR30-C). The growth itself is "
        "overflow-guarded per SEI CERT MEM35-C -- it refuses if doubling would wrap size_t or if "
        "newcap*sizeof(int) would exceed SIZE_MAX -- and realloc failure is handled by freeing and "
        "returning -1, so every path frees the allocation exactly once (SEI CERT MEM31-C, no leak). "
        "Pass 1 totals the bytes exactly to derive the integer mean; pass 2 sums the bytes <= the mean "
        "modulo %d. At most 17 values below %d are summed, keeping the exact mean numerator below "
        "INT_MAX. Distinct seeds yield distinct results, so the testbench "
        "discriminates against any constant-return stub." % (idx, n_src, mod, init_cap, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): safe-append %d bytes ((seed%%%d)+i*%d+%d)%%%d into a heap buffer that "
        "grows on demand (overflow-checked, never writing out of bounds, freed on every path), compute "
        "the integer mean of the bytes, then return the sum modulo %d of the bytes that are at most the "
        "mean." % (fn, n_src, mod, mul, add, mod, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, code, reasoning, instruction):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 51 oracle seeds do not discriminate")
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


def gen_topic_51_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every capacity tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_51(seed, idx, complexity),
            discriminates_because=f"buffer-capacity-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_51.gen_tests = gen_topic_51_tests


def gen_topic_51_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for buffer-capacity computations."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_51(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_51(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_51.gen_negatives = gen_topic_51_negatives
