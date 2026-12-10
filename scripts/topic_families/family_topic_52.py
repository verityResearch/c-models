"""Systems & POSIX File I/O family, COMPLEXITY-TIERED into four structurally
distinct skeletons (complexity 0..3, clamped internally).

Every tier performs a real POSIX open/read/write/close round-trip: a byte
buffer derived from `idx` (each byte bounded in [0, mod), mod < 256) is written
to an unlinked `mkstemp()` file descriptor with write(), rewound with lseek(),
read back with read(), and closed with close(). What DIFFERS across tiers is
the post-read processing skeleton:

  tier 0 -- baseline: write the buffer, read it back in chunks via read(), and
    return the long sum of the recovered bytes. One I/O round-trip, one fold.
  tier 1 -- + a pre-write TRANSFORM and a post-read FILTER stage: each byte is
    transformed before writing, then after reading a predicate selects a subset
    whose transformed-back values are summed (extra helper + extra pass).
  tier 2 -- a struct-array record + a SECOND computed quantity: each recovered
    byte becomes a {value, weight} record; the result folds value*weight (weight
    is a tiny compile-time-bounded constant) so two quantities feed the scalar.
  tier 3 -- heap linked-list + two-pass + recursion: each recovered byte is
    pushed onto a singly-linked list backed by one exact node arena; one
    traversal derives the integer mean, a recursive traversal sums nodes whose
    value is <= that mean. The arena is freed on every owning path.

Self-complete warning-clean ISO C11 (only bare <angle-bracket> system includes),
entry fn f_{idx}(int seed) returning a scalar long, discriminating (>=4 asserts,
>=2 distinct expected from a Python oracle that EXACTLY mirrors the C), and
F6-overflow-safe (bytes bounded in [0, mod), small fixed counts, no unbounded
multiply or accumulation). Verified against admit_c_quad at every tier.
"""

from functools import lru_cache

_TOPIC = "Systems & POSIX: File I/O (open/read/write/close)"


def _params(idx):
    return (6 + idx % 4, 1 + idx % 7, idx % 11, 60 + idx % 50)


def _values(seed, idx):
    n, mul, add, mod = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return [(reduced + i * mul + add) % mod for i in range(n)]


def _oracle_topic_52(seed, idx, complexity=0):
    """Mirror all post-round-trip computations exactly."""
    tier = max(0, min(int(complexity), 3))
    _, _, _, mod = _params(idx)
    values = _values(seed, idx)
    if tier == 0:
        return sum(values)
    if tier == 1:
        xadd = 1 + idx % 5
        stored = [(value + xadd) % mod for value in values]
        return sum(value for value in stored if value % 3 != 0)
    if tier == 2:
        return sum(value * (1 + i % 3) for i, value in enumerate(values))
    mean = sum(values) // len(values)
    return sum(value for value in values if value <= mean)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_52(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_52(seed, idx, tier)
                != _oracle_topic_52(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_52(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 52 cannot find eight signed seeds")


def family_topic_52(idx, complexity=0):
    """Return a verified strict-C quadruplet for the POSIX file-I/O family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _params(idx)
    seeds = _seeds_for_idx(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds)
    return _level3(idx, fn, n, mul, add, mod, seeds)


# --------------------------------------------------------------------------- #
# Shared C snippets.                                                           #
# --------------------------------------------------------------------------- #
def _fill_buf(mod, mul, add):
    """C snippet: fill buf[0..n) with the bounded modular byte map."""
    return (
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        buf[i] = (unsigned char)v;\n"
        "    }\n"
    )


def _roundtrip_includes():
    """Bare-angle-bracket includes for the POSIX round-trip helpers.

    _POSIX_C_SOURCE is defined before any include so that -std=c11 -pedantic
    still exposes the POSIX prototypes (mkstemp/write/read/lseek/close); without
    it the strict ISO mode hides them and they implicit-declare.
    """
    return (
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <errno.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <sys/types.h>\n"
        "#include <unistd.h>\n"
    )


def _roundtrip_helper(idx):
    """C helper: write n bytes to an unlinked temp fd, then read them back.

    Returns n on a complete round trip, or -1 on any I/O failure. Retries
    interruptible syscalls, rejects premature EOF, unlinks immediately, and
    closes the descriptor on every owning path.
    """
    return (
        "static long fail_close_%d(int fd) {\n" % idx +
        "    (void)close(fd);\n"
        "    return -1;\n"
        "}\n\n"
        "/* POSIX round-trip: create, unlink, write, rewind, read, close.\n"
        " * EINTR is retried; premature EOF and close failure reject. */\n"
        "static long roundtrip_%d(const unsigned char *buf, size_t n, unsigned char *out) {\n" % idx +
        "    char path[] = \"/tmp/c_models_XXXXXX\";\n"
        "    int fd = mkstemp(path);\n"
        "    if (fd < 0) return -1;\n"
        "    if (unlink(path) != 0) return fail_close_%d(fd);\n" % idx +
        "    size_t off = 0;\n"
        "    while (off < n) {\n"
        "        ssize_t w = write(fd, buf + off, n - off);\n"
        "        if (w < 0 && errno == EINTR) continue;\n"
        "        if (w <= 0) return fail_close_%d(fd);\n" % idx +
        "        off += (size_t)w;\n"
        "    }\n"
        "    off_t pos;\n"
        "    do { pos = lseek(fd, 0, SEEK_SET); } while (pos < 0 && errno == EINTR);\n"
        "    if (pos != 0) return fail_close_%d(fd);\n" % idx +
        "    size_t got = 0;\n"
        "    while (got < n) {\n"
        "        ssize_t r = read(fd, out + got, n - got);\n"
        "        if (r < 0 && errno == EINTR) continue;\n"
        "        if (r <= 0) return fail_close_%d(fd);\n" % idx +
        "        got += (size_t)r;\n"
        "    }\n"
        "    if (close(fd) != 0) return -1;\n"
        "    return (long)got;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: round-trip then sum recovered bytes. Single fold.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_52(seed, idx, 0) for seed in seeds]
    code = (
        _roundtrip_includes() + "\n" +
        _roundtrip_helper(idx) +
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char buf[%d];\n" % n +
        "    unsigned char out[%d];\n" % n +
        _fill_buf(mod, mul, add) +
        "    long got = roundtrip_%d(buf, n, out);\n" % idx +
        "    if (got < 0) return -1;\n"
        "    long sum = 0;\n"
        "    for (long i = 0; i < got; ++i) {\n"
        "        sum += (long)out[i];\n"
        "    }\n"
        "    return sum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d performs the POSIX open/read/write/close cycle: mkstemp() opens a unique file, unlink() "
        "removes its name immediately, and bytes are written with write(), rewound with lseek(), read "
        "back exactly with read(), then closed with close() (SEI CERT FIO34-C: every syscall return is "
        "checked, EINTR is retried, and premature EOF rejects). The %d source "
        "bytes are produced by a modular map bounded in [0, %d) (mod < 256, fits unsigned char), so "
        "per SEI CERT INT30-C/INT32-C neither a byte nor the running long sum -- at most %d*255 -- can "
        "overflow. Distinct seeds yield distinct byte sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement long %s(int seed): build %d bytes ((seed%%%d)+i*%d+%d)%%%d, write them to a "
        "temporary file via the POSIX open()/write()/lseek()/read()/close() cycle, read "
        "them back, and return the long sum of the recovered bytes." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-write TRANSFORM + post-read FILTER stage.                     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds):
    # Transform applied before writing; inverse-free filter applied after read.
    xadd = 1 + (idx % 5)        # 1..5, small constant transform offset

    exps = [_oracle_topic_52(seed, idx, 1) for seed in seeds]
    code = (
        _roundtrip_includes() + "\n" +
        "/* Pre-write transform: shift a byte by a small constant, modular. */\n"
        "static unsigned char transform_%d(unsigned char v) {\n" % idx +
        "    return (unsigned char)(((int)v + %d) %% %d);\n" % (xadd, mod) +
        "}\n\n"
        "/* Post-read predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int keep_%d(unsigned char v) {\n" % idx +
        "    return (int)v % 3 != 0;\n"
        "}\n\n" +
        _roundtrip_helper(idx) +
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char buf[%d];\n" % n +
        "    unsigned char out[%d];\n" % n +
        _fill_buf(mod, mul, add) +
        "    /* Stage 1: transform every byte before writing. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = transform_%d(buf[i]);\n" % idx +
        "    }\n"
        "    long got = roundtrip_%d(buf, n, out);\n" % idx +
        "    if (got < 0) return -1;\n"
        "    /* Stage 2: filter the recovered bytes and sum the kept ones. */\n"
        "    long total = 0;\n"
        "    for (long i = 0; i < got; ++i) {\n"
        "        if (keep_%d(out[i])) total += (long)out[i];\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a two-stage POSIX-I/O pipeline. Stage 1 transforms each of the %d source bytes "
        "(a small modular shift, ISO C11 6.5.5) so every stored byte stays in [0, %d), then writes "
        "them to an unlinked temporary descriptor with write() and reads them back with read() after lseek() "
        "(the open/write/read/close cycle; close() closes the fd, and every return is checked per "
        "SEI CERT FIO34-C). Stage 2 applies a keep-predicate (value not a multiple of 3) and sums "
        "the survivors. All values are bounded in [0, %d) (mod < 256) so per SEI CERT INT30-C/INT32-C "
        "neither a byte nor the bounded sum (at most %d*255) overflows. Distinct seeds yield distinct "
        "filtered sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, n)
    )
    instruction = (
        "Implement long %s(int seed): build %d bytes ((seed%%%d)+i*%d+%d)%%%d, shift each by +%d mod "
        "%d, round-trip them through a temporary file with POSIX write()/lseek()/read(), then return "
        "the long sum of the recovered bytes that are not multiples of 3." %
        (fn, n, mod, mul, add, mod, xadd, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array record + SECOND computed quantity (value*weight).    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_52(seed, idx, 2) for seed in seeds]
    code = (
        _roundtrip_includes() + "\n" +
        "struct Rec_%d {\n" % idx +
        "    int value;\n"
        "    int weight;\n"
        "};\n\n" +
        _roundtrip_helper(idx) +
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char buf[%d];\n" % n +
        "    unsigned char out[%d];\n" % n +
        _fill_buf(mod, mul, add) +
        "    long got = roundtrip_%d(buf, n, out);\n" % idx +
        "    if (got < 0) return -1;\n"
        "    /* Build a {value, weight} record per recovered byte. */\n"
        "    struct Rec_%d recs[%d];\n" % (idx, n) +
        "    for (long i = 0; i < got; ++i) {\n"
        "        recs[i].value = (int)out[i];\n"
        "        recs[i].weight = 1 + (int)(i %% 3);\n"
        "    }\n"
        "    /* Fold the SECOND quantity (value * weight) into the result.\n"
        "     * value < %d, weight <= 3, so each product < %d -- no overflow. */\n" % (mod, mod * 3) +
        "    long total = 0;\n"
        "    for (long i = 0; i < got; ++i) {\n"
        "        total += (long)recs[i].value * (long)recs[i].weight;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d round-trips %d bytes through an unlinked temporary file (mkstemp() open, write()/lseek()/"
        "read() the POSIX write/seek/read cycle, close() -- every return checked per SEI CERT "
        "FIO34-C), then builds a `struct Rec` array pairing each recovered byte with a small weight "
        "in [1, 3], and folds a SECOND computed quantity -- value*weight -- into the scalar result. "
        "Each byte is bounded in [0, %d) (mod < 256) and the weight is at most 3, so each product is "
        "below %d and the accumulated long (at most %d*%d) cannot overflow per SEI CERT INT30-C/"
        "INT32-C (the bounded operands satisfy the pre-multiply guard implicitly). Distinct seeds "
        "yield distinct weighted sums, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, mod * 3, n, mod * 3)
    )
    instruction = (
        "Implement long %s(int seed): build %d bytes ((seed%%%d)+i*%d+%d)%%%d, round-trip them through "
        "a temporary file via POSIX write()/lseek()/read(), pair each recovered byte with a weight "
        "(1 + i%%3) in a struct array, and return the long sum of value*weight over all records." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list + two traversals + recursive accumulator.       #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_52(seed, idx, 3) for seed in seeds]
    code = (
        _roundtrip_includes() + "\n" +
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n" +
        _roundtrip_helper(idx) +
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char buf[%d];\n" % n +
        "    unsigned char out[%d];\n" % n +
        _fill_buf(mod, mul, add) +
        "    long got = roundtrip_%d(buf, n, out);\n" % idx +
        "    if (got < 0) return -1;\n"
        "    struct Node_%d *nodes = malloc((size_t)got * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    /* Push each recovered byte onto a one-arena singly-linked list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (long i = 0; i < got; ++i) {\n"
        "        nodes[i].value = (int)out[i];\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return (long)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d round-trips %d bytes through an unlinked temporary file (mkstemp() open, write()/lseek()/"
        "read() the POSIX write/seek/read cycle, close() -- every return checked per SEI CERT "
        "FIO34-C), then links each recovered byte in one exact node arena and makes two "
        "traversals: traversal 1 totals the values (ISO C11 6.5.6) to derive the integer mean "
        "threshold, and a recursive traversal 2 sums every node whose value is at most that threshold. "
        "Each byte is bounded in [0, %d) (mod < 256) and the count is the fixed %d, so neither the "
        "total nor any sum can overflow per SEI CERT INT30-C/INT32-C. The arena is freed before "
        "return; OOM returns before ownership, per SEI CERT MEM31-C. Distinct seeds yield "
        "distinct thresholds and sums, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement long %s(int seed): build %d bytes ((seed%%%d)+i*%d+%d)%%%d, round-trip them through "
        "a temporary file via POSIX write()/lseek()/read(), push each recovered byte onto a linked "
        "list, compute the integer mean of the values, and return the sum of all node values that are "
        "at most that mean." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 52 oracle seeds do not discriminate")
    asserts = "\n".join("    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_52_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every POSIX-I/O tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_52(seed, idx, complexity),
            discriminates_because=f"posix-io-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_52.gen_tests = gen_topic_52_tests


def gen_topic_52_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for POSIX-I/O computations."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_52(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_52(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_52.gen_negatives = gen_topic_52_negatives
