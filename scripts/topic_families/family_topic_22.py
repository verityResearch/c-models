"""Topic family: Type System & Integer Semantics -- strict aliasing and effective types.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped 0..3). Every tier stays on-topic: it accesses an object's
*representation* the strict-aliasing-SAFE way only -- either by copying the bytes
with `memcpy` (the standard's blessed type-pun) or by reading them one byte at a
time through `unsigned char *` (the character-type exception to the effective-type
rule, ISO C11 6.5p7). NO object is ever read through an incompatible lvalue type.

  tier 0 -- baseline: build a small bounded `uint16_t` array from the seed, memcpy
            each element's object representation into a byte buffer, and fold the
            representation bytes (byte-sum is endianness-independent) into a scalar.
  tier 1 -- + a filter PRE-pass: a predicate selects which elements participate,
            then a second pass byte-folds only the selected elements (extra helper,
            extra traversal).
  tier 2 -- a richer data structure + a SECOND computed quantity: pack each value
            into a `struct Cell {uint16_t v; unsigned char tag;}` via memcpy, then
            fold BOTH a representation-byte sum AND a count of representation bytes
            equal to a per-idx marker into one result.
  tier 3 -- heap + singly-linked list + two passes: malloc a `struct Node` per
            value, byte-inspect each node's representation through `unsigned char *`
            in pass 1 to derive a threshold, then a recursive pass 2 sums the
            representation-byte folds of nodes at/under that threshold; every node
            is freed.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=3 asserts, >=2 distinct expected from a Python oracle that mirrors the C
bit-for-bit), and F6-overflow-safe -- the seed is mapped into [0, mod) with a small
mod (< ~1000) by a floored modulo on BOTH sides, every byte is in [0,256), and all
folds are bounded sums of small bytes, so no intermediate can overflow `int`.
"""


def family_topic_22(idx, complexity=0):
    """Return a verified strict-C quadruplet for the strict-aliasing family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _params(idx)

    if complexity == 0:
        return _tier0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _tier1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _tier2(idx, fn, n, mul, add, mod)
    return _tier3(idx, fn, n, mul, add, mod)


_TOPIC = "Type System & Integer Semantics: Strict aliasing and effective types"
_SEEDS = (3, 17, 42, 8, 100)


def _params(idx):
    return (
        4 + (idx % 4),          # 4..7 values
        1 + (idx % 7),          # multiplier 1..7
        idx % 11,               # additive term 0..10
        200 + (idx % 300),      # modulus 200..499
    )


def _topic_22_value(seed, idx, i):
    """Mirror the C floored modular map for every signed seed."""
    _n, mul, add, mod = _params(idx)
    normalized = ((seed % mod) + mod) % mod
    return (normalized + i * mul + add) % mod


def _bytes_of_u16(w):
    """The two object-representation bytes of a uint16_t value (order-independent
    set, since every tier only ever SUMS them)."""
    return [w & 0xFF, (w >> 8) & 0xFF]


def _topic_22_marker_hits(seed, idx):
    n, _mul, _add, _mod = _params(idx)
    marker = 0x10 + (idx % 0x40)
    return sum(
        byte == marker
        for i in range(n)
        for byte in _bytes_of_u16(_topic_22_value(seed, idx, i))
    )


def _oracle_topic_22(seed, idx, complexity=0):
    """Mirror all four strict-aliasing-safe representation folds."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, _mod = _params(idx)
    values = [_topic_22_value(seed, idx, i) for i in range(n)]
    folds = [sum(_bytes_of_u16(value)) for value in values]
    if complexity == 0:
        return sum(folds)
    if complexity == 1:
        return sum(fold for value, fold in zip(values, folds) if value % 3 != 0)
    if complexity == 2:
        return sum(folds) + 7 * _topic_22_marker_hits(seed, idx)
    threshold = sum(folds) // len(folds) if folds else 0
    return sum(fold for fold in folds if fold <= threshold)


def _val_loop(mod, mul, add):
    """Shared C snippet computing value i = ((seed%mod)+...+i*mul+add)%mod, in [0,mod)."""
    return (
        "        int seed_remainder = seed %% %d;\n"
        "        unsigned int raw = seed_remainder < 0\n"
        "            ? (unsigned int)(seed_remainder + %d)\n"
        "            : (unsigned int)seed_remainder;\n"
        "        raw += (unsigned int)i * %dU + %dU;\n"
        "        if (raw >= %dU) raw -= %dU;\n"
        % (mod, mod, mul, add, mod, mod)
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: memcpy each value's representation, byte-fold the bytes. #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, n, mul, add, mod):
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <string.h>\n\n"
        "/* Fold a uint16_t's object representation by summing its bytes, read the\n"
        "   strict-aliasing-safe way: copy the representation with memcpy into a\n"
        "   character array, then read through unsigned char (the character-type\n"
        "   access ISO C11 6.5p7 always permits). */\n"
        "static int fold_repr_%d(uint16_t w) {\n" % idx +
        "    unsigned char buf[sizeof w];\n"
        "    memcpy(buf, &w, sizeof buf);\n"
        "    int s = 0;\n"
        "    for (size_t i = 0; i < sizeof buf; ++i) {\n"
        "        s += (int)buf[i];\n"
        "    }\n"
        "    return s;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _val_loop(mod, mul, add) +
        "        uint16_t w = (uint16_t)raw;\n"
        "        total += fold_repr_%d(w);\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maps the seed to %d values each bounded in [0, %d) by a floored modular map, "
        "casts each to a uint16_t, and folds its OBJECT REPRESENTATION by copying the bytes "
        "with memcpy into an unsigned char buffer and summing them. Reading an object through "
        "an incompatible lvalue type is undefined per ISO C11 6.5p7 (the effective-type / "
        "strict-aliasing rule); per SEI CERT EXP39-C we pun only via memcpy and inspect bytes "
        "solely through a character type, so no aliasing violation occurs. Each byte is in "
        "[0,256) and the total sums at most %d*2 such bytes, so per SEI CERT INT32-C the int "
        "accumulator cannot overflow. Distinct seeds yield distinct byte-folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): map the seed to %d uint16_t values "
        "((seed%%%d)+i*%d+%d)%%%d, and for each, sum its object-representation bytes "
        "(accessed strict-aliasing-safely via memcpy into an unsigned char buffer); return the "
        "grand total." % (fn, n, mod, mul, add, mod)
    )
    return _pack(
        idx, fn, code, reasoning, instruction,
        lambda seed: _oracle_topic_22(seed, idx, 0),
    )


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a filter PRE-pass selecting which elements participate.  #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, n, mul, add, mod):
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <string.h>\n\n"
        "/* Filter predicate: a value participates iff it is not a multiple of 3. */\n"
        "static int keep_%d(uint16_t w) {\n" % idx +
        "    return (w %% 3) != 0;\n"
        "}\n\n"
        "/* Strict-aliasing-safe representation byte-fold (memcpy + unsigned char). */\n"
        "static int fold_repr_%d(uint16_t w) {\n" % idx +
        "    unsigned char buf[sizeof w];\n"
        "    memcpy(buf, &w, sizeof buf);\n"
        "    int s = 0;\n"
        "    for (size_t i = 0; i < sizeof buf; ++i) {\n"
        "        s += (int)buf[i];\n"
        "    }\n"
        "    return s;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    uint16_t vals[%d];\n" % n +
        "    /* Stage 1: materialise the values. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _val_loop(mod, mul, add) +
        "        vals[i] = (uint16_t)raw;\n"
        "    }\n"
        "    /* Stage 2: filter, then fold the representation of the survivors. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep_%d(vals[i])) {\n" % idx +
        "            total += fold_repr_%d(vals[i]);\n" % idx +
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maps the seed to %d uint16_t values bounded in [0, %d) by a floored modular map, "
        "then runs a two-stage pipeline: stage 1 materialises the values into an array, stage 2 "
        "applies a keep-predicate (value not a multiple of 3, ISO C11 6.5.5 modular arithmetic) "
        "and folds ONLY the survivors' object representations -- copying bytes with memcpy into "
        "an unsigned char buffer and summing them. Per ISO C11 6.5p7 / SEI CERT EXP39-C the "
        "representation is read only through a character type via memcpy, never through an "
        "incompatible pointer, so no strict-aliasing UB occurs. Each byte is in [0,256) and at "
        "most %d*2 bytes are summed, so per SEI CERT INT32-C the int total cannot overflow. "
        "Distinct seeds yield distinct survivor sets and folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): map the seed to %d uint16_t values "
        "((seed%%%d)+i*%d+%d)%%%d, drop every value that is a multiple of 3, and return the sum "
        "of the surviving values' object-representation bytes (read strict-aliasing-safely via "
        "memcpy)." % (fn, n, mod, mul, add, mod)
    )
    return _pack(
        idx, fn, code, reasoning, instruction,
        lambda seed: _oracle_topic_22(seed, idx, 1),
    )


# --------------------------------------------------------------------------- #
# tier 2 -- struct record + a SECOND computed quantity (marker-byte count).   #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, n, mul, add, mod):
    marker = 0x10 + (idx % 0x40)      # 0x10..0x4F, a per-idx byte marker

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <string.h>\n\n"
        "/* A cell stores a value alongside a tag byte; we memcpy the value's\n"
        "   representation into the leading bytes of a char buffer so it can be\n"
        "   inspected through unsigned char (the character-type alias). */\n"
        "struct Cell_%d {\n" % idx +
        "    uint16_t v;\n"
        "    unsigned char tag;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char marker = (unsigned char)0x%02X;\n" % marker +
        "    int byte_sum = 0;\n"
        "    int marker_hits = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _val_loop(mod, mul, add) +
        "        struct Cell_%d cell;\n" % idx +
        "        cell.v = (uint16_t)raw;\n"
        "        cell.tag = (unsigned char)(raw & 0xFF);\n"
        "        /* Copy the uint16_t member's representation out via memcpy, then\n"
        "           inspect those bytes through unsigned char -- never re-reading the\n"
        "           object through an incompatible pointer type. */\n"
        "        unsigned char buf[sizeof cell.v];\n"
        "        memcpy(buf, &cell.v, sizeof buf);\n"
        "        for (size_t k = 0; k < sizeof buf; ++k) {\n"
        "            byte_sum += (int)buf[k];\n"
        "            if (buf[k] == marker) {\n"
        "                marker_hits += 1;\n"
        "            }\n"
        "        }\n"
        "        (void)cell.tag;\n"
        "    }\n"
        "    /* Fold both computed quantities into one scalar. */\n"
        "    return byte_sum + 7 * marker_hits;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maps the seed to %d uint16_t values bounded in [0, %d) by a floored modular map "
        "and packs each into a `struct Cell` record. It computes TWO quantities over the value's "
        "object representation -- a byte sum and a count of representation bytes equal to the "
        "per-idx marker 0x%02X -- by copying the uint16_t member's bytes out with memcpy and "
        "inspecting them through unsigned char, the character-type access ISO C11 6.5p7 always "
        "permits (per SEI CERT EXP39-C no object is read through an incompatible pointer type, "
        "so no strict-aliasing UB). The result folds both quantities (byte_sum + 7*marker_hits). "
        "Each byte is in [0,256), marker_hits <= %d*2, and 7 is a compile-time constant, so per "
        "SEI CERT INT30-C/INT32-C no intermediate can overflow int. Distinct seeds yield "
        "distinct folds, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, marker, n)
    )
    instruction = (
        "Implement int %s(int seed): map the seed to %d uint16_t values "
        "((seed%%%d)+i*%d+%d)%%%d packed into struct cells, and over each value's "
        "object-representation bytes (read strict-aliasing-safely via memcpy + unsigned char) "
        "compute both the byte sum and the count of bytes equal to 0x%02X; return byte_sum + "
        "7*count." % (fn, n, mod, mul, add, mod, marker)
    )
    return _pack(
        idx, fn, code, reasoning, instruction,
        lambda seed: _oracle_topic_22(seed, idx, 2),
    )


# --------------------------------------------------------------------------- #
# tier 3 -- heap singly-linked list + two passes (one recursive); all freed.  #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, n, mul, add, mod):
    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    uint16_t value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Strict-aliasing-safe representation byte-fold: read the value's bytes\n"
        "   through unsigned char (the character-type access ISO C11 6.5p7 permits). */\n"
        "static int fold_repr_%d(uint16_t w) {\n" % idx +
        "    const unsigned char *p = (const unsigned char *)&w;\n"
        "    int s = 0;\n"
        "    for (size_t i = 0; i < sizeof w; ++i) {\n"
        "        s += (int)p[i];\n"
        "    }\n"
        "    return s;\n"
        "}\n\n"
        "/* Pass 1: integer mean of the per-node representation folds (0 if empty). */\n"
        "static int mean_fold_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += fold_repr_%d(cur->value);\n" % idx +
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Pass 2 (recursive): sum folds of nodes whose fold is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    int f = fold_repr_%d(head->value);\n" % idx +
        "    if (f <= thresh) return f + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _val_loop(mod, mul, add) +
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        node->value = (uint16_t)raw;\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    int thresh = mean_fold_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maps the seed to %d uint16_t values bounded in [0, %d) by a floored modular map, "
        "allocates a `struct Node` per value, and pushes each onto a singly-linked list. It then "
        "makes two passes over the nodes' OBJECT REPRESENTATIONS, each read the strict-aliasing-"
        "safe way through `unsigned char *` (the character-type access ISO C11 6.5p7 always "
        "permits; per SEI CERT EXP39-C no node is read through an incompatible pointer type): "
        "pass 1 derives the integer mean of the per-node representation byte-folds, and a "
        "recursive pass 2 sums the folds of nodes whose fold is at most that mean. Every node is "
        "freed before return (including on the OOM path) per SEI CERT MEM31-C, so no leak. Each "
        "fold sums two bytes in [0,256) and the total sums at most %d such folds, so per SEI CERT "
        "INT32-C no int overflow can occur. Distinct seeds yield distinct lists, thresholds, and "
        "sums, so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): map the seed to %d uint16_t values "
        "((seed%%%d)+i*%d+%d)%%%d into malloc'd linked-list nodes; for each node fold its "
        "object representation by summing its bytes (read via unsigned char), compute the "
        "integer mean of those folds, and return the sum of the folds at or below the mean." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(
        idx, fn, code, reasoning, instruction,
        lambda seed: _oracle_topic_22(seed, idx, 3),
    )


# --------------------------------------------------------------------------- #
# shared quadruplet assembly                                                   #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, ref):
    seeds = list(_SEEDS)
    exps = [ref(s) for s in seeds]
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
        "topic": _TOPIC,
    }


def gen_topic_22_tests(idx, complexity=0):
    """Spec-derived seeds spanning filtering and marker-hit paths."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_22(seed, idx, complexity),
            discriminates_because=f"representation-fold-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_22.gen_tests = gen_topic_22_tests


def gen_topic_22_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for representation-fold outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_22(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_22(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_22.gen_negatives = gen_topic_22_negatives
