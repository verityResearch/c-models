"""Strict-C candidate family: binary-level behavioral parity during refactoring.

Topic: "C Code Archaeology: Maintaining binary-level behavioral parity during
refactoring".

The function under test, f_{idx}, embodies the core code-archaeology task: a
legacy ("excavated") integer routine is re-derived as a REFACTORED routine, and
f_{idx} asserts/returns evidence that the rewrite preserves the legacy's
observable output bit-for-bit. Every tier computes BOTH a legacy form and an
independently-structured refactored form over the SAME seed-derived, bounded
data, and the scalar return is a parity witness (the refactored result, after an
internal equality check against the legacy result). Because the result varies
with the seed, the testbench produces several distinct expected values, so no
constant-return stub can masquerade as a behavior-preserving refactor.

Four structurally-distinct skeletons selected by `complexity` (0..3, clamped):

  Level 0 -- algebraic refactor of a single accumulator: a legacy Horner-style
    polynomial fold legacy(seed) is re-expressed in modulus-distributed form;
    f_{idx} computes both inside one routine and returns the (equal) refactored
    value. Compact, single forward pass over a bounded array.

  Level 1 -- + a pre-processing NORMALIZE stage and a separate legacy helper:
    a normalize pass maps the raw seed-derived array into a canonical array, then
    a legacy helper and a refactored helper each fold it; the routine asserts
    parity and returns the refactored total. Adds a helper + an extra pass.

  Level 2 -- struct-of-accumulators + a SECOND computed quantity: build a
    `struct Acc {int sum; int alt;}` carrying two folds (a running sum and a
    sign-alternating fold), compute the legacy and refactored variants of BOTH,
    and return a combined witness mixing the two channels. Richer data + a second
    quantity folded into the result.

  Level 3 -- heap-backed singly-linked snapshot + two-pass replay: parse the
    bounded values into malloc'd `struct Node`s (the "excavated symbol table"),
    replay them once via the legacy traversal and once via the refactored
    traversal, compare final results, and return the refactored accumulator. A
    pointer-linked structure, a build helper, an explicit free walk, and a
    second traversal -- the most elaborate variant.

Deterministic in idx; structure/constants vary by idx so bodies are globally
unique. F6-safe: the seed is immediately reduced to s in [0, mod) with mod < 100,
every per-element value is in [0, mod), all folds are taken modulo `mod` so each
running accumulator stays in [0, mod) and no signed-integer overflow is reachable
for ANY int seed (including INT_MAX, which the forced-edge audit probes). f_{idx}
returns a scalar int. Every malloc is paired with free on every path.
"""


def family_topic_16(idx, complexity=0):
    """Return a verified strict-C quadruplet for the refactor-parity family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod)
    return _level3(idx, fn, n, mul, add, mod)


_TOPIC = ("C Code Archaeology: Maintaining binary-level behavioral parity "
          "during refactoring")

_SEEDS = (3, 17, 42, 8, 100, -1, -2147483648, 2147483647)


def _params(idx):
    return 5 + (idx % 4), 1 + (idx % 7), idx % 11, 40 + (idx % 30)


def _topic_16_values(seed, idx):
    """Mirror bounded C element generation for every signed-int seed."""
    n, mul, add, mod = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return tuple((reduced + i * mul + add) % mod for i in range(n))


def _horner(values, base, mod):
    acc = 0
    for value in values:
        acc = (acc * base + value) % mod
    return acc


def _topic_16_channels(seed, idx):
    """Return level-2 Horner and sign-alternating channel witnesses."""
    _n, _mul, _add, mod = _params(idx)
    values = _topic_16_values(seed, idx)
    total = _horner(values, 2 + (idx % 3), mod)
    alternating = sum(value if i % 2 == 0 else -value
                      for i, value in enumerate(values)) % mod
    return total, alternating


def _oracle_topic_16(seed, idx, complexity=0):
    """Mirror the observable parity witness for all refactor tiers."""
    complexity = max(0, min(int(complexity), 3))
    _n, _mul, _add, mod = _params(idx)
    base = 2 + (idx % 3)
    values = _topic_16_values(seed, idx)
    if complexity == 1:
        offset = 1 + (idx % 7)
        values = tuple((value + offset) % mod for value in values)
    if complexity == 2:
        total, alternating = _topic_16_channels(seed, idx)
        return (total + alternating) % mod
    if complexity == 3:
        values = tuple(reversed(values))
    return _horner(values, base, mod)


# --------------------------------------------------------------------------- #
# Level 0 -- algebraic refactor of one accumulator. Single forward pass.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    # Legacy: Horner-style fold  acc = (acc*B + v) mod m, B a small base.
    # Refactor: the same recurrence re-expressed as ((acc*B) mod m + v mod m) mod m,
    # algebraically identical modulo m. Both stay in [0, m).
    base = 2 + (idx % 3)       # 2..4  (small multiplicative base)

    seeds = list(_SEEDS)
    exps = [_oracle_topic_16(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Per-element value, seed reduced to [0, %d) first so no overflow. */\n" % mod +
        "static int elem_%d(int seed, size_t i) {\n" % idx +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int base = %d;\n" % base +
        "    /* Legacy (excavated) Horner fold: acc = (acc*base + v) mod m. */\n"
        "    int legacy = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        legacy = (legacy * base + elem_%d(seed, i)) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    /* Refactor: distribute the modulus -- ((acc*base) mod m + v mod m) mod m. */\n"
        "    int refactor = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = elem_%d(seed, i) %% %d;\n" % (idx, mod) +
        "        refactor = (((refactor * base) %% %d) + v) %% %d;\n" % (mod, mod) +
        "    }\n"
        "    /* Parity witness: equal by modular distributivity; sentinel if not. */\n"
        "    if (legacy != refactor) return -1;\n"
        "    return refactor;\n"
        "}\n"
    )
    reasoning = (
        "f_%d performs a code-archaeology refactor-parity check on a Horner-style fold. The legacy "
        "form computes acc = (acc*base + v) mod %d over %d seed-derived elements; the refactor "
        "re-expresses it as ((acc*base) mod %d + v mod %d) mod %d, which is identical by the "
        "distributivity of the modulus over addition and multiplication (ISO C11 6.5.5 multiplicative "
        "operators define %% as the truncated remainder, well-defined here since every operand is "
        "non-negative and below %d). The seed is first reduced to [0, %d), so every element and every "
        "running accumulator stays in [0, %d) with base <= 4 -- the product acc*base < 4*%d < INT_MAX, "
        "so per SEI CERT INT32-C no signed-integer overflow can occur for any int seed. The routine "
        "asserts legacy == refactor (returning a -1 sentinel on mismatch) so the scalar return is a "
        "behavioral-parity witness; distinct seeds yield distinct folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, mod, n, mod, mod, mod, mod, mod, mod, mod)
    )
    instruction = (
        "During code archaeology you must refactor a legacy Horner fold acc=(acc*base+v) mod %d over %d "
        "seed-derived values into the modulus-distributed form ((acc*base) mod %d + v mod %d) mod %d. "
        "Implement int %s(int seed) computing both, verify they agree bit-for-bit, and return the "
        "refactored result (or -1 on any mismatch)." % (mod, n, mod, mod, mod, fn)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + NORMALIZE pre-pass and separate legacy/refactor helpers.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    base = 2 + (idx % 3)
    # Normalize: map raw v -> (v + offset) mod m, a canonicalization the refactor
    # must preserve. Both folds run over the SAME normalized array.
    offset = 1 + (idx % 7)

    seeds = list(_SEEDS)
    exps = [_oracle_topic_16(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static int elem_%d(int seed, size_t i) {\n" % idx +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "}\n\n"
        "/* Pre-processing: canonicalize a raw value into [0, %d). */\n" % mod +
        "static int normalize_%d(int v) {\n" % idx +
        "    return (v + %d) %% %d;\n" % (offset, mod) +
        "}\n\n"
        "/* Legacy fold over the normalized array. */\n"
        "static int legacy_fold_%d(const int *a, size_t n) {\n" % idx +
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = (acc * %d + a[i]) %% %d;\n" % (base, mod) +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "/* Refactored fold: modulus distributed across the recurrence. */\n"
        "static int refactor_fold_%d(const int *a, size_t n) {\n" % idx +
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = a[i] %% %d;\n" % mod +
        "        acc = (((acc %% %d) * %d) %% %d + v) %% %d;\n" % (mod, base, mod, mod) +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int norm[%d];\n" % n +
        "    /* Pre-pass: build the canonical (normalized) array. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        norm[i] = normalize_%d(elem_%d(seed, i));\n" % (idx, idx) +
        "    }\n"
        "    int legacy = legacy_fold_%d(norm, n);\n" % idx +
        "    int refactor = refactor_fold_%d(norm, n);\n" % idx +
        "    if (legacy != refactor) return -1;\n"
        "    return refactor;\n"
        "}\n"
    )
    reasoning = (
        "f_%d adds a normalization pre-pass to the refactor-parity check: each of %d seed-derived values "
        "is canonicalized to (v + %d) mod %d, then a legacy fold helper and a refactored fold helper run "
        "over the SAME normalized array. The legacy recurrence acc=(acc*%d+v) mod %d and the refactor "
        "((acc mod %d)*%d mod %d + v mod %d) mod %d are equal by modular distributivity (ISO C11 6.5.5). "
        "The seed is reduced to [0, %d) first so every element, every normalized value, and every running "
        "accumulator stays in [0, %d); the only product is acc*%d < %d*%d < INT_MAX, so per SEI CERT "
        "INT32-C no signed overflow occurs for any int seed. The routine returns the refactored total "
        "only when it matches the legacy total (-1 sentinel otherwise), a behavioral-parity witness, and "
        "distinct seeds yield distinct totals so the testbench discriminates against a constant stub." %
        (idx, n, offset, mod, base, mod, mod, base, mod, mod, mod, mod, mod, base, mod, base)
    )
    instruction = (
        "Refactor a legacy fold while adding a normalization pre-pass: implement int %s(int seed) that "
        "canonicalizes %d seed-derived values to (v+%d) mod %d, then computes both a legacy fold "
        "acc=(acc*%d+v) mod %d and the modulus-distributed refactor over the normalized array, verifies "
        "they agree, and returns the refactored result (or -1 on mismatch)." %
        (fn, n, offset, mod, base, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-of-accumulators + a SECOND computed quantity.             #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    base = 2 + (idx % 3)
    # Two channels carried in a struct: a Horner sum and a sign-alternating fold.
    # Legacy and refactor each compute BOTH; the witness mixes the two channels.
    seeds = list(_SEEDS)
    exps = [_oracle_topic_16(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "struct Acc_%d {\n" % idx +
        "    int sum;   /* Horner channel.        */\n"
        "    int alt;   /* sign-alternating channel. */\n"
        "};\n\n"
        "static int elem_%d(int seed, size_t i) {\n" % idx +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "}\n\n"
        "/* Legacy: both channels, alternating fold using a literal +/- sign. */\n"
        "static struct Acc_%d legacy_%d(int seed, size_t n) {\n" % (idx, idx) +
        "    struct Acc_%d acc = {0, 0};\n" % idx +
        "    int sign = 1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = elem_%d(seed, i);\n" % idx +
        "        acc.sum = (acc.sum * %d + v) %% %d;\n" % (base, mod) +
        "        acc.alt = (acc.alt + sign * v) %% %d;\n" % mod +
        "        acc.alt = (acc.alt + %d) %% %d;\n" % (mod, mod) +
        "        sign = -sign;\n"
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "/* Refactor: distribute the modulus and replace -v by (mod - v). */\n"
        "static struct Acc_%d refactor_%d(int seed, size_t n) {\n" % (idx, idx) +
        "    struct Acc_%d acc = {0, 0};\n" % idx +
        "    int sign = 1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = elem_%d(seed, i) %% %d;\n" % (idx, mod) +
        "        acc.sum = (((acc.sum * %d) %% %d) + v) %% %d;\n" % (base, mod, mod) +
        "        if (sign == 1) {\n"
        "            acc.alt = (acc.alt + v) %% %d;\n" % mod +
        "        } else {\n"
        "            acc.alt = (acc.alt + (%d - v) %% %d) %% %d;\n" % (mod, mod, mod) +
        "        }\n"
        "        sign = -sign;\n"
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Acc_%d lg = legacy_%d(seed, n);\n" % (idx, idx) +
        "    struct Acc_%d rf = refactor_%d(seed, n);\n" % (idx, idx) +
        "    if (lg.sum != rf.sum || lg.alt != rf.alt) return -1;\n"
        "    /* Combined witness mixes both refactored channels into [0, %d). */\n" % mod +
        "    return (rf.sum + rf.alt) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d carries TWO accumulator channels in a struct Acc {sum, alt}: a Horner fold and a "
        "sign-alternating fold over %d seed-derived values. The legacy form folds alt with a literal "
        "+/-v; the refactor replaces -v by (mod - v) and distributes the modulus across the Horner "
        "recurrence -- both are equal modulo %d because -v == (mod - v) (mod %d) and by the "
        "distributivity of %% over + and * (ISO C11 6.5.5). The seed is reduced to [0, %d) first, every "
        "value and channel stays in [0, %d), and the only product sum*%d < %d*%d < INT_MAX, so per SEI "
        "CERT INT32-C no signed overflow occurs for any int seed; sign*v stays within [-%d, %d], also far "
        "within int range. The routine verifies BOTH channels match before returning the combined witness "
        "(sum+alt) mod %d (-1 sentinel on any mismatch). Distinct seeds yield distinct combined witnesses, "
        "so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, base, base, mod, mod, mod, mod)
    )
    instruction = (
        "Refactor a legacy two-channel fold (a Horner sum and a sign-alternating fold) carried in a "
        "struct over %d seed-derived values: implement int %s(int seed) computing both the legacy and "
        "the refactored variant (modulus distributed; -v replaced by (mod - v)), verify BOTH channels "
        "agree bit-for-bit, and return (sum + alt) mod %d of the refactored result (or -1 on mismatch)." %
        (n, fn, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-backed linked snapshot + two-pass legacy/refactor replay.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    base = 2 + (idx % 3)

    seeds = list(_SEEDS)
    exps = [_oracle_topic_16(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static int elem_%d(int seed, size_t i) {\n" % idx +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "}\n\n"
        "/* Allocate a node linked before the old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Legacy traversal: Horner fold over the snapshot list. */\n"
        "static int legacy_walk_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int acc = 0;\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        acc = (acc * %d + p->value) %% %d;\n" % (base, mod) +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "/* Refactored traversal: modulus distributed across the recurrence. */\n"
        "static int refactor_walk_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int acc = 0;\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        int v = p->value %% %d;\n" % mod +
        "        acc = (((acc * %d) %% %d) + v) %% %d;\n" % (base, mod, mod) +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Excavate the values into a malloc'd snapshot list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        struct Node_%d *next = push_%d(head, elem_%d(seed, i));\n" % (idx, idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Two-pass replay: legacy then refactored traversal of the SAME list. */\n"
        "    int legacy = legacy_walk_%d(head);\n" % idx +
        "    int refactor = refactor_walk_%d(head);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    if (legacy != refactor) return -1;\n"
        "    return refactor;\n"
        "}\n"
    )
    reasoning = (
        "f_%d excavates %d seed-derived values into a malloc'd singly-linked snapshot list (the recovered "
        "symbol table), then replays it twice: a legacy traversal computing the Horner fold "
        "acc=(acc*%d+v) mod %d and a refactored traversal computing ((acc*%d) mod %d + v mod %d) mod %d. "
        "The two are equal by the distributivity of %% over + and * (ISO C11 6.5.5). The seed is reduced "
        "to [0, %d) first so every node value and every running accumulator stays in [0, %d); the only "
        "product acc*%d < %d*%d < INT_MAX, so per SEI CERT INT32-C no signed overflow occurs for any int "
        "seed. Every node is freed before return, including on the OOM path, per SEI CERT MEM31-C (no "
        "leak). The routine returns the refactored accumulator only when it matches the legacy one (-1 "
        "sentinel otherwise), a behavioral-parity witness; distinct seeds yield distinct folds so the "
        "testbench discriminates against any constant-return stub." %
        (idx, n, base, mod, base, mod, mod, mod, mod, mod, base, base, mod)
    )
    instruction = (
        "Refactor a legacy list traversal while preserving behavior: implement int %s(int seed) that "
        "builds a malloc'd singly-linked snapshot of %d seed-derived values, replays it once with the "
        "legacy Horner fold acc=(acc*%d+v) mod %d and once with the modulus-distributed refactor, frees "
        "the list, verifies the two folds agree, and returns the refactored result (or -1 on mismatch)." %
        (fn, n, base, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _pack(fn, code, reasoning, instruction, seeds, exps):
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


def gen_topic_16_tests(idx, complexity=0):
    """Spec-derived ordinary and signed-int boundary parity probes."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_16(seed, idx, complexity),
            discriminates_because=f"refactor-parity-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_16.gen_tests = gen_topic_16_tests


def gen_topic_16_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for refactor-parity outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_16(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_16(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_16.gen_negatives = gen_topic_16_negatives
