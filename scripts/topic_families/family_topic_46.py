"""Type System & Integer Semantics: Implicit conversion hazards (the Essential
Type Model), COMPLEXITY-TIERED into four structurally distinct skeletons
(complexity 0..3, clamped internally).

The MISRA "essential type model" classifies an implicit conversion of a signed
value into an unsigned destination of N bits as one of three hazard classes,
mirroring ISO C11 6.3.1.3:
    0 -> value-preserving (x non-negative and x <= 2^N - 1)
    1 -> sign-change hazard (x negative: would wrap modulo 2^N, 6.3.1.3p2)
    2 -> truncation hazard  (x non-negative but x > 2^N - 1, 6.3.1.3p3)
Each level CLASSIFIES values WITHOUT performing the lossy conversion: the
destination max is materialized in a WIDER unsigned long long domain and the
comparison happens there, so the classification is pure in-range arithmetic with
no UB and no implementation-defined wrap (SEI CERT INT31-C).

Per index, the seed is reduced by a small modulus `mod` (7..11) and each of the
n sample values sweeps a band that straddles the negative pole, the in-range
region, and the over-max pole, so the per-position hazard CODES genuinely change
as the seed changes -- the testbench therefore pins several distinct outputs and
a constant-return stub fails. Every value stays in a tiny bounded window and the
seed is reduced BEFORE any arithmetic, so the forced-edge (F6) battery -- which
feeds the entry point amplifying boundaries such as 46341 -- cannot provoke any
overflow.

  Level 0 -- compact baseline: build an array of seed-derived signed values that
    straddle the conversion boundaries, classify each against an N-bit unsigned
    destination, and accumulate the per-position hazard codes into a base-4
    POSITIONAL hazard SIGNATURE. A static classifier helper + the entry point;
    single forward pass.

  Level 1 -- + a pre-filter and a position-weighted post stage: a first pass
    keeps only values that pass an essential-ness predicate, a second pass
    classifies the kept values, and a third pass returns a POSITION-WEIGHTED
    hazard score (hazard_code * (kept_index + 1)). A predicate helper and a
    two-extra-stage pipeline absent at level 0.

  Level 2 -- struct-record array + a second folded quantity: classify each value
    into a `struct Sample {long value; int hazard;}` record, then fold TWO
    quantities into the result -- a base-4 positional hazard signature PLUS the
    count of DISTINCT hazard classes present (times a large constant), so both
    the per-position pattern and the class diversity shape the scalar. A record
    type and a richer multi-quantity reduction.

  Level 3 -- heap singly-linked node list + two traversals + recursion: build
    one exact node arena, link records (value + classified hazard) onto a list,
    traverse once to derive the integer-mean hazard threshold, then recursively
    fold a threshold-gated positional signature. A pointer-linked structure,
    one allocation, a recursive accumulator, and one free.

Every level is self-complete warning-clean ISO C11 under
gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer and clean under
ASan/UBSan, returns a scalar int from f_{idx}(int seed), discriminates on seed
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C), is F6-overflow-safe (the seed is reduced by a floored modulo,
all classification happens in a wide unsigned long long domain, signature/score
weights are small compile-time constants over a fixed small count), and frees
its allocation on every owning path.
"""

from functools import lru_cache


_TOPIC = "Type System & Integer Semantics: Implicit conversion hazards (the Essential Type Model)"


def _params(idx):
    """Return deterministic family constants shared by C and Python oracles."""
    width = [8, 16][idx % 2]
    dest_max = (1 << width) - 1
    n = 6 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 13
    mod = 7 + (idx % 5)
    half = mod // 2
    scale = (dest_max + 30) // (half if half else 1)
    return width, dest_max, n, mul, add, mod, half, scale


def _value_at(seed, i, *, mul, add, mod, half, scale):
    sr = ((seed % mod) + mod) % mod
    t = (sr + i * mul + add) % mod
    return (t - half) * scale


def _oracle_topic_46(seed, idx, complexity=0):
    """Mirror all four bounded C computations without transient structures."""
    complexity = max(0, min(int(complexity), 3))
    _, dest_max, n, mul, add, mod, half, scale = _params(idx)
    values = [
        _value_at(seed, i, mul=mul, add=add, mod=mod, half=half, scale=scale)
        for i in range(n)
    ]
    hazards = [_classify_py(value, dest_max) for value in values]
    if complexity == 0:
        acc = 0
        for hazard in hazards:
            acc = acc * 4 + hazard
        return acc
    if complexity == 1:
        sr = ((seed % mod) + mod) % mod
        acc = 0
        for i, hazard in enumerate(hazards):
            t = (sr + i * mul + add) % mod
            acc = acc * 4 + (hazard + 1 if t % 2 == 1 else 0)
        return acc
    if complexity == 2:
        sig = 0
        for hazard in hazards:
            sig = sig * 4 + hazard
        return len(set(hazards)) * 1000000 + sig
    reversed_hazards = hazards[::-1]
    threshold = sum(reversed_hazards) // len(reversed_hazards)
    acc = 0
    for hazard in reversed_hazards:
        acc = acc * 4 + (hazard + 1 if hazard >= threshold else 0)
    return acc


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_46(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_46(seed, idx, tier)
                != _oracle_topic_46(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_46(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 46 cannot find eight signed seeds")


def family_topic_46(idx, complexity=0):
    """Return a verified strict-C quadruplet for the essential-type-model family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct code
        skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Destination unsigned width in bits: pick among 8/16 deterministically.
    # (32 is intentionally excluded: an over-max value ~4.29e9 exceeds `long` on
    # ILP32/LLP64 targets, so the literal would be non-portable. 8/16 keep every
    # value within `long` on all platforms while exercising BOTH the sign-change
    # and the truncation hazard.)
    width, dest_max, n, mul, add, mod, half, scale = _params(idx)
    # Scale maps a band index t-half in [-half, half] to a value that overshoots
    # BOTH the negative pole and the over-max pole, so all three hazard classes
    # are reachable. Values stay tiny (<= ~(dest_max+30)), far inside `int`/`long`.
    seeds = _seeds_for_idx(idx)

    common = dict(fn=fn, idx=idx, n=n, mul=mul, add=add, mod=mod, half=half,
                  scale=scale, dest_max=dest_max, width=width, seeds=seeds)

    if complexity == 0:
        return _level0(**common)
    if complexity == 1:
        return _level1(**common)
    if complexity == 2:
        return _level2(**common)
    return _level3(**common)


# --------------------------------------------------------------------------- #
# Shared building blocks.                                                      #
# --------------------------------------------------------------------------- #
def _classify_py(value, dest_max):
    """Python oracle mirroring the C classifier bit-for-bit."""
    if value < 0:
        return 1                    # sign-change hazard
    if value > dest_max:
        return 2                    # truncation hazard
    return 0                        # value-preserving


def _emit_value_expr(mod, mul, add, half, scale):
    """C expression for value i of the sweep (floored seed reduction first).

    (((((seed % mod) + mod) % mod) + i*mul + add) % mod - half) * scale
    """
    return ("((long)((long)(((((seed %% %d) + %d) %% %d) + (int)i * %d + %d) %% %d) "
            "- %d) * %dL)" % (mod, mod, mod, mul, add, mod, half, scale))


def _classify_helper_c(idx, dest_max, width):
    """A static essential-type-model classifier: 0 safe / 1 sign-change / 2 trunc.

    The destination max is compared in a WIDER unsigned long long domain, so the
    lossy narrowing conversion itself is never performed (SEI CERT INT31-C)."""
    return (
        "/* Essential-type-model hazard of converting v into a %d-bit unsigned\n"
        "   destination, classified in a wider domain so no wrap/truncation occurs. */\n"
        "static int classify_%d(long v) {\n"
        "    if (v < 0L) {\n"
        "        return 1;\n"
        "    }\n"
        "    unsigned long long dest_max = %dULL;\n"
        "    unsigned long long w = (unsigned long long)v;\n"
        "    if (w > dest_max) {\n"
        "        return 2;\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
    ) % (width, idx, dest_max)


def _pack(fn, seeds, exps, code, reasoning, instruction):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 46 oracle seeds do not discriminate")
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


# --------------------------------------------------------------------------- #
# Level 0 -- compact baseline: classify each value, accumulate a base-4 sig.   #
# --------------------------------------------------------------------------- #
def _level0(fn, idx, n, mul, add, mod, half, scale, dest_max, width, seeds):
    exps = [_oracle_topic_46(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _classify_helper_c(idx, dest_max, width) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long v = %s;\n" % _emit_value_expr(mod, mul, add, half, scale) +
        "        int h = classify_%d(v);\n" % idx +
        "        acc = acc * 4 + h;\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d sweeps %d seed-derived signed values that straddle the conversion "
        "boundaries (the seed is first reduced by a floored modulo so per SEI CERT "
        "INT30-C/INT32-C no input -- including the F6 forced-edge amplifying "
        "boundaries -- can overflow), and for each value classifies the MISRA "
        "essential-type-model hazard of an implicit conversion into a %d-bit "
        "unsigned destination: per ISO C11 6.3.1.3p2 a negative source would wrap "
        "modulo 2^N (sign-change, code 1), and per 6.3.1.3p3 a non-negative source "
        "exceeding %d would truncate (code 2). The classifier compares in a WIDER "
        "unsigned long long domain so the lossy conversion is never performed (SEI "
        "CERT INT31-C). The per-position codes (each 0..2) are folded into a base-4 "
        "positional signature; with at most 9 positions the signature is bounded by "
        "4^9 = 262144 and cannot overflow. Distinct seeds yield distinct code "
        "patterns and thus distinct signatures, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, width, dest_max)
    )
    instruction = (
        "Implement int %s(int seed): build %d signed values (value i = "
        "(((seed%%%d)+%d)%%%d + i*%d + %d)%%%d reduced, minus %d, times %d), "
        "classify each as the essential-type-model hazard of an implicit conversion "
        "into a %d-bit unsigned destination (0 safe, 1 negative/sign-change, 2 "
        "over-max/truncation) WITHOUT performing the conversion, and fold the codes "
        "left-to-right as acc = acc*4 + code; return acc."
        % (fn, n, mod, mod, mod, mul, add, mod, half, scale, width)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter (build flag+value arrays) + classify + gated fold.     #
# --------------------------------------------------------------------------- #
def _level1(fn, idx, n, mul, add, mod, half, scale, dest_max, width, seeds):
    exps = [_oracle_topic_46(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _classify_helper_c(idx, dest_max, width) +
        "/* Essential-ness predicate: keep value i iff its band index t is odd. */\n"
        "static int keep_%d(int t) {\n" % idx +
        "    return (t %% 2) == 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    long vals[%d];\n" % n +
        "    int flags[%d];\n" % n +
        "    /* Stage 1: build parallel value + keep-flag arrays. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int t = (int)(((((seed %% %d) + %d) %% %d) + (int)i * %d + %d) %% %d);\n"
        % (mod, mod, mod, mul, add, mod) +
        "        vals[i] = (long)(t - %d) * %dL;\n" % (half, scale) +
        "        flags[i] = keep_%d(t);\n" % idx +
        "    }\n"
        "    /* Stages 2 & 3: classify each value and fold a kept-gated base-4 signature. */\n"
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int contrib = flags[i] ? (classify_%d(vals[i]) + 1) : 0;\n" % idx +
        "        acc = acc * 4 + contrib;\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a three-stage pipeline over %d seed-derived signed values (the "
        "seed is first reduced by a floored modulo so per SEI CERT INT30-C/INT32-C "
        "no input, including the F6 forced-edge boundaries, can overflow). Stage 1 "
        "builds parallel value and keep-flag arrays, the flag set by an essential-"
        "ness predicate (odd band index, ISO C11 6.5.5 modular arithmetic). Stage 2 "
        "classifies each value's MISRA essential-type-model conversion hazard into a "
        "%d-bit unsigned destination -- per ISO C11 6.3.1.3 a negative source wraps "
        "(code 1) and an over-max source truncates (code 2) -- comparing in a WIDER "
        "unsigned long long domain so the lossy conversion is never performed (SEI "
        "CERT INT31-C). Stage 3 folds a base-4 positional signature over all "
        "positions: a kept position contributes (hazard+1), a dropped position 0, so "
        "both the filter decision and the hazard shape the result. With at most 9 "
        "positions the signature is bounded by 4^9 = 262144 and cannot overflow. "
        "Distinct seeds change both which positions are kept and their hazards, "
        "yielding distinct signatures, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, width)
    )
    instruction = (
        "Implement int %s(int seed): build %d signed values via band index t = "
        "(((seed%%%d)+%d)%%%d + i*%d + %d)%%%d with value = (t-%d)*%d, mark each "
        "position kept iff t is ODD, classify each value's essential-type-model "
        "hazard of an implicit conversion into a %d-bit unsigned destination (0/1/2 "
        "without performing the conversion), then fold a base-4 signature over all "
        "positions where a kept position contributes (hazard+1) and a dropped "
        "position contributes 0 (acc = acc*4 + contrib); return acc."
        % (fn, n, mod, mod, mod, mul, add, mod, half, scale, width)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-record array + multi-quantity folded reduction.           #
# --------------------------------------------------------------------------- #
def _level2(fn, idx, n, mul, add, mod, half, scale, dest_max, width, seeds):
    exps = [_oracle_topic_46(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Sample_%d {\n" % idx +
        "    long value;\n"
        "    int hazard;\n"
        "};\n\n"
        + _classify_helper_c(idx, dest_max, width) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Sample_%d recs[%d];\n" % (idx, n) +
        "    /* Build the record array, classifying each value as we go. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        recs[i].value = %s;\n" % _emit_value_expr(mod, mul, add, half, scale) +
        "        recs[i].hazard = classify_%d(recs[i].value);\n" % idx +
        "    }\n"
        "    /* Fold TWO quantities: a base-4 positional signature + class diversity. */\n"
        "    int sig = 0;\n"
        "    int seen[3] = {0, 0, 0};\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int h = recs[i].hazard;\n"
        "        sig = sig * 4 + h;\n"
        "        seen[h] = 1;\n"
        "    }\n"
        "    int distinct = seen[0] + seen[1] + seen[2];\n"
        "    return distinct * 1000000 + sig;\n"
        "}\n"
    )
    reasoning = (
        "f_%d classifies %d seed-derived signed values (the seed is first reduced "
        "by a floored modulo so per SEI CERT INT30-C/INT32-C no input, including "
        "the F6 forced-edge boundaries, can overflow) into a `struct Sample` record "
        "array holding the value and its MISRA essential-type-model conversion "
        "hazard into a %d-bit unsigned destination: per ISO C11 6.3.1.3 a negative "
        "source wraps (code 1) and an over-max source truncates (code 2), "
        "classified in a WIDER unsigned long long domain so the lossy conversion is "
        "never performed (SEI CERT INT31-C). It then folds TWO quantities into one "
        "scalar -- a base-4 positional hazard signature (bounded by 4^9 = 262144) "
        "plus the count of distinct hazard classes present scaled by 1000000 (so "
        "the two fields never collide) -- both bounded by small compile-time "
        "factors, so the result cannot overflow. Distinct seeds yield distinct "
        "signatures, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, width)
    )
    instruction = (
        "Implement int %s(int seed): build %d signed values (value i = "
        "(((seed%%%d)+%d)%%%d + i*%d + %d)%%%d reduced, minus %d, times %d), "
        "classify each into a struct record holding (value, essential-type-model "
        "hazard for a %d-bit unsigned destination: 0/1/2 without performing the "
        "conversion), fold the codes left-to-right into a base-4 signature sig = "
        "sig*4 + code, and return distinct_hazard_classes*1000000 + sig."
        % (fn, n, mod, mod, mod, mul, add, mod, half, scale, width)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two traversals + recursive accumulator.       #
# --------------------------------------------------------------------------- #
def _level3(fn, idx, n, mul, add, mod, half, scale, dest_max, width, seeds):
    exps = [_oracle_topic_46(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    long value;\n"
        "    int hazard;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _classify_helper_c(idx, dest_max, width) +
        "/* Traversal 1: integer mean of the node hazard codes (0 if empty). */\n"
        "static int mean_hazard_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->hazard;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): fold a base-4 signature head-first, where a node\n"
        "   with hazard >= thresh contributes (hazard+1) and one below it contributes 0. */\n"
        "static int sig_ge_%d(const struct Node_%d *head, int thresh, int acc) {\n" % (idx, idx) +
        "    if (head == NULL) {\n"
        "        return acc;\n"
        "    }\n"
        "    int contrib = (head->hazard >= thresh) ? (head->hazard + 1) : 0;\n"
        "    return sig_ge_%d(head->next, thresh, acc * 4 + contrib);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *nodes = malloc(n * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) {\n"
        "        return -1;\n"
        "    }\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long v = %s;\n" % _emit_value_expr(mod, mul, add, half, scale) +
        "        nodes[i].value = v;\n"
        "        nodes[i].hazard = classify_%d(v);\n" % idx +
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    int thresh = mean_hazard_%d(head);\n" % idx +
        "    int acc = sig_ge_%d(head, thresh, 0);\n" % idx +
        "    free(nodes);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d seed-derived signed values that straddle the conversion "
        "boundaries (the seed is first reduced by a floored modulo so per SEI CERT "
        "INT30-C/INT32-C no input, including the F6 forced-edge boundaries, can "
        "overflow) into one exact malloc'd arena of `struct Node` records, each storing the value and "
        "its MISRA essential-type-model conversion hazard into a %d-bit unsigned "
        "destination -- per ISO C11 6.3.1.3 a negative source wraps (code 1) and an "
        "over-max source truncates (code 2), classified in a WIDER unsigned long "
        "long domain so the lossy conversion is never performed (SEI CERT INT31-C). "
        "It then makes two traversals: traversal 1 totals the hazard codes (ISO C11 "
        "6.5.6 additive ops) to derive the integer-mean threshold, and a RECURSIVE "
        "traversal 2 folds a base-4 positional signature head-first, where a node "
        "whose hazard code is at least the threshold contributes (hazard+1) and one "
        "below it contributes 0. With at most 9 nodes the signature is bounded by "
        "4^9 = 262144, so nothing can overflow. The arena is freed before return "
        "per SEI CERT MEM31-C; allocation failure returns before ownership exists. Distinct seeds yield "
        "distinct hazard patterns, thresholds and signatures, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, width)
    )
    instruction = (
        "Implement int %s(int seed): build %d signed values (value i = "
        "(((seed%%%d)+%d)%%%d + i*%d + %d)%%%d reduced, minus %d, times %d), push "
        "each onto a singly-linked list as a node holding (value, essential-type-"
        "model hazard for a %d-bit unsigned destination: 0/1/2 without performing "
        "the conversion) in one exact node arena, compute the integer mean of the node hazard codes, then "
        "recursively fold a base-4 signature head-first where a node with hazard >= "
        "that mean contributes (hazard+1) and one below it contributes 0 (acc = "
        "acc*4 + contrib); return acc." % (fn, n, mod, mod, mod, mul, add, mod, half, scale, width)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


def gen_topic_46_tests(idx, complexity=0):
    """Spec-derived seeds spanning signed-int bounds and hazard patterns."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_46(seed, idx, complexity),
            discriminates_because=f"essential-type-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_46.gen_tests = gen_topic_46_tests


def gen_topic_46_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for essential-type classification."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_46(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_46(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_46.gen_negatives = gen_topic_46_negatives
