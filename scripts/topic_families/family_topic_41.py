"""Topic family: Undefined Behavior Cartography.

Distinguishing IMPLEMENTATION-DEFINED behavior from UNDEFINED behavior, four
structurally distinct skeletons (complexity 0..3, clamped internally).

The unifying idea ("cartography"): each `f_{idx}` is a CLASSIFIER that maps a
small descriptor of a proposed C operation to a 3-way verdict CODE without ever
performing the dangerous operation:
    0 -> WELL_DEFINED           (fully defined by ISO C11)
    1 -> IMPLEMENTATION_DEFINED  (defined, but result depends on the impl)
    2 -> UNDEFINED_BEHAVIOR      (the operation would be UB; we only classify it)
Descriptor domain preconditions nonnegative shift operands and division
numerators so representability cannot fail; classifier maps only sign/count/zero
hazards encoded by descriptor. It inspects bounded fields only -- it never
shifts, divides, or otherwise invokes the UB it charts.

  complexity 0 -- compact multi-step routine: build a small array of (op, sign,
                  amount) descriptors derived from the seed, classify each into a
                  verdict, and return a folded score = sum(verdict * (i+1)) so the
                  result depends on the whole map, not one cell.
  complexity 1 -- + a pre-processing NORMALIZE pass (clamp the raw shift amount
                  into a canonical band) and a post-processing FILTER pass (count
                  only the UB verdicts), folding two derived quantities.
  complexity 2 -- a richer record: classify into a `struct Verdict {code; weight}`
                  array (weight = a per-region severity), then fold a SECOND
                  computed quantity (the max-severity region index) into the score.
  complexity 3 -- heap + singly-linked list + recursive second pass: push each
                  classified descriptor onto a malloc'd linked list, traverse once
                  to find the dominant (max) verdict code, then recursively sum the
                  weights of nodes whose code equals that dominant code; free all.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed),
scalar int return, discriminating (>=4 asserts, >=2 distinct expected from a
Python oracle that EXACTLY mirrors the C), F6-overflow-safe (verdict codes in
{0,1,2}, weights/amounts bounded by a small modulus, descriptor count capped, no
two-param multiply of unbounded values, accumulators bounded by a small modulus),
and every malloc is paired with free on every path (no leak).
"""

from functools import lru_cache


def family_topic_41(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    n, width, mul, add, amod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, width, mul, add, amod)
    if complexity == 1:
        return _level1(idx, fn, n, width, mul, add, amod)
    if complexity == 2:
        return _level2(idx, fn, n, width, mul, add, amod)
    return _level3(idx, fn, n, width, mul, add, amod)


# --------------------------------------------------------------------------- #
# Shared oracle primitives -- mirror the C bit-for-bit.                        #
# --------------------------------------------------------------------------- #
def _floor_mod(x, m):
    """Floored modulo so Python matches the C ((x%m)+m)%m for any sign."""
    return ((x % m) + m) % m


def _params(idx):
    return 5 + idx % 4, (8, 16, 32)[idx % 3], 1 + idx % 5, idx % 7, 40 + idx % 17


def _descriptor(seed, i, mul, add, amod):
    """Derive (op, sign, amount) for descriptor i. All bounded, no overflow.

    op   in {0,1,2,3} : left-shift, right-shift, divide, remainder.
    sign in {-1,0,1}  : notional sign of the left operand.
    amount in [0, amod): the shift count / divisor magnitude band.
    """
    s = _floor_mod(seed, amod)
    op = (s + i) % 4
    sign = ((s + i) % 3) - 1          # -1, 0, 1
    amount = (s + i * mul + add) % amod
    return op, sign, amount


def _oracle_topic_41(seed, idx, complexity=0):
    """Mirror every definedness-classifier tier."""
    complexity = max(0, min(int(complexity), 3))
    n, width, mul, add, amod = _params(idx)
    verdicts = []
    for i in range(n):
        op, sign, amount = _descriptor(seed, i, mul, add, amod)
        if complexity == 1:
            amount %= 2 * width
        verdicts.append(_classify(op, sign, amount, width))
    if complexity == 0:
        return sum(verdict * (i + 1) for i, verdict in enumerate(verdicts))
    if complexity == 1:
        score = sum(verdict * (i + 1) for i, verdict in enumerate(verdicts))
        return score + 100 * verdicts.count(2)
    weights = [1 if verdict == 0 else 3 if verdict == 1 else 7 for verdict in verdicts]
    if complexity == 2:
        return sum(weights) * 10 + weights.index(max(weights))
    dominant = max(verdicts)
    return dominant * 1000 + sum(
        weight for verdict, weight in zip(verdicts, weights) if verdict == dominant
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(dict.fromkeys((-1, 0, 1, 3, 17, 42, 8, *range(2, 256))))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_41(value, idx, tier) for value in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_41(seed, idx, tier)
                != _oracle_topic_41(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_41(value, idx, tier) for value in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 41 cannot find eight signed witnesses")


def _amount_formula_phrase(mul, add, amod):
    return "amount=(s+i*%d+%d) mod %d" % (mul, add, amod)


def _classify(op, sign, amount, width):
    """3-way verdict for the described operation. Pure boundary inspection.

    Descriptor contract fixes nonnegative shift operands and division numerators
    to safe bounded values; sign < 0 denotes the signed-negative cases below.

    Shifts (op 0,1): count >= width -> UB (6.5.7p3, count out of range).
        Otherwise, for a negative left operand: left-shift is UB (6.5.7p4),
        right-shift is implementation-defined (6.5.7p5). Else well-defined.
    Divide/remainder (op 2,3): amount == 0 -> UB (6.5.5p6, division by zero).
        amount == 1 -> well-defined trivially. Else well-defined.
    (We never perform any shift/divide -- we only read sign/amount.)
    """
    if op == 0 or op == 1:
        if amount >= width:
            return 2
        if sign < 0:
            return 2 if op == 0 else 1
        return 0
    # division / remainder
    if amount == 0:
        return 2
    return 0


# --------------------------------------------------------------------------- #
# Shared C snippet: derive descriptor i into op/sign/amount locals.            #
# --------------------------------------------------------------------------- #
def _emit_descriptor(mul, add, amod):
    return (
        "        int s = (((seed %% %d) + %d) %% %d);\n" % (amod, amod, amod) +
        "        int op = (s + (int)i) %% 4;\n"
        "        int sign = ((s + (int)i) %% 3) - 1;\n"
        "        int amount = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, amod)
    )


def _emit_classify(idx, width):
    """Shared C classifier helper: classify(op, sign, amount) -> 0/1/2."""
    return (
        "/* Chart the verdict for the described op WITHOUT performing it. */\n"
        "static int classify_%d(int op, int sign, int amount) {\n" % idx +
        "    const int width = %d;\n" % width +
        "    if (op == 0 || op == 1) {\n"
        "        if (amount >= width) {\n"
        "            return 2; /* out-of-range shift count is UB (6.5.7p3) */\n"
        "        }\n"
        "        if (sign < 0) {\n"
        "            return op == 0 ? 2 : 1; /* neg left-shift UB; neg right-shift impl-def */\n"
        "        }\n"
        "        return 0;\n"
        "    }\n"
        "    if (amount == 0) {\n"
        "        return 2; /* divide/remainder by zero is UB (6.5.5p6) */\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact: classify each descriptor, fold verdict*(i+1).           #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, width, mul, add, amod):
    formula = _amount_formula_phrase(mul, add, amod)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_41(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _emit_classify(idx, width) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Verdict codes are in {0,1,2}; with n<=8 and weights (i+1)<=8 the\n"
        "       folded score is at most 2*8*8 = 128, so per SEI CERT INT32-C the\n"
        "       int accumulator cannot overflow. */\n"
        "    int score = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_descriptor(mul, add, amod) +
        "        int v = classify_%d(op, sign, amount);\n" % idx +
        "        score += v * ((int)i + 1);\n"
        "    }\n"
        "    return score;\n"
        "}\n"
    )

    reasoning = (
        "f_%d charts the boundary between defined, implementation-defined and undefined "
        "behavior for %d seed-derived operation descriptors using a %d-bit notional operand "
        "width (op in {left-shift, right-shift, divide, remainder}, a notional sign, and a "
        "shift/divisor amount), classifying each "
        "into a verdict code 0=WELL_DEFINED / 1=IMPLEMENTATION_DEFINED / 2=UNDEFINED via "
        "bounded comparisons only -- it NEVER performs the shift or division it describes, so "
        "the classifier itself can invoke none of the UB it maps. Per ISO C11 6.5.7p3 an "
        "out-of-range shift count is undefined, 6.5.7p4/p5 make a negative-operand left-shift "
        "undefined but a negative-operand right-shift implementation-defined, and 6.5.5p6 makes "
        "division or remainder by zero undefined; SEI CERT INT34-C and INT33-C codify guarding "
        "these so the program classifies rather than executes. Every verdict is in {0,1,2}, "
        "descriptor amounts use %s, shift counts are compared against the explicit %d-bit "
        "width, and the folded score sum(v*(i+1)) is at most 2*8*8=128, "
        "so per SEI CERT INT32-C no signed-int overflow is possible. Distinct seeds chart distinct "
        "verdict maps and thus distinct scores, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, width, formula, width)
    )
    instruction = (
        "Implement int %s(int seed): derive %d operation descriptors from the seed using a "
        "%d-bit shift-count bound and descriptor formula %s, classify "
        "each as 0=well-defined, 1=implementation-defined, or 2=undefined behavior WITHOUT "
        "performing the operation, and return the weighted fold sum(verdict*(i+1))." % (fn, n, width, formula)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + normalize pre-pass + filter (count UB) post-pass.              #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, width, mul, add, amod):
    formula = _amount_formula_phrase(mul, add, amod)
    # Normalize: fold raw amount into a canonical band [0, 2*width) so the shift
    # cartography exercises both in-range and out-of-range counts deterministically.
    band = 2 * width

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_41(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "struct Descriptor_%d { int op; int sign; int amount; };\n\n" % idx +
        "/* Pre-pass: fold a raw amount into the canonical band [0, %d). */\n" % band +
        "static int normalize_%d(int amount) {\n" % idx +
        "    return amount %% %d;\n" % band +
        "}\n\n"
        + _emit_classify(idx, width) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Descriptor_%d descriptors[%d];\n" % (idx, n) +
        "    /* True pre-pass: derive and normalize every descriptor first. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_descriptor(mul, add, amod) +
        "        descriptors[i].op = op;\n"
        "        descriptors[i].sign = sign;\n"
        "        descriptors[i].amount = normalize_%d(amount);\n" % idx +
        "    }\n"
        "    /* score <= 2*8*8 = 128; ub_count <= 8 so ub_count*100 <= 800; the int\n"
        "       accumulator stays well under INT_MAX (SEI CERT INT32-C). */\n"
        "    int score = 0;\n"
        "    int ub_count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = classify_%d(descriptors[i].op, descriptors[i].sign, descriptors[i].amount);\n" % idx +
        "        score += v * ((int)i + 1);\n"
        "        if (v == 2) { ++ub_count; } /* post-processing filter */\n"
        "    }\n"
        "    return score + ub_count * 100;\n"
        "}\n"
    )

    reasoning = (
        "f_%d extends the UB cartography map with a two-stage pipeline. A pre-processing pass "
        "normalize folds each seed-derived shift/divisor amount from %s into the canonical band [0, %d) "
        "for a %d-bit notional operand width, so the chart deterministically covers both "
        "in-range and out-of-range shift counts, then "
        "classify maps each descriptor to a verdict 0=WELL_DEFINED / 1=IMPLEMENTATION_DEFINED / "
        "2=UNDEFINED by bounded comparison only -- never performing the operation. Per ISO C11 "
        "6.5.7p3 an out-of-range shift count is undefined, 6.5.7p4/p5 separate the undefined "
        "negative-left-shift from the implementation-defined negative-right-shift, and 6.5.5p6 "
        "makes divide/remainder by zero undefined (SEI CERT INT34-C, INT33-C). A post-processing "
        "filter counts only the UNDEFINED verdicts; the result folds both the weighted score and "
        "100*ub_count. Verdicts are in {0,1,2}, score<=128 and 100*ub_count<=800, so per SEI CERT "
        "INT32-C no signed overflow occurs. Distinct seeds chart distinct maps and distinct "
        "results, so the testbench discriminates against any constant-return stub." % (idx, formula, band, width)
    )
    instruction = (
        "Implement int %s(int seed): derive %d operation descriptors, normalize each amount into "
        "[0, %d) from descriptor formula %s for a %d-bit shift-count bound, classify each as 0/1/2 "
        "(well-defined/implementation-defined/undefined) without performing the operation, then "
        "return sum(verdict*(i+1)) + 100*(number of undefined verdicts)." % (fn, n, band, formula, width)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct Verdict {code, weight} array + max-severity fold.         #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, width, mul, add, amod):
    formula = _amount_formula_phrase(mul, add, amod)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_41(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "struct Verdict_%d {\n" % idx +
        "    int code;   /* 0/1/2 region code */\n"
        "    int weight; /* severity: well=1, impl-def=3, undef=7 */\n"
        "};\n\n"
        + _emit_classify(idx, width) +
        "/* Map a region code to its severity weight. */\n"
        "static int severity_%d(int code) {\n" % idx +
        "    if (code == 2) return 7;\n"
        "    if (code == 1) return 3;\n"
        "    return 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Verdict_%d v[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_descriptor(mul, add, amod) +
        "        int code = classify_%d(op, sign, amount);\n" % idx +
        "        v[i].code = code;\n"
        "        v[i].weight = severity_%d(code);\n" % idx +
        "    }\n"
        "    /* weights<=7 and n<=8 so total_weight<=56; total_weight*10+max_i\n"
        "       <=566, far below INT_MAX (SEI CERT INT32-C). */\n"
        "    int total_weight = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total_weight += v[i].weight;\n"
        "    }\n"
        "    /* Second computed quantity: index of the first max-weight region. */\n"
        "    int max_w = v[0].weight;\n"
        "    int max_i = 0;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        if (v[i].weight > max_w) {\n"
        "            max_w = v[i].weight;\n"
        "            max_i = (int)i;\n"
        "        }\n"
        "    }\n"
        "    return total_weight * 10 + max_i;\n"
        "}\n"
    )

    reasoning = (
        "f_%d records the UB cartography in a richer structure: each of %d seed-derived operation "
        "descriptors from %s is classified using a %d-bit shift-count bound (bounded comparison only, "
        "never performing the operation) into a "
        "struct Verdict holding both the region code 0=WELL_DEFINED / 1=IMPLEMENTATION_DEFINED / "
        "2=UNDEFINED and a per-region severity weight (well=1, impl-def=3, undef=7). Per ISO C11 "
        "6.5.7p3 an out-of-range shift count at or above that %d-bit width is undefined, "
        "6.5.7p4/p5 distinguish the undefined "
        "negative-operand left-shift from the implementation-defined negative-operand right-shift, "
        "and 6.5.5p6 makes divide/remainder by zero undefined (SEI CERT INT34-C, INT33-C). The "
        "result folds a SECOND computed quantity -- the index of the first maximum-severity region "
        "-- into total_weight*10 + max_i. Weights<=7 with n<=8 keep total_weight<=56 and the result "
        "<=566, so per SEI CERT INT32-C no signed overflow occurs. Distinct seeds chart distinct "
        "severity profiles and thus distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, formula, width, width)
    )
    instruction = (
        "Implement int %s(int seed): classify %d seed-derived operation descriptors into a struct "
        "array of {region code, severity weight} from descriptor formula %s using a %d-bit shift-count bound "
        "(well=1, impl-defined=3, undefined=7) without performing the operations, then return "
        "total_weight*10 plus the index of the first maximum-severity region." % (fn, n, formula, width)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + dominant-code scan + recursive weight sum.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, width, mul, add, amod):
    formula = _amount_formula_phrase(mul, add, amod)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_41(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int code;\n"
        "    int weight;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _emit_classify(idx, width) +
        "static int severity_%d(int code) {\n" % idx +
        "    if (code == 2) return 7;\n"
        "    if (code == 1) return 3;\n"
        "    return 1;\n"
        "}\n\n"
        "/* Initialize one arena node linked before the old head. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, struct Node_%d *node, int code, int weight) {\n" % (idx, idx, idx, idx) +
        "    node->code = code;\n"
        "    node->weight = weight;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: dominant (max) region code over the list. */\n"
        "static int dominant_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int best = head->code;\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (p->code > best) best = p->code;\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum weights of nodes whose code == target. */\n"
        "static int sum_weights_%d(const struct Node_%d *head, int target) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_weights_%d(head->next, target);\n" % idx +
        "    if (head->code == target) return head->weight + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_descriptor(mul, add, amod) +
        "        int code = classify_%d(op, sign, amount);\n" % idx +
        "        int weight = severity_%d(code);\n" % idx +
        "        head = push_%d(head, &nodes[i], code, weight);\n" % idx +
        "    }\n"
        "    /* dominant in {0,1,2}; total_weight <= 7*8 = 56; result <= 2056,\n"
        "       far below INT_MAX (SEI CERT INT32-C). */\n"
        "    int dominant = dominant_%d(head);\n" % idx +
        "    int total = sum_weights_%d(head, dominant);\n" % idx +
        "    free(nodes);\n"
        "    return dominant * 1000 + total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d charts the UB map onto a heap-allocated singly-linked list: each of %d seed-derived "
        "operation descriptors from %s is classified using a %d-bit shift-count bound (bounded comparison "
        "only -- the operation is never performed) into a region code 0=WELL_DEFINED / "
        "1=IMPLEMENTATION_DEFINED / 2=UNDEFINED with "
        "a severity weight (well=1, impl-def=3, undef=7) and linked from one malloc'd node arena. Per ISO "
        "C11 6.5.7p3 an out-of-range shift count at or above that %d-bit width is undefined, "
        "6.5.7p4/p5 separate the undefined "
        "negative-operand left-shift from the implementation-defined negative-operand right-shift, "
        "and 6.5.5p6 makes divide/remainder by zero undefined (SEI CERT INT34-C, INT33-C). One "
        "traversal finds the dominant (maximum) region code; a recursive second traversal sums the "
        "weights of nodes in that dominant region; the result is dominant*1000 + that sum. Every "
        "arena malloc is paired with one free per SEI CERT MEM31-C, so "
        "there is no leak. dominant is in {0,1,2} and the summed weight is at most 7*8=56, so per "
        "SEI CERT INT32-C the result <=2056 cannot overflow. Distinct seeds chart distinct dominant "
        "regions and weight sums and thus distinct results, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, formula, width, width)
    )
    instruction = (
        "Implement int %s(int seed): classify %d seed-derived operation descriptors (0/1/2 = "
        "well-defined/implementation-defined/undefined) from descriptor formula %s using a %d-bit shift-count bound without "
        "performing the operations, push each with its severity weight onto a singly-linked list, "
        "find the dominant (max) region code, then return dominant*1000 plus the recursive sum of "
        "the weights of nodes in that dominant region. Free the node arena." % (fn, n, formula, width)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(set(exps)) < 2:
        raise ValueError("topic 41 oracle inputs do not discriminate")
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
        "topic": ("Undefined Behavior Cartography: Distinguishing implementation-defined "
                  "from undefined behavior"),
    }


def gen_topic_41_tests(idx, complexity=0):
    """Spec-derived classifier seeds including signed boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_41(seed, idx, complexity),
            discriminates_because=f"definedness-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_41.gen_tests = gen_topic_41_tests


def gen_topic_41_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for definedness classifications."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_41(idx, complexity)
    seeds = _seeds_for_idx(idx)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_41(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_41.gen_negatives = gen_topic_41_negatives
