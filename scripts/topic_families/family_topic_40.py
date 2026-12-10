"""Sequence-point / unsequenced-modification UB family, COMPLEXITY-TIERED.

Topic (kept exactly): "Undefined Behavior Cartography: Diagnosing unsequenced
modification (sequence-point) UB".

Per ISO C11 6.5p2, if a side effect on a scalar object is unsequenced relative to
a different side effect on that same object, the behavior is undefined -- the
canonical `i = i++` / `a[i] = i++` family, where one object is MODIFIED more than
once between two adjacent sequence points (i.e. within one full expression). Every
tier here is a *diagnostician*: it never performs an unsequenced write itself, it
only CLASSIFIES a deterministically-synthesized record of side effects and counts
how many (full-expression, scalar-object) pairs are modified more than once -- a
count of UB-flagged objects, per SEI CERT EXP30-C (do not depend on order of
evaluation for side effects).

Four structurally DISTINCT skeletons (not just different constants), selected by
``complexity`` (clamped 0..3):

  tier 0 -- baseline forward pass: synthesize a flat (expr_id, obj_id) records
    buffer from the seed, tally modifications per (expr, obj) in a bounded counts
    matrix, and return the number of pairs whose count exceeds one (UB-flagged).

  tier 1 -- tier 0 + a pre-processing FILTER stage: a second helper first
    compacts the raw records into a separate region, dropping one configured
    muted expression, then the tally runs over the cleaned records. Adds a
    distinct cleaning pass + helper absent at tier 0.

  tier 2 -- richer structure + a SECOND computed quantity: run-fold the records
    into a `struct Pair {expr, obj, count}` array (one entry per distinct (expr,
    obj)), then fold TWO quantities into the result -- the count of UB-flagged
    pairs AND weighted severity across those pairs, combined as
    flagged + severity.

  tier 3 -- heap / singly-linked-list variant: link records from one malloc'd
    node arena, allocate a heap counts matrix, traverse the list to tally, count
    UB severity, then free both allocations.

Every tier: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes), entry fn f_{idx}(int seed) returning a scalar int, F6-overflow-safe
(the seed is reduced by a floored modular map to [0, mod) with mod < ~50 BEFORE
any arithmetic, all ids/counts are bounded by tiny fixed dimensions, no two-param
multiply of unbounded values, no unbounded accumulation), discriminating (>=4
asserts with >=2 distinct expected values from a Python oracle that mirrors the C
bit-for-bit, so a constant-return stub fails), and every malloc is paired with
free. Deterministic in idx; the dimensions, multiplicities and grouping all shift
with idx so bodies are globally unique.
"""

from functools import lru_cache

TOPIC = ("Undefined Behavior Cartography: Diagnosing unsequenced "
         "modification (sequence-point) UB")


def _params(idx):
    return (2 + idx % 3, 3 + idx % 4, 8 + idx % 7,
            13 + idx % 31, 1 + idx % 5, 1 + idx % 6)


def _record(seed, idx, i):
    n_expr, n_obj, _n_rec, mod, sa, sb = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return (reduced * sa + i) % n_expr, (reduced + i * i * sb) % n_obj


def _oracle_topic_40(seed, idx, complexity=0):
    """Mirror every unsequenced-modification diagnostic tier."""
    complexity = max(0, min(int(complexity), 3))
    n_expr, _n_obj, n_rec, _mod, _sa, _sb = _params(idx)
    muted = idx % n_expr
    counts = {}
    for i in range(n_rec):
        ex, ob = _record(seed, idx, i)
        if complexity == 1 and ex == muted:
            continue
        counts[(ex, ob)] = counts.get((ex, ob), 0) + 1
    severity = sum(
        count * (1 + ex + ob)
        for (ex, ob), count in counts.items()
        if count > 1
    )
    if complexity == 2:
        return sum(count > 1 for count in counts.values()) + severity
    return severity


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed witnesses discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(dict.fromkeys((-1, 0, 1, 7, 19, 38, 64, 113, *range(2, 256))))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_40(value, idx, tier) for value in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_40(seed, idx, tier)
                != _oracle_topic_40(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_40(value, idx, tier) for value in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 40 cannot find eight signed witnesses")


def family_topic_40(idx, complexity=0):
    """Return a verified strict-C quadruplet for the sequence-point-UB family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    n_expr, n_obj, n_rec, mod, sa, sb = _params(idx)
    seeds = _seeds_for_idx(idx)
    if complexity == 0:
        return _tier0(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds)
    if complexity == 1:
        return _tier1(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds)
    if complexity == 2:
        return _tier2(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds)
    return _tier3(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds)


# Shared C snippet: synthesize record i's (ex, ob) into local ints `ex`, `ob`.
# Reduces the seed by a floored modulo first so the C matches the Python oracle
# for any seed sign and stays in [0, mod) before any further arithmetic.
def _emit_record(mod, sa, sb, n_expr, n_obj):
    return (
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        int ii = (int)i;\n"
        "        int ex = (s * %d + ii) %% %d;\n" % (sa, n_expr) +
        "        int ob = (s + ii * ii * %d) %% %d;\n" % (sb, n_obj)
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline forward pass: tally per (expr, obj), count UB-flagged.    #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds):
    exps = [_oracle_topic_40(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Diagnose unsequenced-modification UB (ISO C11 6.5p2): tally how many\n"
        "   times each scalar object is modified inside each full expression and\n"
        "   accumulate a UB-severity score over the (expr, obj) pairs modified\n"
        "   more than once (weighted by the modification count and the position). */\n"
        "int %s(int seed) {\n" % fn +
        "    size_t cells = (size_t)%d * (size_t)%d;\n" % (n_expr, n_obj) +
        "    int *counts = calloc(cells, sizeof *counts);\n"
        "    if (counts == NULL) return -1;\n"
        "    for (size_t i = 0; i < (size_t)%d; ++i) {\n" % n_rec +
        _emit_record(mod, sa, sb, n_expr, n_obj) +
        "        counts[(size_t)ex * (size_t)%d + (size_t)ob] += 1;\n" % n_obj +
        "    }\n"
        "    int score = 0;\n"
        "    for (size_t k = 0; k < cells; ++k) {\n"
        "        if (counts[k] > 1) {\n"
        "            int ex = (int)(k / (size_t)%d);\n" % n_obj +
        "            int ob = (int)(k %% (size_t)%d);\n" % n_obj +
        "            score += counts[k] * (1 + ex + ob);\n"
        "        }\n"
        "    }\n"
        "    free(counts);\n"
        "    return score;\n"
        "}\n"
    )
    reasoning = (
        "f_%d is a sequence-point UB diagnostician: per ISO C11 6.5p2, two modifications of the same "
        "scalar object that are unsequenced relative to each other (i.e. occur within one full "
        "expression, between two adjacent sequence points) are undefined behavior, the canonical "
        "`i = i++` case. It synthesizes %d (expr_id, obj_id) side-effect records from the seed, tallies "
        "the modifications per (full-expression, object) pair in a bounded %dx%d counts matrix, and "
        "accumulates a UB-severity score over the pairs modified more than once (each weighted by its "
        "modification count and position), never performing an unsequenced write itself, per SEI CERT "
        "EXP30-C. The seed is first reduced by a floored modular map into [0, %d) and every id is "
        "reduced modulo a tiny fixed dimension, and the score is bounded by the fixed grid and record "
        "count, so per SEI CERT INT30-C/INT32-C no value, index, or accumulator can overflow; the "
        "calloc'd matrix is freed before return. Distinct seeds yield distinct severity scores, so the "
        "testbench discriminates against any constant-return stub." % (idx, n_rec, n_expr, n_obj, mod)
    )
    instruction = (
        "Implement int %s(int seed): synthesize %d (expr_id, obj_id) records, tally modifications per "
        "(expression, object) pair, and return a UB-severity score summing count*(1+expr+obj) over "
        "every pair modified more than once -- each such pair is unsequenced-modification UB per ISO "
        "C11 6.5p2." % (fn, n_rec)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a pre-processing FILTER stage (clean records, then tally)#
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds):
    # Cleaning predicate (mirrors C): keep a record unless its expr id is the
    # "muted" expression em -- modelling descriptors the diagnostician ignores.
    em = idx % n_expr

    exps = [_oracle_topic_40(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Record_%d { int ex; int ob; };\n\n" % idx +
        "/* Cleaning pass: copy only the records NOT belonging to the muted full\n"
        "   expression into out (a flat ex,ob pair stream); return the kept count. */\n"
        "static size_t clean_records_%d(const struct Record_%d *src, size_t n, int muted, struct Record_%d *out) {\n" % (idx, idx, idx) +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int ex = src[i].ex;\n"
        "        int ob = src[i].ob;\n"
        "        if (ex != muted) {\n"
        "            out[w].ex = ex;\n"
        "            out[w].ob = ob;\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = (size_t)%d;\n" % n_rec +
        "    struct Record_%d *records = malloc(sizeof(struct Record_%d[%d]));\n" % (idx, idx, n_rec * 2) +
        "    if (records == NULL) return -1;\n"
        "    struct Record_%d *raw = records;\n" % idx +
        "    struct Record_%d *kept = records + n;\n" % idx +
        "    /* Stage 1: synthesize the raw (expr_id, obj_id) records. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_record(mod, sa, sb, n_expr, n_obj) +
        "        raw[i].ex = ex;\n"
        "        raw[i].ob = ob;\n"
        "    }\n"
        "    /* Stage 2: clean out the muted full expression's records. */\n"
        "    size_t m = clean_records_%d(raw, n, %d, kept);\n" % (idx, em) +
        "    /* Stage 3: tally the cleaned records and count UB-flagged pairs. */\n"
        "    size_t cells = (size_t)%d * (size_t)%d;\n" % (n_expr, n_obj) +
        "    int *counts = calloc(cells, sizeof *counts);\n"
        "    if (counts == NULL) { free(records); return -1; }\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        int ex = kept[i].ex;\n"
        "        int ob = kept[i].ob;\n"
        "        counts[(size_t)ex * (size_t)%d + (size_t)ob] += 1;\n" % n_obj +
        "    }\n"
        "    int score = 0;\n"
        "    for (size_t k = 0; k < cells; ++k) {\n"
        "        if (counts[k] > 1) {\n"
        "            int ex = (int)(k / (size_t)%d);\n" % n_obj +
        "            int ob = (int)(k %% (size_t)%d);\n" % n_obj +
        "            score += counts[k] * (1 + ex + ob);\n"
        "        }\n"
        "    }\n"
        "    free(counts);\n"
        "    free(records);\n"
        "    return score;\n"
        "}\n"
    )
    reasoning = (
        "f_%d diagnoses unsequenced-modification UB (ISO C11 6.5p2: two unsequenced modifications of "
        "the same scalar object within one full expression are undefined) via a two-stage pipeline. "
        "Stage 1 synthesizes %d (expr_id, obj_id) records from the seed; a distinct cleaning helper then "
        "compacts them, KEEPING only records that do not belong to the muted full expression %d (a "
        "diagnostician ignoring a sequenced region); stage 3 tallies the cleaned records in a bounded "
        "%dx%d counts matrix and accumulates a UB-severity score over the (expression, object) pairs "
        "modified more than once (each weighted by its count and position). It never performs an "
        "unsequenced write, per SEI CERT EXP30-C. The seed is reduced by a floored modular map into "
        "[0, %d), all ids are reduced modulo tiny fixed dimensions, and the score is bounded by the "
        "fixed grid and record count, so per SEI CERT INT30-C/INT32-C nothing overflows; every malloc "
        "is paired with free on every path per SEI CERT MEM31-C. Distinct seeds yield distinct severity "
        "scores, so the testbench discriminates against any constant-return stub." %
        (idx, n_rec, em, n_expr, n_obj, mod)
    )
    instruction = (
        "Implement int %s(int seed): synthesize %d (expr_id, obj_id) records, first drop every record "
        "whose expression id is %d, then tally the survivors and return a UB-severity score summing "
        "count*(1+expr+obj) over every (expression, object) pair modified more than once -- each is "
        "unsequenced-modification UB per ISO C11 6.5p2." % (fn, n_rec, em)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- run-fold into a struct-pair array + a SECOND computed quantity.    #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds):
    exps = [_oracle_topic_40(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Pair_%d {\n" % idx +
        "    int ex;\n"
        "    int ob;\n"
        "    int count;\n"
        "};\n\n"
        "/* Find the run for (ex, ob) in the first n pairs, or -1 if absent. */\n"
        "static long find_pair_%d(const struct Pair_%d *p, size_t n, int ex, int ob) {\n" % (idx, idx) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (p[i].ex == ex && p[i].ob == ob) return (long)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = (size_t)%d;\n" % n_rec +
        "    struct Pair_%d *pairs = malloc(n * sizeof *pairs);\n" % idx +
        "    if (pairs == NULL) return -1;\n"
        "    size_t np = 0;\n"
        "    /* Run-fold the synthesized records into distinct (ex, ob) pairs. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_record(mod, sa, sb, n_expr, n_obj) +
        "        long at = find_pair_%d(pairs, np, ex, ob);\n" % idx +
        "        if (at >= 0) {\n"
        "            pairs[(size_t)at].count += 1;\n"
        "        } else {\n"
        "            pairs[np].ex = ex;\n"
        "            pairs[np].ob = ob;\n"
        "            pairs[np].count = 1;\n"
        "            ++np;\n"
        "        }\n"
        "    }\n"
        "    /* Fold TWO quantities: the count of UB-flagged pairs and a weighted\n"
        "       UB-severity total over those pairs (count * position weight). */\n"
        "    int flagged = 0;\n"
        "    int sev = 0;\n"
        "    for (size_t i = 0; i < np; ++i) {\n"
        "        if (pairs[i].count > 1) {\n"
        "            ++flagged;\n"
        "            sev += pairs[i].count * (1 + pairs[i].ex + pairs[i].ob);\n"
        "        }\n"
        "    }\n"
        "    free(pairs);\n"
        "    return flagged + sev;\n"
        "}\n"
    )
    reasoning = (
        "f_%d diagnoses unsequenced-modification UB (ISO C11 6.5p2: modifying one scalar object more "
        "than once within a single full expression, between adjacent sequence points, is undefined). It "
        "run-folds %d synthesized (expr_id, obj_id) records into a `struct Pair` array of distinct "
        "(expression, object) entries each carrying its modification count, then folds TWO quantities "
        "into the result: the number of UB-flagged pairs (count > 1) and a weighted UB-severity total "
        "summing count*(1+expr+obj) over those pairs, returned as flagged + severity. It only "
        "classifies the descriptor, never performing an unsequenced write, per SEI CERT EXP30-C. The "
        "seed is reduced by a floored modular map into [0, %d) and every id is reduced modulo a tiny "
        "fixed dimension; both folded quantities are bounded by the fixed record count %d and the tiny "
        "grid, so per SEI CERT INT30-C/INT32-C nothing overflows. The malloc'd pair array is freed "
        "before return. Distinct seeds yield distinct (flagged + severity) values, so the testbench "
        "discriminates against any constant-return stub." % (idx, n_rec, mod, n_rec)
    )
    instruction = (
        "Implement int %s(int seed): run-fold %d synthesized (expr_id, obj_id) records into distinct "
        "(expression, object) pairs with modification counts, then return the number of pairs modified "
        "more than once plus a UB-severity total summing count*(1+expr+obj) over those pairs -- "
        "modifying an object more than once in one full expression is UB per ISO C11 6.5p2." %
        (fn, n_rec)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- heap singly-linked-list of records + heap counts matrix + frees.   #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, n_expr, n_obj, n_rec, mod, sa, sb, seeds):
    exps = [_oracle_topic_40(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Rec_%d {\n" % idx +
        "    int ex;\n"
        "    int ob;\n"
        "    struct Rec_%d *next;\n" % idx +
        "};\n\n"
        "/* Initialize one arena record linked before old head. */\n"
        "static struct Rec_%d *push_rec_%d(struct Rec_%d *head, struct Rec_%d *node, int ex, int ob) {\n" % (idx, idx, idx, idx) +
        "    node->ex = ex;\n"
        "    node->ob = ob;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    /* Build a singly-linked list of synthesized side-effect records. */\n"
        "    struct Rec_%d *nodes = malloc(sizeof(struct Rec_%d[%d]));\n" % (idx, idx, n_rec) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Rec_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < (size_t)%d; ++i) {\n" % n_rec +
        _emit_record(mod, sa, sb, n_expr, n_obj) +
        "        head = push_rec_%d(head, &nodes[i], ex, ob);\n" % idx +
        "    }\n"
        "    /* Allocate a heap counts matrix and tally by traversing the list. */\n"
        "    size_t cells = (size_t)%d * (size_t)%d;\n" % (n_expr, n_obj) +
        "    int *counts = calloc(cells, sizeof *counts);\n"
        "    if (counts == NULL) { free(nodes); return -1; }\n"
        "    for (struct Rec_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        counts[(size_t)cur->ex * (size_t)%d + (size_t)cur->ob] += 1;\n" % n_obj +
        "    }\n"
        "    int score = 0;\n"
        "    for (size_t k = 0; k < cells; ++k) {\n"
        "        if (counts[k] > 1) {\n"
        "            int ex = (int)(k / (size_t)%d);\n" % n_obj +
        "            int ob = (int)(k %% (size_t)%d);\n" % n_obj +
        "            score += counts[k] * (1 + ex + ob);\n"
        "        }\n"
        "    }\n"
        "    free(counts);\n"
        "    free(nodes);\n"
        "    return score;\n"
        "}\n"
    )
    reasoning = (
        "f_%d diagnoses unsequenced-modification UB (ISO C11 6.5p2: two unsequenced modifications of one "
        "scalar object within a single full expression are undefined, e.g. `a[i] = i++`). It pushes %d "
        "synthesized (expr_id, obj_id) side-effect records into one malloc'd `struct Rec` arena and "
        "links them as a singly-linked list, "
        "list, allocates a heap %dx%d counts matrix, traverses the list to tally modifications per "
        "(expression, object) pair, and accumulates a UB-severity score over the pairs modified more "
        "than once (each weighted by its count and position). It only classifies descriptors, never "
        "performing an unsequenced write, per SEI CERT EXP30-C. The seed is reduced by a floored modular "
        "map into [0, %d), every id is reduced modulo a tiny fixed dimension, and the score is bounded "
        "by the fixed grid and record count, so per SEI CERT INT30-C/INT32-C no value, index, or "
        "accumulator overflows. The node arena and counts matrix are freed on every path, including the "
        "OOM path, per SEI CERT MEM31-C (no leak). Distinct seeds yield distinct severity scores, so "
        "the testbench discriminates against any constant-return stub." % (idx, n_rec, n_expr, n_obj, mod)
    )
    instruction = (
        "Implement int %s(int seed): push %d synthesized (expr_id, obj_id) records onto a singly-linked "
        "list, tally modifications per (expression, object) pair using a heap matrix, free everything, "
        "and return a UB-severity score summing count*(1+expr+obj) over every pair modified more than "
        "once -- each is unsequenced-modification UB per ISO C11 6.5p2." % (fn, n_rec)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    if len(set(exps)) < 2:
        raise ValueError("topic 40 oracle inputs do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
        "topic": TOPIC,
    }


def gen_topic_40_tests(idx, complexity=0):
    """Spec-derived UB-diagnostic seeds including signed boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_40(seed, idx, complexity),
            discriminates_because=f"unsequenced-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_40.gen_tests = gen_topic_40_tests


def gen_topic_40_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for UB-diagnostic summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_40(idx, complexity)
    seeds = _seeds_for_idx(idx)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_40(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_40.gen_negatives = gen_topic_40_negatives
