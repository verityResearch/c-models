"""Candidate-template family for strict-C generator.

Topic: "Undefined Behavior Cartography: Spotting use-of-uninitialized-value paths"

f_{idx}(int seed) performs a *definite-assignment* analysis over a synthetic
basic block of operations derived deterministically from the seed. Each
operation either DEFINES a variable (writes a value) or USES (reads) a variable.
The function tracks which variables are definitely-initialized; a USE that
references a slot which has not yet been DEFINED identifies a
use-of-uninitialized-value path -- the very UB the C standard leaves undefined
when an automatic object with indeterminate value is read (ISO C11 6.3.2.1p2 /
6.7.9, SEI CERT EXP33-C). The function CLASSIFIES whether such a read would
occur; it never reads an indeterminate object itself (every C object below is
given a determinate value first).

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally):

  Level 0 -- baseline bitset scan: synthesize an op buffer from the seed, walk
    it once tracking a `defined` bitset, return the 0-based index of the FIRST
    use-of-uninitialized slot, or -1 when every use is initialized. One forward
    pass over a stack array.

  Level 1 -- normalize THEN scan: a pre-processing helper rewrites the raw op
    stream (collapsing redundant re-DEFINEs of an already-defined slot into
    no-ops) into a canonical stream, then the bitset scan runs over the
    canonical stream. Adds a distinct transform stage + a second helper.

  Level 2 -- struct-record array + two folded quantities: parse ops into a
    `struct Op {int kind; int var; int flagged;}` record array, run the scan
    marking each offending USE, then fold TWO quantities into one scalar -- the
    first-offence index and the count of distinct slots ever read uninitialized
    -- via result = first_index * 100 + distinct_uninit (both small, bounded).

  Level 3 -- heap linked-list + recursion + free walk: build the op stream as a
    malloc'd singly-linked list, run the definite-assignment scan iteratively to
    locate the first offence, then a recursive traversal counts the remaining
    offending USEs after that point; fold both into one scalar. Every node is
    freed on every path.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed),
scalar int return, discriminates on seed (>=3 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C), and is F6-overflow-safe
(slot indices bounded to [0, 32) by a small modular map, op counts capped at a
small fixed bound, the only multiply is by a compile-time constant 100 over a
value < 200, no unbounded accumulation), with every malloc freed.
"""

# Op encoding shared by C and the Python reference:
#   kind 0 => DEFINE slot var; kind 1 => USE slot var.
# Slots are small non-negative ints in [0, SLOTS).

SLOTS = 4  # bitset width used by the synthetic programs (< 32, so 1u << slot is fine)


def _program_for(idx, seed):
    """Deterministic synthetic op-list (kind, var) from (idx, seed).

    kind 0 = DEFINE, kind 1 = USE. Slots are kept in [0, SLOTS). The kind
    pattern and the slot pattern are driven by TWO independent seed-rotated
    streams, so the DEFINE of a slot may land before or after a USE of the same
    slot depending on the seed -- this decoupling makes the index of the first
    use-of-uninitialized path vary richly across seeds (>= 2 distinct values),
    instead of every slot always being defined one step before its use.
    """
    # Bounded, sign-safe seed in [0, 64).
    s = ((seed % 64) + 64) % 64
    n = 6 + (idx % 4)                 # 6..9 ops
    ks = 1 + (idx % 3)               # kind-stream step
    vs = 1 + (idx % 2)               # slot-stream step
    ops = []
    for i in range(n):
        # Kind: a seed-rotated 3-periodic pattern -> two USEs then a DEFINE etc.,
        # so USEs are NOT always preceded by the matching DEFINE.
        kind = 0 if (((s + i * ks) % 3) == 0) else 1
        # Slot: an independent seed-rotated stream over a small range, so the
        # same slot recurs and its define/use ordering shifts with the seed.
        slot = (s * vs + i) % SLOTS
        ops.append((kind, slot))
    return ops


def _oracle_topic_39(seed, idx, complexity=0):
    """Tier-specific definite-assignment oracle shared by tests and output."""
    complexity = max(0, min(int(complexity), 3))
    ops = _program_for(idx, seed)
    defined = 0
    first = -1
    seen_uninit = 0
    extra = 0
    for i, (kind, slot) in enumerate(ops):
        if kind == 0:
            defined |= (1 << slot)
        elif (defined & (1 << slot)) == 0:
            if first < 0:
                first = i
            seen_uninit |= (1 << slot)
            if i > first:
                extra += 1
            if complexity < 2:
                return first
    if complexity == 2:
        return (first + 1) * 100 + seen_uninit.bit_count()
    if complexity == 3:
        return (first + 1) * 100 + extra
    return first


def family_topic_39(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


# Seeds chosen so each level's oracle yields >= 2 distinct expected values.
_SEEDS = [0, 3, 17, 42, 8]

_TOPIC = "Undefined Behavior Cartography: Spotting use-of-uninitialized-value paths"


# Shared C snippet: synthesize the op stream into kind[] / var[] arrays from seed.
# Mirrors _program_for EXACTLY.
def _emit_synth_loop(idx, n_expr, indent="    "):
    ks = 1 + (idx % 3)
    vs = 1 + (idx % 2)
    return (
        indent + "int s = ((seed % 64) + 64) % 64;\n"
        + indent + "for (size_t i = 0; i < %s; ++i) {\n" % n_expr
        + indent + "    int k = ((s + (int)i * %d) %% 3) == 0 ? 0 : 1;\n" % ks
        + indent + "    int slot = (s * %d + (int)i) %% %d;\n" % (vs, SLOTS)
        + indent + "    kind[i] = k;\n"
        + indent + "    var[i] = slot;\n"
        + indent + "}\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: synthesize op buffer, single bitset scan.              #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n = 6 + (idx % 4)

    def ref(seed):
        return _oracle_topic_39(seed, idx, 0)

    exps = [ref(s) for s in _SEEDS]
    code = (
        "#include <stddef.h>\n\n"
        "/* Definite-assignment scan: returns the 0-based index of the first USE\n"
        " * of a not-yet-DEFINED slot, or -1 if every use is initialized. We never\n"
        " * read an indeterminate object; we CLASSIFY whether such a read occurs. */\n"
        "int %s(int seed) {\n" % fn
        + "    int kind[%d];\n" % n
        + "    int var[%d];\n" % n
        + _emit_synth_loop(idx, "%d" % n)
        + "    unsigned int defined = 0u;   /* bitset of definitely-initialized slots */\n"
        + "    for (size_t i = 0; i < %d; ++i) {\n" % n
        + "        unsigned int mask = 1u << (unsigned)var[i];\n"
        + "        if (kind[i] == 0) {\n"
        + "            defined |= mask;\n"
        + "        } else if ((defined & mask) == 0u) {\n"
        + "            return (int)i;   /* use before definition: UB path located */\n"
        + "        }\n"
        + "    }\n"
        + "    return -1;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d synthesizes a %d-op definite-assignment trace from the seed and walks it once "
        "tracking a `defined` bitset, returning the index of the first USE of a not-yet-DEFINED "
        "slot (or -1). Reading an automatic object with indeterminate value is undefined behavior "
        "per ISO C11 6.3.2.1p2 / 6.7.9, and SEI CERT EXP33-C forbids reading uninitialized memory; "
        "this routine CLASSIFIES that hazard without performing the offending read. Slot indices are "
        "reduced mod %d so `1u << var[i]` stays well within unsigned int (no shift past width, no "
        "overflow per SEI CERT INT34-C); the loop count is the fixed bound %d, so no accumulation can "
        "overflow. Distinct seeds reach the first offending use at distinct indices, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, SLOTS, n)
    )
    instruction = (
        "Implement int %s(int seed): synthesize a %d-operation define/use trace from the seed and "
        "perform a definite-assignment scan, returning the 0-based index of the first use of a slot "
        "that has not yet been defined, or -1 if every use is initialized." % (fn, n)
    )
    return _pack(fn, code, reasoning, instruction, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- normalize THEN scan: a transform stage collapses redundant       #
# re-DEFINEs of an already-defined slot into no-ops before the scan.          #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n = 6 + (idx % 4)

    def ref(seed):
        return _oracle_topic_39(seed, idx, 1)

    exps = [ref(s) for s in _SEEDS]
    code = (
        "#include <stddef.h>\n\n"
        "/* Normalize the raw op stream (collapse redundant re-DEFINEs into no-ops),\n"
        " * then run the definite-assignment scan. kind: 0 DEFINE, 1 USE, 2 NO-OP. */\n"
        "static void normalize_%d(int *kind, const int *var, size_t n) {\n" % idx
        + "    unsigned int seen = 0u;\n"
        + "    for (size_t i = 0; i < n; ++i) {\n"
        + "        if (kind[i] == 0) {\n"
        + "            unsigned int mask = 1u << (unsigned)var[i];\n"
        + "            if (seen & mask) {\n"
        + "                kind[i] = 2;   /* redundant re-define -> no-op */\n"
        + "            } else {\n"
        + "                seen |= mask;\n"
        + "            }\n"
        + "        }\n"
        + "    }\n"
        + "}\n\n"
        "int %s(int seed) {\n" % fn
        + "    int kind[%d];\n" % n
        + "    int var[%d];\n" % n
        + _emit_synth_loop(idx, "%d" % n)
        + "    normalize_%d(kind, var, %d);\n" % (idx, n)
        + "    unsigned int defined = 0u;\n"
        + "    for (size_t i = 0; i < %d; ++i) {\n" % n
        + "        if (kind[i] == 2) continue;   /* no-op */\n"
        + "        unsigned int mask = 1u << (unsigned)var[i];\n"
        + "        if (kind[i] == 0) {\n"
        + "            defined |= mask;\n"
        + "        } else if ((defined & mask) == 0u) {\n"
        + "            return (int)i;\n"
        + "        }\n"
        + "    }\n"
        + "    return -1;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d synthesizes a %d-op trace from the seed, then runs a two-stage pipeline. Stage 1 -- "
        "normalize -- rewrites every DEFINE of an already-seen slot into a no-op (kind 2), producing a "
        "canonical stream. Stage 2 runs the definite-assignment scan over the canonical stream, "
        "returning the index of the first USE of an undefined slot (or -1). Reading an indeterminate "
        "automatic object is undefined behavior per ISO C11 6.3.2.1p2 / 6.7.9 and SEI CERT EXP33-C; "
        "this routine classifies that hazard without performing the read. Slot indices are reduced "
        "mod %d so each `1u << var[i]` stays within unsigned int (SEI CERT INT34-C); the op count is "
        "the fixed bound %d so nothing accumulates unboundedly. Distinct seeds yield distinct first-"
        "offence indices, so the testbench discriminates against any constant-return stub." % (idx, n, SLOTS, n)
    )
    instruction = (
        "Implement int %s(int seed): synthesize a %d-op define/use trace, first normalize it by "
        "collapsing redundant re-defines of already-defined slots into no-ops, then run a definite-"
        "assignment scan returning the index of the first use of an undefined slot, or -1." % (fn, n)
    )
    return _pack(fn, code, reasoning, instruction, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-record array + two folded quantities.                     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n = 6 + (idx % 4)

    def ref(seed):
        return _oracle_topic_39(seed, idx, 2)

    exps = [ref(s) for s in _SEEDS]
    code = (
        "#include <stddef.h>\n\n"
        "struct Op_%d {\n" % idx
        + "    int kind;      /* 0 DEFINE, 1 USE */\n"
        + "    int var;       /* slot index */\n"
        + "    int flagged;   /* 1 iff this USE read an undefined slot */\n"
        + "};\n\n"
        "/* Count set bits in a small bitset. */\n"
        "static int popcount_%d(unsigned int x) {\n" % idx
        + "    int c = 0;\n"
        + "    while (x != 0u) { c += (int)(x & 1u); x >>= 1; }\n"
        + "    return c;\n"
        + "}\n\n"
        "int %s(int seed) {\n" % fn
        + "    int kind[%d];\n" % n
        + "    int var[%d];\n" % n
        + _emit_synth_loop(idx, "%d" % n)
        + "    struct Op_%d ops[%d];\n" % (idx, n)
        + "    for (size_t i = 0; i < %d; ++i) {\n" % n
        + "        ops[i].kind = kind[i];\n"
        + "        ops[i].var = var[i];\n"
        + "        ops[i].flagged = 0;\n"
        + "    }\n"
        + "    unsigned int defined = 0u;\n"
        + "    unsigned int seen_uninit = 0u;   /* slots ever read uninitialized */\n"
        + "    int first = -1;\n"
        + "    for (size_t i = 0; i < %d; ++i) {\n" % n
        + "        unsigned int mask = 1u << (unsigned)ops[i].var;\n"
        + "        if (ops[i].kind == 0) {\n"
        + "            defined |= mask;\n"
        + "        } else if ((defined & mask) == 0u) {\n"
        + "            ops[i].flagged = 1;\n"
        + "            if (first < 0) first = (int)i;\n"
        + "            seen_uninit |= mask;\n"
        + "        }\n"
        + "    }\n"
        + "    int distinct = popcount_%d(seen_uninit);\n" % idx
        + "    /* Fold two bounded quantities: (first+1) < 16, distinct <= 8. */\n"
        + "    return (first + 1) * 100 + distinct;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d synthesizes a %d-op trace from the seed into a `struct Op` record array, then runs the "
        "definite-assignment scan flagging each USE that reads an undefined slot, and folds TWO bounded "
        "quantities into one scalar: the first-offence index (first+1, in [0, %d]) and the number of "
        "DISTINCT slots ever read uninitialized (a popcount of a bitset, in [0, %d]). Reading an "
        "indeterminate automatic object is undefined behavior per ISO C11 6.3.2.1p2 / 6.7.9 and SEI "
        "CERT EXP33-C; this routine classifies the hazard without performing the read. The only "
        "multiply is the compile-time constant 100 against (first+1) < 16, so the result < 1600 -- well "
        "within int, with no overflow per SEI CERT INT32-C; slot shifts use indices reduced mod %d "
        "(INT34-C). Distinct seeds yield distinct (index, count) folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, n, SLOTS, SLOTS)
    )
    instruction = (
        "Implement int %s(int seed): synthesize a %d-op define/use trace into a struct array, run a "
        "definite-assignment scan, and return (first_uninit_index+1)*100 + (number of distinct slots "
        "ever read uninitialized)." % (fn, n)
    )
    return _pack(fn, code, reasoning, instruction, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list + recursion + free walk.                        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 6 + (idx % 4)

    def ref(seed):
        return _oracle_topic_39(seed, idx, 3)

    exps = [ref(s) for s in _SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx
        + "    int kind;   /* 0 DEFINE, 1 USE */\n"
        + "    int var;    /* slot index */\n"
        + "    struct Node_%d *next;\n" % idx
        + "};\n\n"
        "/* Free the whole list. */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx)
        + "    while (head != NULL) {\n"
        + "        struct Node_%d *nx = head->next;\n" % idx
        + "        free(head);\n"
        + "        head = nx;\n"
        + "    }\n"
        + "}\n\n"
        "/* Recursive pass 2: count USEs of an undefined slot at op-index > cut,\n"
        " * carrying the running `defined` bitset and the absolute op index. */\n"
        "static int count_after_%d(const struct Node_%d *cur, int idx, int cut,\n" % (idx, idx)
        + "                         unsigned int defined) {\n"
        + "    if (cur == NULL) return 0;\n"
        + "    unsigned int mask = 1u << (unsigned)cur->var;\n"
        + "    int hit = 0;\n"
        + "    if (cur->kind == 0) {\n"
        + "        defined |= mask;\n"
        + "    } else if ((defined & mask) == 0u && idx > cut) {\n"
        + "        hit = 1;\n"
        + "    }\n"
        + "    return hit + count_after_%d(cur->next, idx + 1, cut, defined);\n" % idx
        + "}\n\n"
        "int %s(int seed) {\n" % fn
        + "    int kind[%d];\n" % n
        + "    int var[%d];\n" % n
        + _emit_synth_loop(idx, "%d" % n)
        + "    /* Build the op stream as a heap-allocated singly-linked list. */\n"
        + "    struct Node_%d *head = NULL, *tail = NULL;\n" % idx
        + "    for (size_t i = 0; i < %d; ++i) {\n" % n
        + "        struct Node_%d *node = malloc(sizeof *node);\n" % idx
        + "        if (node == NULL) { free_list_%d(head); return -1; }\n" % idx
        + "        node->kind = kind[i];\n"
        + "        node->var = var[i];\n"
        + "        node->next = NULL;\n"
        + "        if (tail == NULL) { head = node; tail = node; }\n"
        + "        else { tail->next = node; tail = node; }\n"
        + "    }\n"
        + "    /* Pass 1 (iterative): first USE of an undefined slot, or -1. */\n"
        + "    unsigned int defined = 0u;\n"
        + "    int first = -1;\n"
        + "    int j = 0;\n"
        + "    for (struct Node_%d *p = head; p != NULL; p = p->next, ++j) {\n" % idx
        + "        unsigned int mask = 1u << (unsigned)p->var;\n"
        + "        if (p->kind == 0) {\n"
        + "            defined |= mask;\n"
        + "        } else if ((defined & mask) == 0u) {\n"
        + "            first = j;\n"
        + "            break;\n"
        + "        }\n"
        + "    }\n"
        + "    /* Pass 2 (recursive): count offending USEs strictly after `first`. */\n"
        + "    int extra = (first < 0) ? 0 : count_after_%d(head, 0, first, 0u);\n" % idx
        + "    free_list_%d(head);\n" % idx
        + "    return (first + 1) * 100 + extra;\n"
        + "}\n"
    )
    reasoning = (
        "f_%d synthesizes a %d-op trace from the seed and builds it as a malloc'd singly-linked list, "
        "then makes two passes. Pass 1 (iterative) locates the first USE of a not-yet-DEFINED slot "
        "(first, or -1). Pass 2 (a recursive traversal carrying the running `defined` bitset and "
        "absolute op index) counts the offending USEs strictly after `first`. The two bounded "
        "quantities are folded as (first+1)*100 + extra. Reading an indeterminate automatic object is "
        "undefined behavior per ISO C11 6.3.2.1p2 / 6.7.9 and SEI CERT EXP33-C; this routine classifies "
        "the hazard without performing the read. Every node is freed before return, including on the "
        "OOM path, per SEI CERT MEM31-C (no leak). The only multiply is the constant 100 against "
        "(first+1) < 16 with extra <= %d, so the result < 1600 -- no overflow per SEI CERT INT32-C; "
        "slot shifts use indices reduced mod %d (INT34-C). Distinct seeds yield distinct folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, n, SLOTS)
    )
    instruction = (
        "Implement int %s(int seed): synthesize a %d-op define/use trace into a heap-allocated linked "
        "list, find the first use of an undefined slot, recursively count the offending uses after it, "
        "and return (first_index+1)*100 + that count, freeing the list." % (fn, n)
    )
    return _pack(fn, code, reasoning, instruction, exps)


def _pack(fn, code, reasoning, instruction, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(_SEEDS, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn
        + "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_39_tests(idx, complexity=0):
    """Spec-derived seeds spanning the definite-assignment trace."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_39(seed, idx, complexity),
            discriminates_because=f"definite-assignment-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_39.gen_tests = gen_topic_39_tests


def gen_topic_39_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for definite-assignment classification."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_39(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_39(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_39.gen_negatives = gen_topic_39_negatives
