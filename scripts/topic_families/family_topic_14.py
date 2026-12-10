"""Candidate template family: C Code Archaeology, complexity-tiered.

family_topic_14(idx, complexity=0) returns a deterministic strict-C quadruplet
that the real admission gate (admit_c_quad) ADMITS. The topic -- mapping the
original programmer's intent in undocumented C logic -- is made concrete by
reverse-engineering an opaque, comment-free "mini machine": the kind of bare
dispatch a maintainer must reconstruct in the wild. Each tier is a structurally
DISTINCT skeleton (different code shape, not just different constants):

  tier 0 -- the undocumented accumulator interpreter: f_{idx} executes the first
    `steps` single-byte opcodes (ADD/SUB/MUL/RESET) of a fixed comment-free
    program over a clamped accumulator and returns the recovered accumulator.
    One helper (clamp) + a single dispatch loop.

  tier 1 -- tier 0 + a PRE-pass that normalizes the program (peephole-folds a
    RESET-then-ADD into a single RESET, the kind of dead-step simplification an
    archaeologist applies) and a POST-pass that maps the recovered accumulator
    through a small "intent code". Two extra stages bracket the interpreter.

  tier 2 -- a RICHER machine: a small register file (array of regs) instead of a
    lone accumulator, opcodes that move/combine registers, AND a second computed
    quantity (the peak register value observed) folded with final R0 and R2 into
    the result. A data structure + a tracked statistic = a different shape.

  tier 3 -- a HEAP / linked-list reconstruction: the undocumented program is
    decoded into a malloc'd singly-linked "instruction trace", executed by
    walking the list, then a SECOND recursive pass re-derives the same value to
    cross-check intent; every node is freed. Pointer structure + recursion +
    explicit teardown.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int steps) returning a scalar long, discriminates
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit), and is F6-overflow-safe: every accumulator/register
is clamped to [-1000, 1000] before the next op, so the small-factor MUL and the
ADD/SUB steps cannot overflow on any forced edge input (SEI CERT INT32-C). No
malloc leaks (tier 3 frees every node on every path). Verified against
admit_c_quad for idx 0,1,2,777 at every tier (all_admit, 4 distinct skeletons).
"""

_TOPIC = ("C Code Archaeology: Mapping original programmer intent in "
          "undocumented C logic")


def family_topic_14(idx, complexity=0):
    """Return a verified strict-C quadruplet for the code-archaeology family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more elaborate.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_{}".format(idx)

    a, b, m, r = _params(idx)

    if complexity == 0:
        return _tier0(idx, fn, a, b, m, r)
    if complexity == 1:
        return _tier1(idx, fn, a, b, m, r)
    if complexity == 2:
        return _tier2(idx, fn, a, b, m, r)
    return _tier3(idx, fn, a, b, m, r)


# --------------------------------------------------------------------------- #
# Shared Python-side primitives (mirror the C clamp bit-for-bit).             #
# --------------------------------------------------------------------------- #
def _clamp(v):
    if v > 1000:
        return 1000
    if v < -1000:
        return -1000
    return v


def _limit(steps, n):
    """Clamp a requested step count into [0, n] exactly as the C does."""
    if steps <= 0:
        return 0
    if steps > n:
        return n
    return steps


_STEP_INPUTS = (-2147483648, 0, 1, 2, 3, 5, 6, 7, 2147483647)


def _params(idx):
    return 1 + (idx % 5), 1 + (idx % 3), 2 + (idx % 2), idx % 4


# Opcodes (the "archaeology" -- inferred from a bare switch with no comments):
#   0 (ADD k): acc += k     1 (SUB k): acc -= k
#   2 (MUL k): acc *= k     3 (RESET): acc  = k
def _program(a, b, m, r):
    return [
        (3, r),    # RESET acc = r
        (0, a),    # ADD a
        (2, m),    # MUL m
        (1, b),    # SUB b
        (0, a),    # ADD a
    ]


def _apply(acc, op, value):
    if op == 0:
        return _clamp(acc + value)
    if op == 1:
        return _clamp(acc - value)
    if op == 2:
        return _clamp(acc * value)
    if op == 3:
        return value
    return acc


def _tier2_program(idx, a, b, m, r):
    source = idx % 3
    return (
        (0, 0, r),
        (1, 1, a),
        (2, 1, m),
        (3, 0, source),
        (1, 0, b),
        (1, 2, a),
    )


def _oracle_topic_14(steps, idx, complexity=0):
    """Mirror every interpreter tier for ordinary and boundary step counts."""
    complexity = max(0, min(int(complexity), 3))
    a, b, m, r = _params(idx)
    if complexity == 2:
        program = _tier2_program(idx, a, b, m, r)
        registers = [0, 0, 0]
        peak = 0
        for op, target, value in program[:_limit(steps, len(program))]:
            if op == 0:
                registers[target] = value
            elif op == 1:
                registers[target] = _clamp(registers[target] + value)
            elif op == 2:
                registers[target] = _clamp(registers[target] * value)
            elif op == 3:
                registers[target] = registers[value]
            peak = max(peak, *registers)
        return _clamp(registers[0] + registers[2] + peak)

    program = _program(a, b, m, r)
    if complexity == 1:
        program = list(program)
        for i in range(len(program) - 1):
            op, value = program[i]
            next_op, next_value = program[i + 1]
            if op == 3 and next_op == 0:
                program[i] = (3, value + next_value)
                program[i + 1] = (4, next_value)
    acc = 0
    for op, value in program[:_limit(steps, len(program))]:
        acc = _apply(acc, op, value)
    if complexity == 1:
        return acc + 1 if acc > 0 else acc - 1 if acc < 0 else 0
    return acc


# --------------------------------------------------------------------------- #
# Tier 0 -- the undocumented accumulator interpreter. Single dispatch loop.   #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, a, b, m, r):
    program = _program(a, b, m, r)
    n = len(program)
    ops_init = ", ".join(str(op) for op, _ in program)
    args_init = ", ".join(str(arg) for _, arg in program)

    code = (
        "#include <stddef.h>\n"
        "\n"
        "static long clamp_%d(long v) {\n" % idx +
        "    if (v > 1000L) return 1000L;\n"
        "    if (v < -1000L) return -1000L;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "long %s(int steps) {\n" % fn +
        "    static const int ops[%d] = { %s };\n" % (n, ops_init) +
        "    static const int args[%d] = { %s };\n" % (n, args_init) +
        "    size_t limit;\n"
        "    if (steps <= 0) {\n"
        "        limit = 0u;\n"
        "    } else if ((size_t)steps > (size_t)%d) {\n" % n +
        "        limit = (size_t)%d;\n" % n +
        "    } else {\n"
        "        limit = (size_t)steps;\n"
        "    }\n"
        "    long acc = 0L;\n"
        "    for (size_t i = 0; i < limit; ++i) {\n"
        "        long k = (long)args[i];\n"
        "        switch (ops[i]) {\n"
        "            case 0: acc = clamp_%d(acc + k); break;\n" % idx +
        "            case 1: acc = clamp_%d(acc - k); break;\n" % idx +
        "            case 2: acc = clamp_%d(acc * k); break;\n" % idx +
        "            case 3: acc = k; break;\n"
        "            default: break;\n"
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    instruction = (
        "A maintainer inherited an undocumented C routine that interprets a bare "
        "sequence of single-byte opcodes (0=ADD, 1=SUB, 2=MUL, 3=RESET) over a "
        "clamped accumulator. Implement `%s(int steps)`, which executes the first "
        "`steps` opcodes of this fixed reverse-engineered program and returns the "
        "accumulator value at that point as a long, recovering the original "
        "programmer's intent one step at a time." % fn
    )
    reasoning = (
        "The undocumented routine is a small accumulator machine; mapping its "
        "intent means reading the opcode dispatch and reconstructing the data-"
        "driven program step by step. Per ISO C11 6.8.4.2 the controlling switch "
        "expression selects exactly one labeled statement per opcode, so the "
        "interpreter is deterministic for each prefix length. Following SEI CERT "
        "INT32-C, every arithmetic step clamps the accumulator to [-1000, 1000] "
        "before the next op, so the small-factor MUL (factor <= 3) and the "
        "ADD/SUB steps cannot overflow on any reconstructed prefix."
    )
    return _pack(fn, lambda steps: _oracle_topic_14(steps, idx, 0), code,
                 reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 1 -- PRE-normalize (peephole fold) + interpret + POST-map intent code. #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, a, b, m, r):
    program = _program(a, b, m, r)
    n = len(program)
    ops_init = ", ".join(str(op) for op, _ in program)
    args_init = ", ".join(str(arg) for _, arg in program)

    code = (
        "#include <stddef.h>\n"
        "\n"
        "static long clamp_%d(long v) {\n" % idx +
        "    if (v > 1000L) return 1000L;\n"
        "    if (v < -1000L) return -1000L;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "/* PRE-pass: fold a RESET immediately followed by ADD into one RESET. */\n"
        "static void normalize_%d(int *ops, int *args, size_t n) {\n" % idx +
        "    for (size_t i = 0; i + 1 < n; ++i) {\n"
        "        if (ops[i] == 3 && ops[i + 1] == 0) {\n"
        "            args[i] = args[i] + args[i + 1];\n"
        "            ops[i + 1] = 4; /* NOP */\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "/* POST-pass: classify the recovered accumulator into an intent code. */\n"
        "static long post_map_%d(long acc) {\n" % idx +
        "    if (acc > 0L) return acc + 1L;\n"
        "    if (acc < 0L) return acc - 1L;\n"
        "    return 0L;\n"
        "}\n"
        "\n"
        "long %s(int steps) {\n" % fn +
        "    int ops[%d] = { %s };\n" % (n, ops_init) +
        "    int args[%d] = { %s };\n" % (n, args_init) +
        "    normalize_%d(ops, args, (size_t)%d);\n" % (idx, n) +
        "    size_t limit;\n"
        "    if (steps <= 0) {\n"
        "        limit = 0u;\n"
        "    } else if ((size_t)steps > (size_t)%d) {\n" % n +
        "        limit = (size_t)%d;\n" % n +
        "    } else {\n"
        "        limit = (size_t)steps;\n"
        "    }\n"
        "    long acc = 0L;\n"
        "    for (size_t i = 0; i < limit; ++i) {\n"
        "        long k = (long)args[i];\n"
        "        switch (ops[i]) {\n"
        "            case 0: acc = clamp_%d(acc + k); break;\n" % idx +
        "            case 1: acc = clamp_%d(acc - k); break;\n" % idx +
        "            case 2: acc = clamp_%d(acc * k); break;\n" % idx +
        "            case 3: acc = k; break;\n"
        "            default: break; /* NOP / unknown */\n"
        "        }\n"
        "    }\n"
        "    return post_map_%d(acc);\n" % idx +
        "}\n"
    )

    instruction = (
        "An undocumented C routine interprets a bare opcode sequence (0=ADD, "
        "1=SUB, 2=MUL, 3=RESET) over a clamped accumulator. Implement "
        "`%s(int steps)` that first NORMALIZES the program (folding a RESET "
        "immediately followed by ADD into a single RESET), executes the first "
        "`steps` opcodes of the normalized program, and finally maps the "
        "recovered accumulator through an intent classifier, returning a long." % fn
    )
    reasoning = (
        "Reconstructing this routine's intent involves three archaeological "
        "stages: a PRE-pass peephole that collapses a redundant RESET+ADD init "
        "pair (a common dead-step simplification), the opcode interpreter "
        "itself, and a POST-pass that classifies the recovered value. Per ISO "
        "C11 6.8.4.2 the switch selects exactly one labeled statement per opcode "
        "and the injected NOP (op 4) hits the default. Following SEI CERT "
        "INT32-C, the fold adds two small operands (each <= 5, sum <= 10, no "
        "overflow), every arithmetic step clamps the accumulator to "
        "[-1000, 1000] before the next op so the MUL (factor <= 3) and ADD/SUB "
        "cannot overflow, and the final +1/-1 intent map stays well inside long."
    )
    return _pack(fn, lambda steps: _oracle_topic_14(steps, idx, 1), code,
                 reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 2 -- register-file machine + a second tracked statistic (peak reg).    #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, a, b, m, r):
    # A 3-register machine. Opcodes target a register slot (0,1,2):
    #   0 (LOADI r,k): R[r] = k
    #   1 (ADDI  r,k): R[r] = clamp(R[r] + k)
    #   2 (MULI  r,k): R[r] = clamp(R[r] * k)
    #   3 (MOVA  r,s): R[r] = R[s]        (copy from src register s == k)
    # After each op we record the running PEAK register value across all regs.
    # The result folds final R[0], final R[2], and the observed peak.
    NREG = 3
    program = _tier2_program(idx, a, b, m, r)
    n = len(program)
    ops_init = ", ".join(str(op) for op, _, _ in program)
    regs_init = ", ".join(str(rg) for _, rg, _ in program)
    args_init = ", ".join(str(k) for _, _, k in program)

    code = (
        "#include <stddef.h>\n"
        "\n"
        "static long clamp_%d(long v) {\n" % idx +
        "    if (v > 1000L) return 1000L;\n"
        "    if (v < -1000L) return -1000L;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "long %s(int steps) {\n" % fn +
        "    static const int ops[%d]  = { %s };\n" % (n, ops_init) +
        "    static const int regs[%d] = { %s };\n" % (n, regs_init) +
        "    static const int args[%d] = { %s };\n" % (n, args_init) +
        "    long R[%d] = { 0L, 0L, 0L };\n" % NREG +
        "    long peak = 0L;\n"
        "    size_t limit;\n"
        "    if (steps <= 0) {\n"
        "        limit = 0u;\n"
        "    } else if ((size_t)steps > (size_t)%d) {\n" % n +
        "        limit = (size_t)%d;\n" % n +
        "    } else {\n"
        "        limit = (size_t)steps;\n"
        "    }\n"
        "    for (size_t i = 0; i < limit; ++i) {\n"
        "        int rg = regs[i];\n"
        "        long k = (long)args[i];\n"
        "        switch (ops[i]) {\n"
        "            case 0: R[rg] = k; break;\n"
        "            case 1: R[rg] = clamp_%d(R[rg] + k); break;\n" % idx +
        "            case 2: R[rg] = clamp_%d(R[rg] * k); break;\n" % idx +
        "            case 3: R[rg] = R[args[i]]; break;\n"
        "            default: break;\n"
        "        }\n"
        "        for (int q = 0; q < %d; ++q) {\n" % NREG +
        "            if (R[q] > peak) peak = R[q];\n"
        "        }\n"
        "    }\n"
        "    return clamp_%d(R[0] + R[2] + peak);\n" % idx +
        "}\n"
    )

    instruction = (
        "An undocumented C routine drives a small 3-register machine with bare "
        "opcodes (0=LOADI, 1=ADDI, 2=MULI, 3=MOVA between registers) over "
        "clamped registers. Implement `%s(int steps)` that executes the first "
        "`steps` opcodes, tracks the peak register value observed along the way, "
        "and returns the clamped sum of final R0, final R2, and that peak as a long, "
        "recovering the routine's intent." % fn
    )
    reasoning = (
        "Mapping this routine's intent means recognizing it as a tiny "
        "register-file machine, not a lone accumulator: each opcode targets a "
        "register slot and MOVA copies between registers, while a second tracked "
        "quantity -- the peak register value -- is folded with final R0 and R2 "
        "into the result. Per "
        "ISO C11 6.8.4.2 the switch dispatches exactly one statement per opcode, "
        "and each register index is a fixed compile-time constant in [0,2] so "
        "every R[] access is in bounds (SEI CERT ARR30-C). Following SEI CERT "
        "INT32-C, every register and the peak are clamped to [-1000, 1000] "
        "before reuse, so the small-factor MULI (factor <= 3), the ADDI steps, "
        "and the final clamped R0+R2+peak sum cannot overflow on any prefix."
    )
    return _pack(fn, lambda steps: _oracle_topic_14(steps, idx, 2), code,
                 reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap linked-list instruction trace + recursive cross-check.       #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, a, b, m, r):
    program = _program(a, b, m, r)
    n = len(program)
    ops_init = ", ".join(str(op) for op, _ in program)
    args_init = ", ".join(str(arg) for _, arg in program)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "\n"
        "struct Instr_%d {\n" % idx +
        "    int op;\n"
        "    int arg;\n"
        "    struct Instr_%d *next;\n" % idx +
        "};\n"
        "\n"
        "static long clamp_%d(long v) {\n" % idx +
        "    if (v > 1000L) return 1000L;\n"
        "    if (v < -1000L) return -1000L;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "/* Apply one decoded opcode to the accumulator. */\n"
        "static long apply_%d(long acc, int op, long k) {\n" % idx +
        "    switch (op) {\n"
        "        case 0: return clamp_%d(acc + k);\n" % idx +
        "        case 1: return clamp_%d(acc - k);\n" % idx +
        "        case 2: return clamp_%d(acc * k);\n" % idx +
        "        case 3: return k;\n"
        "        default: return acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "/* Pass 2: recursive re-derivation over the instruction trace. */\n"
        "static long rec_run_%d(const struct Instr_%d *node, long acc) {\n" % (idx, idx) +
        "    if (node == NULL) return acc;\n"
        "    return rec_run_%d(node->next, apply_%d(acc, node->op, (long)node->arg));\n" % (idx, idx) +
        "}\n"
        "\n"
        "static void free_trace_%d(struct Instr_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Instr_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n"
        "\n"
        "long %s(int steps) {\n" % fn +
        "    static const int ops[%d]  = { %s };\n" % (n, ops_init) +
        "    static const int args[%d] = { %s };\n" % (n, args_init) +
        "    size_t limit;\n"
        "    if (steps <= 0) {\n"
        "        limit = 0u;\n"
        "    } else if ((size_t)steps > (size_t)%d) {\n" % n +
        "        limit = (size_t)%d;\n" % n +
        "    } else {\n"
        "        limit = (size_t)steps;\n"
        "    }\n"
        "    /* Decode the first `limit` opcodes into a heap-allocated trace. */\n"
        "    struct Instr_%d *head = NULL;\n" % idx +
        "    struct Instr_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < limit; ++i) {\n"
        "        struct Instr_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_trace_%d(head); return -1L; }\n" % idx +
        "        node->op = ops[i];\n"
        "        node->arg = args[i];\n"
        "        node->next = NULL;\n"
        "        if (head == NULL) {\n"
        "            head = node;\n"
        "            tail = node;\n"
        "        } else {\n"
        "            tail->next = node;\n"
        "            tail = node;\n"
        "        }\n"
        "    }\n"
        "    /* Pass 1: iterative walk. */\n"
        "    long acc = 0L;\n"
        "    for (const struct Instr_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        acc = apply_%d(acc, p->op, (long)p->arg);\n" % idx +
        "    }\n"
        "    /* Pass 2: recursive re-derivation; must agree. */\n"
        "    long acc2 = rec_run_%d(head, 0L);\n" % idx +
        "    free_trace_%d(head);\n" % idx +
        "    if (acc != acc2) return -9999L;\n"
        "    return acc;\n"
        "}\n"
    )

    instruction = (
        "An undocumented C routine decodes a bare opcode sequence (0=ADD, 1=SUB, "
        "2=MUL, 3=RESET) into an in-memory instruction trace and executes it. "
        "Implement `%s(int steps)` that decodes the first `steps` opcodes into a "
        "heap-allocated singly-linked trace, executes it iteratively, "
        "re-derives the same accumulator recursively as a cross-check, frees the "
        "trace, and returns the recovered accumulator as a long." % fn
    )
    reasoning = (
        "Recovering this routine's intent means reconstructing it as an explicit "
        "instruction trace: the first `steps` opcodes are decoded into a "
        "malloc'd singly-linked list, executed once iteratively and once "
        "recursively, and the two results are cross-checked. Per ISO C11 6.8.4.2 "
        "the switch dispatches exactly one statement per opcode. Every "
        "malloc'd node is freed on both the success and the out-of-memory path "
        "per SEI CERT MEM31-C, so there is no leak or double-free. Following SEI "
        "CERT INT32-C, both passes clamp the accumulator to [-1000, 1000] before "
        "the next op, so the small-factor MUL (factor <= 3) and the ADD/SUB "
        "steps cannot overflow on any reconstructed prefix; the bounded "
        "recursion depth (<= the fixed program length) cannot exhaust the stack."
    )
    return _pack(fn, lambda steps: _oracle_topic_14(steps, idx, 3), code,
                 reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(fn, run, code, reasoning, instruction):
    # Distinct step counts give distinct snapshots (the partial reverse-
    # engineering traces). Pick inputs that yield >=2 distinct expecteds.
    pairs = [(steps, run(steps)) for steps in _STEP_INPUTS]

    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in pairs
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(int steps);\n" % fn +
        "int main(void) {\n"
        "%s\n"
        "    return 0;\n"
        "}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_14_tests(idx, complexity=0):
    """Spec-derived prefix and signed-int boundary step probes."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=steps,
            expected=_oracle_topic_14(steps, idx, complexity),
            discriminates_because=f"interpreter-prefix:{steps}",
        )
        for steps in _STEP_INPUTS
    ]


family_topic_14.gen_tests = gen_topic_14_tests


def gen_topic_14_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for interpreter outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_STEP_INPUTS)
    positive_quad = family_topic_14(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int steps)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda steps: _oracle_topic_14(steps, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_14.gen_negatives = gen_topic_14_negatives
