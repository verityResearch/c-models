"""Phase-2 family: RPN (postfix) expression evaluation, COMPLEXITY-TIERED.

Four STRUCTURALLY DISTINCT skeletons for the same topic (evaluate a fixed RPN
token program whose operands are seed-substituted; operators are + - min max
ONLY -- never multiply -- so the family is F6-overflow-safe), selected by
`complexity` (clamped to 0..3):

  * 0  -- the base algorithm: a `struct Stack` (flat int[] + top) with static
          clamp/push/pop helpers evaluates the FIXED inline token program
          o0 o1 + o2 - o3 o4 max min. Scalar return = final stack value.
  * 1  -- adds a PARSE / tokenize PRE-PROCESSING stage: the program is first
          materialized into a `struct Token` array {is_op, value/op}, then a
          SECOND pass interprets that token stream with the array stack. A
          tokenizer helper + a token-driven evaluator -> different shape.
  * 2  -- TABLE-DRIVEN evaluator: an operator descriptor table {arity, code}
          plus a single generic `apply` helper dispatched by op code, and a
          SECOND output (the count of operator-applications, i.e. how many ops
          fired) composed into the scalar return. Op table + generic apply +
          two composed signals -> different shape.
  * 3  -- LINKED-NODE heap stack (malloc/free) + a SECOND TRAVERSAL: pass 1
          evaluates the program with a heap-allocated singly-linked stack
          (every node freed on every path), pass 2 re-walks the operand list
          and accumulates a bounded checksum; the scalar return composes both
          (final value plus a clamped checksum contribution). Heap data
          structure, helpers, two passes -> different shape.

EVERY level: self-complete warning-clean ISO C11
(-std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer + ASan/UBSan); the entry fn
is `f_{idx}` with a single `int seed` parameter; a SCALAR return; the testbench
DISCRIMINATES (>=3 asserts, >=2 distinct expected values) from a Python oracle
that EXACTLY mirrors the C; F6-overflow-safe (all values bounded by small fixed
constants, no two-parameter multiply, no unbounded accumulation); and every
malloc (level 3 only) is freed.
"""


def phase2_rpn_eval(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _c_mod(x, m):
    """C99/C11 6.5.5p6 truncated modulo: result takes the sign of the dividend `x`.

    Mirrors the compiled `%` EXACTLY across the whole int domain (incl. negative
    seeds), unlike Python's floored `%`, so the oracle matches the C for every seed.
    """
    q = abs(x) // abs(m)
    if (x < 0) != (m < 0):
        q = -q
    return x - q * m


def _common_setup(idx):
    """Shared geometry: operand modulus, additive base, half-offset, hard clamp.

    Per-idx (but seed-independent) so the family is varied while every reachable
    value stays small (|value| <= cap) -> F6-safe.
    """
    mod = 40 + (idx % 30)        # 40..69  -- operand modulus (operands in [0, mod))
    base = idx % 7               # 0..6    -- additive base in operand map
    half = mod // 2              # offset so operands straddle zero
    cap = 200                    # hard clamp; keeps every stack value in [-cap, cap]
    return mod, base, half, cap


def _operand(seed, i, mod, base, half):
    """Operand i of the fixed program, derived from the seed (mirrors the C)."""
    return _c_mod(_c_mod(seed, mod) + i * (base + 1), mod) - half


def _clamp(v, cap):
    if v > cap:
        return cap
    if v < -cap:
        return -cap
    return v


# ---------------------------------------------------------------------------
# Level 0 -- struct Stack (flat int[] + top) + clamp/push/pop helpers, FIXED
# inline token program o0 o1 + o2 - o3 o4 max min (the base algorithm).
# ---------------------------------------------------------------------------
def _level0(idx):
    fn = "f_%d" % idx
    mod, base, half, cap = _common_setup(idx)

    def ref(seed):
        # Mirror the C stack machine EXACTLY (same op order, same clamp on every push).
        stack = []

        def op(i):
            return _operand(seed, i, mod, base, half)

        stack.append(_clamp(op(0), cap))
        stack.append(_clamp(op(1), cap))
        b = stack.pop(); a = stack.pop(); stack.append(_clamp(a + b, cap))      # ADD
        stack.append(_clamp(op(2), cap))
        b = stack.pop(); a = stack.pop(); stack.append(_clamp(a - b, cap))      # SUB
        stack.append(_clamp(op(3), cap))
        stack.append(_clamp(op(4), cap))
        b = stack.pop(); a = stack.pop(); stack.append(_clamp(a if a > b else b, cap))  # MAX
        b = stack.pop(); a = stack.pop(); stack.append(_clamp(a if a < b else b, cap))  # MIN
        return stack.pop()

    seeds = [3, 17, 42, 8, 5, 0, 1, 2, 777, 778]
    exps = [ref(s) for s in seeds]
    assert len(set(exps)) >= 2, "idx=%d level0 must yield >=2 distinct values" % idx

    code = (
        "#include <stddef.h>\n\n"
        "enum { TB_CAP_%d = %d };\n\n" % (idx, cap) +
        "struct Stack_%d {\n" % idx +
        "    int data[16];\n"
        "    size_t top;\n"
        "};\n\n"
        "static int clamp_%d(int v) {\n" % idx +
        "    if (v > TB_CAP_%d) return TB_CAP_%d;\n" % (idx, idx) +
        "    if (v < -TB_CAP_%d) return -TB_CAP_%d;\n" % (idx, idx) +
        "    return v;\n"
        "}\n\n"
        "static void push_%d(struct Stack_%d *s, int v) {\n" % (idx, idx) +
        "    if (s->top < sizeof s->data / sizeof s->data[0]) s->data[s->top++] = clamp_%d(v);\n" % idx +
        "}\n\n"
        "static int pop_%d(struct Stack_%d *s) {\n" % (idx, idx) +
        "    return s->top > 0 ? s->data[--s->top] : 0;\n"
        "}\n\n"
        "static int operand_%d(int seed, size_t i) {\n" % idx +
        "    return ((seed %% %d) + (int)i * %d) %% %d - %d;\n" % (mod, base + 1, mod, half) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct Stack_%d s;\n" % idx +
        "    int a, b;\n"
        "    s.top = 0;\n"
        "    push_%d(&s, operand_%d(seed, 0));\n" % (idx, idx) +
        "    push_%d(&s, operand_%d(seed, 1));\n" % (idx, idx) +
        "    b = pop_%d(&s); a = pop_%d(&s); push_%d(&s, a + b);\n" % (idx, idx, idx) +
        "    push_%d(&s, operand_%d(seed, 2));\n" % (idx, idx) +
        "    b = pop_%d(&s); a = pop_%d(&s); push_%d(&s, a - b);\n" % (idx, idx, idx) +
        "    push_%d(&s, operand_%d(seed, 3));\n" % (idx, idx) +
        "    push_%d(&s, operand_%d(seed, 4));\n" % (idx, idx) +
        "    b = pop_%d(&s); a = pop_%d(&s); push_%d(&s, a > b ? a : b);\n" % (idx, idx, idx) +
        "    b = pop_%d(&s); a = pop_%d(&s); push_%d(&s, a < b ? a : b);\n" % (idx, idx, idx) +
        "    return pop_%d(&s);\n" % idx +
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 0) implements a small RPN stack machine: a struct-backed int stack with static "
        "push/pop helpers evaluates the fixed token program o0 o1 + o2 - o3 o4 max min, where each operand "
        "is a bounded modular map of the seed. Every pushed value is clamped to [-%d, %d] so per ISO C11 "
        "6.2.5 the int range is never exceeded and per SEI CERT INT32-C no signed overflow can occur on the "
        "+ and - operations. Distinct seeds yield distinct results, so the testbench discriminates against "
        "any constant-return stub." % (idx, cap, cap)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): using an int stack, evaluate the RPN expression "
            "o0 o1 + o2 - o3 o4 max min where operand i = ((seed%%%d)+i*%d)%%%d-%d, clamping "
            "every intermediate to [-%d,%d]; return the final stack value."
            % (fn, mod, base + 1, mod, half, cap, cap)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "rpn eval (phase2 algorithmic)",
    }


# ---------------------------------------------------------------------------
# Level 1 -- PARSE / tokenize PRE-PROCESSING stage: the program is materialized
# into a `struct Token` array first, then a SECOND pass interprets that stream.
# ---------------------------------------------------------------------------
def _level1(idx):
    fn = "f_%d" % idx
    mod, base, half, cap = _common_setup(idx)
    # Token-stream encoding shared by oracle and C:
    #   is_op == 0 -> operand, payload = operand index
    #   is_op == 1 -> operator, payload = op code (0=ADD,1=SUB,2=MAX,3=MIN)
    # Program: o0 o1 ADD o2 SUB o3 o4 MAX MIN
    OP_ADD, OP_SUB, OP_MAX, OP_MIN = 0, 1, 2, 3
    program = [
        (0, 0), (0, 1), (1, OP_ADD),
        (0, 2), (1, OP_SUB),
        (0, 3), (0, 4), (1, OP_MAX),
        (1, OP_MIN),
    ]

    def apply_op(code, a, b):
        if code == OP_ADD:
            return a + b
        if code == OP_SUB:
            return a - b
        if code == OP_MAX:
            return a if a > b else b
        return a if a < b else b   # OP_MIN

    def ref(seed):
        # ---- Pass 1: tokenize -- materialize the token stream. ----
        toks = []
        for is_op, payload in program:
            if is_op == 0:
                toks.append((0, _clamp(_operand(seed, payload, mod, base, half), cap)))
            else:
                toks.append((1, payload))
        # ---- Pass 2: interpret the token stream with an array stack. ----
        stack = []
        for is_op, payload in toks:
            if is_op == 0:
                stack.append(payload)
            else:
                b = stack.pop()
                a = stack.pop()
                stack.append(_clamp(apply_op(payload, a, b), cap))
        return stack.pop()

    seeds = [3, 17, 42, 8, 5, 0, 1, 2, 777, 778]
    exps = [ref(s) for s in seeds]
    assert len(set(exps)) >= 2, "idx=%d level1 must yield >=2 distinct values" % idx

    ntok = len(program)
    # Program is defined as PARALLEL int arrays (is_op[], payload[]) rather than a
    # `static const struct ...[] = {...}` global: an initialized struct-array variable
    # confuses the gate's conservative type-def extractor (it would inject the variable
    # as a bogus "user type" into the probe TU, making the signature unprobeable). The
    # struct Token type is still used for the RUNTIME tokenized buffer (uninitialized).
    prog_isop = ", ".join(str(is_op) for is_op, _ in program)
    prog_pay = ", ".join(str(payload) for _, payload in program)
    code = (
        "#include <stddef.h>\n\n"
        "enum { TB_CAP_%d = %d };\n" % (idx, cap) +
        "enum { OP_ADD_%d = 0, OP_SUB_%d = 1, OP_MAX_%d = 2, OP_MIN_%d = 3 };\n\n"
        % (idx, idx, idx, idx) +
        "/* A parsed token: is_op==0 -> operand (payload=operand index),\n"
        "   is_op==1 -> operator (payload=op code). */\n"
        "struct Token_%d {\n" % idx +
        "    int is_op;\n"
        "    int payload;\n"
        "};\n\n"
        "static int clamp_%d(int v) {\n" % idx +
        "    if (v > TB_CAP_%d) return TB_CAP_%d;\n" % (idx, idx) +
        "    if (v < -TB_CAP_%d) return -TB_CAP_%d;\n" % (idx, idx) +
        "    return v;\n"
        "}\n\n"
        "static int operand_%d(int seed, int i) {\n" % idx +
        "    return ((seed %% %d) + i * %d) %% %d - %d;\n" % (mod, base + 1, mod, half) +
        "}\n\n"
        "/* Generic binary operator application by op code. */\n"
        "static int apply_%d(int code, int a, int b) {\n" % idx +
        "    if (code == OP_ADD_%d) return a + b;\n" % idx +
        "    if (code == OP_SUB_%d) return a - b;\n" % idx +
        "    if (code == OP_MAX_%d) return a > b ? a : b;\n" % idx +
        "    return a < b ? a : b;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int prog_isop[%d] = { %s };\n" % (ntok, prog_isop) +
        "    static const int prog_pay[%d] = { %s };\n" % (ntok, prog_pay) +
        "    /* Pass 1: tokenize -- resolve each operand index into its clamped value. */\n"
        "    struct Token_%d toks[%d];\n" % (idx, ntok) +
        "    for (size_t t = 0; t < %d; ++t) {\n" % ntok +
        "        if (prog_isop[t] == 0) {\n"
        "            toks[t].is_op = 0;\n"
        "            toks[t].payload = clamp_%d(operand_%d(seed, prog_pay[t]));\n" % (idx, idx) +
        "        } else {\n"
        "            toks[t].is_op = 1;\n"
        "            toks[t].payload = prog_pay[t];\n"
        "        }\n"
        "    }\n"
        "    /* Pass 2: interpret the token stream with an array stack. */\n"
        "    int stack[%d];\n" % ntok +
        "    size_t top = 0;\n"
        "    for (size_t t = 0; t < %d; ++t) {\n" % ntok +
        "        if (toks[t].is_op == 0) {\n"
        "            stack[top++] = toks[t].payload;\n"
        "        } else {\n"
        "            int b = top > 0 ? stack[--top] : 0;\n"
        "            int a = top > 0 ? stack[--top] : 0;\n"
        "            stack[top++] = clamp_%d(apply_%d(toks[t].payload, a, b));\n" % (idx, idx) +
        "        }\n"
        "    }\n"
        "    return top > 0 ? stack[top - 1] : 0;\n"
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 1) splits the evaluator into a tokenize pass and an interpret pass. Pass 1 walks a "
        "fixed program of {is_op, payload} tokens and materializes a runtime token stream, resolving each "
        "operand index into its clamped seed-derived value via a helper; Pass 2 then interprets that stream "
        "with an array stack, dispatching operators through a generic apply helper that handles ADD/SUB/MAX/"
        "MIN (never multiply). Every value is clamped to [-%d, %d] so per ISO C11 6.2.5 the int range is "
        "never exceeded and per SEI CERT INT32-C no signed overflow occurs on + or -. Distinct seeds yield "
        "distinct results, so the testbench discriminates against any constant-return stub." % (idx, cap, cap)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): first TOKENIZE the RPN program o0 o1 + o2 - o3 o4 max min into a "
            "token array (resolving operand i = ((seed%%%d)+i*%d)%%%d-%d), then in a second pass interpret "
            "the token stream with an int stack, clamping every intermediate to [-%d,%d]; return the final "
            "stack value." % (fn, mod, base + 1, mod, half, cap, cap)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "rpn eval (phase2 algorithmic)",
    }


# ---------------------------------------------------------------------------
# Level 2 -- TABLE-DRIVEN evaluator: an operator descriptor table {arity, code}
# + one generic `apply` helper dispatched by code, and a SECOND output (the
# operator-application count) composed into the scalar return.
# ---------------------------------------------------------------------------
def _level2(idx):
    fn = "f_%d" % idx
    mod, base, half, cap = _common_setup(idx)
    OP_ADD, OP_SUB, OP_MAX, OP_MIN = 0, 1, 2, 3
    # Step descriptors: (kind, code) -- kind 0 = push operand (code=operand idx),
    # kind 1 = apply binary op (code = op code). Program: o0 o1 + o2 - o3 o4 max min.
    steps = [
        (0, 0), (0, 1), (1, OP_ADD),
        (0, 2), (1, OP_SUB),
        (0, 3), (0, 4), (1, OP_MAX),
        (1, OP_MIN),
    ]
    # Operator descriptor table: code -> arity (all binary here, but the table is
    # consulted generically as a richer data structure).
    optable = {OP_ADD: 2, OP_SUB: 2, OP_MAX: 2, OP_MIN: 2}

    def apply_op(code, a, b):
        if code == OP_ADD:
            return a + b
        if code == OP_SUB:
            return a - b
        if code == OP_MAX:
            return a if a > b else b
        return a if a < b else b

    def ref(seed):
        stack = []
        applied = 0
        for kind, code in steps:
            if kind == 0:
                stack.append(_clamp(_operand(seed, code, mod, base, half), cap))
            else:
                arity = optable[code]            # consult the op table
                b = stack.pop() if arity >= 1 else 0
                a = stack.pop() if arity >= 2 else 0
                stack.append(_clamp(apply_op(code, a, b), cap))
                applied += 1
        final = stack.pop()
        # Compose two signals: the final value plus the operator-application count.
        return _clamp(final + applied, cap)

    seeds = [3, 17, 42, 8, 5, 0, 1, 2, 777, 778]
    exps = [ref(s) for s in seeds]
    assert len(set(exps)) >= 2, "idx=%d level2 must yield >=2 distinct values" % idx

    nstep = len(steps)
    # Program is given as PARALLEL int arrays then loaded into a runtime struct-Step
    # array (an initialized `static const struct[] = {...}` global would be misread by
    # the gate's type-def extractor as a bogus user type -> unprobeable signature).
    step_kind = ", ".join(str(k) for k, _ in steps)
    step_code = ", ".join(str(c) for _, c in steps)
    # Op arity table initializer indexed by op code 0..3.
    table_init = ", ".join(str(optable[c]) for c in (OP_ADD, OP_SUB, OP_MAX, OP_MIN))
    code = (
        "#include <stddef.h>\n\n"
        "enum { TB_CAP_%d = %d };\n" % (idx, cap) +
        "enum { OP_ADD_%d = 0, OP_SUB_%d = 1, OP_MAX_%d = 2, OP_MIN_%d = 3, NOPS_%d = 4 };\n\n"
        % (idx, idx, idx, idx, idx) +
        "/* A program step: kind 0 = push operand (code=operand index),\n"
        "   kind 1 = apply binary op (code=op code). */\n"
        "struct Step_%d {\n" % idx +
        "    int kind;\n"
        "    int code;\n"
        "};\n\n"
        "static int clamp_%d(int v) {\n" % idx +
        "    if (v > TB_CAP_%d) return TB_CAP_%d;\n" % (idx, idx) +
        "    if (v < -TB_CAP_%d) return -TB_CAP_%d;\n" % (idx, idx) +
        "    return v;\n"
        "}\n\n"
        "static int operand_%d(int seed, int i) {\n" % idx +
        "    return ((seed %% %d) + i * %d) %% %d - %d;\n" % (mod, base + 1, mod, half) +
        "}\n\n"
        "/* Generic binary operator application dispatched by op code. */\n"
        "static int apply_%d(int code, int a, int b) {\n" % idx +
        "    if (code == OP_ADD_%d) return a + b;\n" % idx +
        "    if (code == OP_SUB_%d) return a - b;\n" % idx +
        "    if (code == OP_MAX_%d) return a > b ? a : b;\n" % idx +
        "    return a < b ? a : b;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int prog_kind[%d] = { %s };\n" % (nstep, step_kind) +
        "    static const int prog_code[%d] = { %s };\n" % (nstep, step_code) +
        "    /* Load the program into a runtime struct-Step array. */\n"
        "    struct Step_%d program[%d];\n" % (idx, nstep) +
        "    for (size_t t = 0; t < %d; ++t) {\n" % nstep +
        "        program[t].kind = prog_kind[t];\n"
        "        program[t].code = prog_code[t];\n"
        "    }\n"
        "    /* Operator arity table, consulted generically per applied op. */\n"
        "    static const int arity[NOPS_%d] = { %s };\n" % (idx, table_init) +
        "    int stack[%d];\n" % nstep +
        "    size_t top = 0;\n"
        "    int applied = 0;\n"
        "    for (size_t t = 0; t < %d; ++t) {\n" % nstep +
        "        if (program[t].kind == 0) {\n"
        "            stack[top++] = clamp_%d(operand_%d(seed, program[t].code));\n" % (idx, idx) +
        "        } else {\n"
        "            int op = program[t].code;\n"
        "            int n = arity[op];\n"
        "            int b = (n >= 1 && top > 0) ? stack[--top] : 0;\n"
        "            int a = (n >= 2 && top > 0) ? stack[--top] : 0;\n"
        "            stack[top++] = clamp_%d(apply_%d(op, a, b));\n" % (idx, idx) +
        "            applied += 1;\n"
        "        }\n"
        "    }\n"
        "    int final = top > 0 ? stack[top - 1] : 0;\n"
        "    /* Compose two signals: final value plus the operator-application count. */\n"
        "    return clamp_%d(final + applied);\n" % idx +
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 2) is table-driven: the program is a list of {kind, code} steps and a separate "
        "operator-arity table {ADD,SUB,MAX,MIN -> 2} is consulted for each applied op, so operand pops are "
        "driven by data rather than hard-coded. A single generic apply helper dispatches the binary "
        "operators (never multiply). The routine also counts how many operators fired and composes a SECOND "
        "signal into the scalar return: clamp(final_value + applied_count). Every value is clamped to "
        "[-%d, %d] so per ISO C11 6.2.5 the int range is never exceeded and per SEI CERT INT32-C no signed "
        "overflow occurs on + or -. Distinct seeds yield distinct results, so the testbench discriminates "
        "against any constant-return stub." % (idx, cap, cap)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): evaluate the RPN program o0 o1 + o2 - o3 o4 max min "
            "(operand i = ((seed%%%d)+i*%d)%%%d-%d) using a TABLE of {kind,code} steps and an operator-arity "
            "table, dispatching operators through one generic apply function and clamping every intermediate "
            "to [-%d,%d]; return clamp(final_value + number_of_operators_applied)."
            % (fn, mod, base + 1, mod, half, cap, cap)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "rpn eval (phase2 algorithmic)",
    }


# ---------------------------------------------------------------------------
# Level 3 -- LINKED-NODE heap stack (malloc/free) + a SECOND TRAVERSAL: pass 1
# evaluates with a heap stack (every node freed), pass 2 re-walks the operands
# for a bounded checksum; the scalar return composes both.
# ---------------------------------------------------------------------------
def _level3(idx):
    fn = "f_%d" % idx
    mod, base, half, cap = _common_setup(idx)
    OP_ADD, OP_SUB, OP_MAX, OP_MIN = 0, 1, 2, 3
    # Program: o0 o1 ADD o2 SUB o3 o4 MAX MIN. is_op==0 -> operand index.
    program = [
        (0, 0), (0, 1), (1, OP_ADD),
        (0, 2), (1, OP_SUB),
        (0, 3), (0, 4), (1, OP_MAX),
        (1, OP_MIN),
    ]
    noperands = 5

    def apply_op(code, a, b):
        if code == OP_ADD:
            return a + b
        if code == OP_SUB:
            return a - b
        if code == OP_MAX:
            return a if a > b else b
        return a if a < b else b

    def ref(seed):
        # ---- Pass 1: evaluate with a (conceptual) heap-allocated linked stack. ----
        stack = []
        for is_op, payload in program:
            if is_op == 0:
                stack.append(_clamp(_operand(seed, payload, mod, base, half), cap))
            else:
                b = stack.pop()
                a = stack.pop()
                stack.append(_clamp(apply_op(payload, a, b), cap))
        final = stack.pop()
        # ---- Pass 2: independent second traversal -- bounded operand checksum. ----
        checksum = 0
        for i in range(noperands):
            checksum = _clamp(checksum + _operand(seed, i, mod, base, half), cap)
        # Compose both passes into the scalar return.
        return _clamp(final + checksum, cap)

    seeds = [3, 17, 42, 8, 5, 0, 1, 2, 777, 778]
    exps = [ref(s) for s in seeds]
    assert len(set(exps)) >= 2, "idx=%d level3 must yield >=2 distinct values" % idx

    ntok = len(program)
    # Program is given as PARALLEL int arrays (an initialized `static const struct[] =
    # {...}` global would be misread by the gate's type-def extractor as a bogus user
    # type -> unprobeable signature). The heap linked-node stack is the structural core.
    prog_isop = ", ".join(str(is_op) for is_op, _ in program)
    prog_pay = ", ".join(str(p) for _, p in program)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "enum { TB_CAP_%d = %d };\n" % (idx, cap) +
        "enum { OP_ADD_%d = 0, OP_SUB_%d = 1, OP_MAX_%d = 2, OP_MIN_%d = 3 };\n\n"
        % (idx, idx, idx, idx) +
        "/* A singly-linked stack node holding one int value. */\n"
        "struct node_%d {\n" % idx +
        "    int value;\n"
        "    struct node_%d *next;\n" % idx +
        "};\n\n"
        "static int clamp_%d(int v) {\n" % idx +
        "    if (v > TB_CAP_%d) return TB_CAP_%d;\n" % (idx, idx) +
        "    if (v < -TB_CAP_%d) return -TB_CAP_%d;\n" % (idx, idx) +
        "    return v;\n"
        "}\n\n"
        "static int operand_%d(int seed, int i) {\n" % idx +
        "    return ((seed %% %d) + i * %d) %% %d - %d;\n" % (mod, base + 1, mod, half) +
        "}\n\n"
        "static int apply_%d(int code, int a, int b) {\n" % idx +
        "    if (code == OP_ADD_%d) return a + b;\n" % idx +
        "    if (code == OP_SUB_%d) return a - b;\n" % idx +
        "    if (code == OP_MAX_%d) return a > b ? a : b;\n" % idx +
        "    return a < b ? a : b;\n"
        "}\n\n"
        "/* Push a value onto the heap stack; returns the new head, old head on OOM. */\n"
        "static struct node_%d *push_%d(struct node_%d *head, int value, int *ok) {\n" % (idx, idx, idx) +
        "    struct node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) {\n"
        "        *ok = 0;\n"
        "        return head;\n"
        "    }\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int prog_isop[%d] = { %s };\n" % (ntok, prog_isop) +
        "    static const int prog_pay[%d] = { %s };\n" % (ntok, prog_pay) +
        "    /* Pass 1: evaluate with a heap-allocated linked stack. */\n"
        "    struct node_%d *head = NULL;\n" % idx +
        "    int ok = 1;\n"
        "    for (size_t t = 0; t < %d && ok; ++t) {\n" % ntok +
        "        if (prog_isop[t] == 0) {\n"
        "            head = push_%d(head, clamp_%d(operand_%d(seed, prog_pay[t])), &ok);\n"
        % (idx, idx, idx) +
        "        } else {\n"
        "            int b = 0, a = 0;\n"
        "            if (head != NULL) {\n"
        "                struct node_%d *t1 = head;\n" % idx +
        "                b = t1->value;\n"
        "                head = t1->next;\n"
        "                free(t1);\n"
        "            }\n"
        "            if (head != NULL) {\n"
        "                struct node_%d *t2 = head;\n" % idx +
        "                a = t2->value;\n"
        "                head = t2->next;\n"
        "                free(t2);\n"
        "            }\n"
        "            head = push_%d(head, clamp_%d(apply_%d(prog_pay[t], a, b)), &ok);\n"
        % (idx, idx, idx) +
        "        }\n"
        "    }\n"
        "    int final = (head != NULL) ? head->value : 0;\n"
        "    /* Drain and free every remaining node on every path (no leak). */\n"
        "    while (head != NULL) {\n"
        "        struct node_%d *t = head;\n" % idx +
        "        head = t->next;\n"
        "        free(t);\n"
        "    }\n"
        "    /* Pass 2: independent second traversal -- bounded operand checksum. */\n"
        "    int checksum = 0;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % noperands +
        "        checksum = clamp_%d(checksum + operand_%d(seed, i));\n" % (idx, idx) +
        "    }\n"
        "    /* Compose both passes into the scalar return. */\n"
        "    return clamp_%d(final + checksum);\n" % idx +
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 3) uses a heap-allocated singly-linked stack and TWO passes. Pass 1 evaluates the "
        "RPN program o0 o1 + o2 - o3 o4 max min: each operand mallocs a node holding its clamped value and "
        "links it at the head; each operator pops (unlinks and frees) up to two nodes, applies the binary op "
        "(never multiply) through a helper, and pushes the clamped result; every malloc is checked for NULL "
        "(ERR33-C) and every node is freed on every path including a final drain loop, so there is no leak. "
        "Pass 2 is an independent second traversal that accumulates a bounded, clamped checksum of the "
        "operands. The scalar return composes both: clamp(final_value + checksum). Every value is clamped "
        "to [-%d, %d] so per ISO C11 6.2.5 the int range is never exceeded and per SEI CERT INT32-C no "
        "signed overflow occurs on + or -. Distinct seeds yield distinct results, so the testbench "
        "discriminates against any constant-return stub." % (idx, cap, cap)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): evaluate the RPN program o0 o1 + o2 - o3 o4 max min "
            "(operand i = ((seed%%%d)+i*%d)%%%d-%d) with a heap-allocated linked-list stack (freeing every "
            "node), then in a second pass accumulate a clamped checksum of the operands; clamp every "
            "intermediate to [-%d,%d] and return clamp(final_value + checksum)."
            % (fn, mod, base + 1, mod, half, cap, cap)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "rpn eval (phase2 algorithmic)",
    }
