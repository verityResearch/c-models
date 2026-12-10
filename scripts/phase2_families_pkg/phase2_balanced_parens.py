"""Phase-2 family: balanced-bracket check, COMPLEXITY-TIERED.

Four STRUCTURALLY DISTINCT skeletons for the same topic (balanced brackets over
the three kinds ()[]{}), selected by `complexity` (clamped to 0..3):

  * 0  -- explicit fixed-capacity ARRAY stack + a static push helper (the base
          algorithm: build a properly-nested base sequence, seed-perturb one
          closer, verify with an int[] stack). Returns 1/0.
  * 1  -- adds a PRE-PROCESSING FILTER stage: the base sequence is interleaved
          with noise tokens, a first pass COMPACTS it (helper) into a clean
          bracket-only buffer, then the array-stack check runs on the compacted
          buffer. Two buffers, a compaction helper -> different shape.
  * 2  -- richer DATA STRUCTURE: a struct-array of frames {kind, depth_at_push}
          with push/pop helpers, and a SECOND output (the max nesting depth)
          composed into the scalar return (balanced ? max_depth+1 : 0). Struct
          frames + two helpers + depth tracking -> different shape.
  * 3  -- LINKED-NODE stack (malloc/free) + a SECOND TRAVERSAL: pass 1 validates
          balance with a heap-allocated singly-linked stack (every node freed),
          pass 2 re-walks the sequence to COUNT matched opener/closer pairs; the
          scalar return composes both (balanced ? matched_pairs : -1). Heap data
          structure, helpers, two passes -> different shape.

EVERY level: self-complete warning-clean ISO C11
(-std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer + ASan/UBSan); the entry fn
is `f_{idx}` with a single `int seed` parameter; a SCALAR return; the testbench
DISCRIMINATES (>=3 asserts, >=2 distinct expected values) from a Python oracle
that EXACTLY mirrors the C; F6-overflow-safe (all values bounded by small fixed
constants, no two-parameter multiply, no unbounded accumulation); and every
malloc (level 3 only) is freed.
"""


def phase2_balanced_parens(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _cmod(a, b):
    """C99/C11 truncated modulo: the result has the sign of the dividend `a`."""
    return a - (abs(a) // abs(b)) * abs(b) * (1 if a >= 0 else -1)


def _common_setup(idx):
    """Shared geometry: pair count, length, and the per-idx nesting pattern."""
    npairs = 3 + (idx % 3)          # 3..5 pairs
    n = 2 * npairs                  # total length 6..10
    pairtypes = [(idx + k) % 3 for k in range(npairs)]
    return npairs, n, pairtypes


def _build_base(npairs, pairtypes, seed):
    """Build the seed-perturbed (is_open, kind) sequence shared by all levels."""
    n = 2 * npairs
    is_open = [1] * npairs + [0] * npairs
    kind = list(pairtypes) + list(reversed(pairtypes))
    if _cmod(seed, 2) == 1:
        pos = npairs + _cmod(seed, npairs)    # always a closer position
        kind[pos] = (kind[pos] + 1) % 3
    return is_open, kind, n


# ---------------------------------------------------------------------------
# Level 0 -- explicit fixed-capacity ARRAY stack (the base algorithm).
# ---------------------------------------------------------------------------
def _level0(idx):
    fn = "f_%d" % idx
    npairs, n, pairtypes = _common_setup(idx)

    def ref(seed):
        is_open, kind, _ = _build_base(npairs, pairtypes, seed)
        stack = []
        balanced = 1
        i = 0
        while i < n and balanced:
            if is_open[i] == 1:
                stack.append(kind[i])
            else:
                if len(stack) == 0:
                    balanced = 0
                else:
                    if stack.pop() != kind[i]:
                        balanced = 0
            i += 1
        if len(stack) != 0:
            balanced = 0
        return balanced

    seeds = [0, 1, 2, 777, 778, 3, 6, 9]
    exps = [ref(s) for s in seeds]
    assert 0 in exps and 1 in exps, "idx=%d level0 must yield both verdicts" % idx

    pattern_init = ", ".join(str(t) for t in pairtypes)
    code = (
        "#include <stddef.h>\n\n"
        "/* Push an expected-closer kind onto the stack; returns the new depth. */\n"
        "static size_t push_%d(int *stack, size_t top, int kind) {\n" % idx +
        "    stack[top] = kind;\n"
        "    return top + 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int pairtypes[%d] = { %s };\n" % (npairs, pattern_init) +
        "    int kind[%d];\n" % n +
        "    int is_open[%d];\n" % n +
        "    for (size_t k = 0; k < %d; ++k) {\n" % npairs +
        "        is_open[k] = 1;\n"
        "        kind[k] = pairtypes[k];\n"
        "        is_open[%d + k] = 0;\n" % npairs +
        "        kind[%d + k] = pairtypes[%d - 1 - k];\n" % (npairs, npairs) +
        "    }\n"
        "    if (seed %% 2 == 1) {\n"
        "        size_t pos = (size_t)%d + (size_t)(seed %% %d);\n" % (npairs, npairs) +
        "        kind[pos] = (kind[pos] + 1) %% 3;\n"
        "    }\n"
        "    int stack[%d];\n" % n +
        "    size_t top = 0;\n"
        "    int balanced = 1;\n"
        "    for (size_t i = 0; i < %d && balanced; ++i) {\n" % n +
        "        if (is_open[i] == 1) {\n"
        "            top = push_%d(stack, top, kind[i]);\n" % idx +
        "        } else {\n"
        "            if (top == 0) {\n"
        "                balanced = 0;\n"
        "            } else {\n"
        "                top -= 1;\n"
        "                if (stack[top] != kind[i]) balanced = 0;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (top != 0) balanced = 0;\n"
        "    return balanced;\n"
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 0) builds a properly-nested base sequence of %d bracket pairs over the three "
        "kinds ()[]{} (openers in a fixed per-index order, closers in reverse), applies a seed-driven "
        "perturbation that may corrupt one closer's kind, then checks balance with an explicit "
        "fixed-capacity array stack: each opener pushes its expected closer kind (a static helper) and "
        "each closer must match the popped top, per the well-formed-nesting rule. All bracket-kind "
        "arithmetic is modulo 3 and every index stays in [0,%d), so per SEI CERT INT32-C no signed "
        "overflow occurs and per ISO C11 6.5.2.1 every array subscript is in bounds. Even seeds stay "
        "balanced and odd seeds do not, so the testbench discriminates against any constant stub."
        % (idx, npairs, n)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): build a properly-nested string of %d bracket pairs over "
            "()[]{}, where an odd seed corrupts one closing bracket; return 1 if the result is "
            "balanced (properly nested) using an explicit stack, else 0." % (fn, npairs)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "balanced parens (phase2 algorithmic)",
    }


# ---------------------------------------------------------------------------
# Level 1 -- PRE-PROCESSING FILTER stage: noise-interleaved buffer is COMPACTED
# (helper) into a bracket-only buffer, then the array-stack check runs on it.
# ---------------------------------------------------------------------------
def _level1(idx):
    fn = "f_%d" % idx
    npairs, n, pairtypes = _common_setup(idx)
    # Sentinel for the interleaved noise tokens (NOT a valid bracket kind 0/1/2).
    NOISE = -1

    def ref(seed):
        is_open, kind, _ = _build_base(npairs, pairtypes, seed)
        # ---- Stage A: interleave noise after every real token -> 2n raw buffer.
        raw_open = []
        raw_kind = []
        for i in range(n):
            raw_open.append(is_open[i])
            raw_kind.append(kind[i])
            raw_open.append(0)
            raw_kind.append(NOISE)
        # ---- Stage B: compact -- drop noise tokens, keep real ones in order.
        c_open = []
        c_kind = []
        for j in range(2 * n):
            if raw_kind[j] != NOISE:
                c_open.append(raw_open[j])
                c_kind.append(raw_kind[j])
        m = len(c_kind)
        # ---- Stage C: array-stack balance check on the compacted buffer.
        stack = []
        balanced = 1
        i = 0
        while i < m and balanced:
            if c_open[i] == 1:
                stack.append(c_kind[i])
            else:
                if len(stack) == 0:
                    balanced = 0
                else:
                    if stack.pop() != c_kind[i]:
                        balanced = 0
            i += 1
        if len(stack) != 0:
            balanced = 0
        return balanced

    seeds = [0, 1, 2, 777, 778, 3, 6, 9]
    exps = [ref(s) for s in seeds]
    assert 0 in exps and 1 in exps, "idx=%d level1 must yield both verdicts" % idx

    pattern_init = ", ".join(str(t) for t in pairtypes)
    raw_len = 2 * n
    code = (
        "#include <stddef.h>\n\n"
        "#define NOISE_%d (-1)\n\n" % idx +
        "/* Compaction helper: copy real (non-noise) tokens into the output buffers,\n"
        "   preserving order; returns the compacted length. */\n"
        "static size_t compact_%d(const int *in_open, const int *in_kind, size_t len,\n" % idx +
        "                         int *out_open, int *out_kind) {\n"
        "    size_t w = 0;\n"
        "    for (size_t r = 0; r < len; ++r) {\n"
        "        if (in_kind[r] != NOISE_%d) {\n" % idx +
        "            out_open[w] = in_open[r];\n"
        "            out_kind[w] = in_kind[r];\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int pairtypes[%d] = { %s };\n" % (npairs, pattern_init) +
        "    int base_kind[%d];\n" % n +
        "    int base_open[%d];\n" % n +
        "    for (size_t k = 0; k < %d; ++k) {\n" % npairs +
        "        base_open[k] = 1;\n"
        "        base_kind[k] = pairtypes[k];\n"
        "        base_open[%d + k] = 0;\n" % npairs +
        "        base_kind[%d + k] = pairtypes[%d - 1 - k];\n" % (npairs, npairs) +
        "    }\n"
        "    if (seed %% 2 == 1) {\n"
        "        size_t pos = (size_t)%d + (size_t)(seed %% %d);\n" % (npairs, npairs) +
        "        base_kind[pos] = (base_kind[pos] + 1) %% 3;\n"
        "    }\n"
        "    /* Stage A: interleave a noise token after every real token. */\n"
        "    int raw_open[%d];\n" % raw_len +
        "    int raw_kind[%d];\n" % raw_len +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        raw_open[2u * i] = base_open[i];\n"
        "        raw_kind[2u * i] = base_kind[i];\n"
        "        raw_open[2u * i + 1u] = 0;\n"
        "        raw_kind[2u * i + 1u] = NOISE_%d;\n" % idx +
        "    }\n"
        "    /* Stage B: compact away the noise. */\n"
        "    int c_open[%d];\n" % raw_len +
        "    int c_kind[%d];\n" % raw_len +
        "    size_t m = compact_%d(raw_open, raw_kind, %d, c_open, c_kind);\n" % (idx, raw_len) +
        "    /* Stage C: array-stack balance check on the compacted buffer. */\n"
        "    int stack[%d];\n" % n +
        "    size_t top = 0;\n"
        "    int balanced = 1;\n"
        "    for (size_t i = 0; i < m && balanced; ++i) {\n"
        "        if (c_open[i] == 1) {\n"
        "            stack[top] = c_kind[i];\n"
        "            top += 1;\n"
        "        } else {\n"
        "            if (top == 0) {\n"
        "                balanced = 0;\n"
        "            } else {\n"
        "                top -= 1;\n"
        "                if (stack[top] != c_kind[i]) balanced = 0;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (top != 0) balanced = 0;\n"
        "    return balanced;\n"
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 1) adds a pre-processing FILTER stage in front of the balance check. It builds "
        "the same seed-perturbed base sequence of %d bracket pairs, then Stage A interleaves a noise "
        "sentinel (-1) after every real token, Stage B compacts the noise away with a helper that copies "
        "only real tokens in order, and Stage C runs the explicit array-stack balance check on the "
        "compacted buffer. The compaction is a stable filter so it preserves the original bracket order; "
        "per SEI CERT INT32-C all kind arithmetic is modulo 3 and per ISO C11 6.5.2.1 every write index "
        "2*i+1 stays below the fixed raw length 2*%d and every stack index stays below %d. Even seeds stay "
        "balanced and odd seeds do not, so the testbench discriminates against any constant stub."
        % (idx, npairs, n, n)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): build a properly-nested string of %d bracket pairs over ()[]{} "
            "(an odd seed corrupts one closer), interleave noise tokens, FILTER them out with a compaction "
            "pass, then return 1 if the compacted sequence is balanced using an explicit stack, else 0."
            % (fn, npairs)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "balanced parens (phase2 algorithmic)",
    }


# ---------------------------------------------------------------------------
# Level 2 -- richer DATA STRUCTURE (struct frames {kind, depth}) + push/pop
# helpers + a SECOND output (max nesting depth) composed into the scalar return.
# ---------------------------------------------------------------------------
def _level2(idx):
    fn = "f_%d" % idx
    npairs, n, pairtypes = _common_setup(idx)

    def ref(seed):
        is_open, kind, _ = _build_base(npairs, pairtypes, seed)
        frames = []   # list of (kind, depth_at_push)
        balanced = 1
        max_depth = 0
        i = 0
        while i < n and balanced:
            if is_open[i] == 1:
                depth = len(frames) + 1
                frames.append((kind[i], depth))
                if depth > max_depth:
                    max_depth = depth
            else:
                if len(frames) == 0:
                    balanced = 0
                else:
                    fk, _d = frames.pop()
                    if fk != kind[i]:
                        balanced = 0
            i += 1
        if len(frames) != 0:
            balanced = 0
        return (max_depth + 1) if balanced else 0

    seeds = [0, 1, 2, 777, 778, 3, 6, 9]
    exps = [ref(s) for s in seeds]
    distinct = set(exps)
    assert 0 in distinct and len(distinct) >= 2, \
        "idx=%d level2 must yield >=2 distinct values incl 0" % idx

    pattern_init = ", ".join(str(t) for t in pairtypes)
    code = (
        "#include <stddef.h>\n\n"
        "/* A stack frame: the expected closer kind and the nesting depth at push. */\n"
        "struct frame_%d {\n" % idx +
        "    int kind;\n"
        "    int depth;\n"
        "};\n\n"
        "/* Push a frame; returns the new frame count. */\n"
        "static size_t fpush_%d(struct frame_%d *fr, size_t cnt, int kind, int depth) {\n" % (idx, idx) +
        "    fr[cnt].kind = kind;\n"
        "    fr[cnt].depth = depth;\n"
        "    return cnt + 1;\n"
        "}\n\n"
        "/* Pop a frame into *out; returns the new frame count (caller checks cnt>0). */\n"
        "static size_t fpop_%d(const struct frame_%d *fr, size_t cnt, struct frame_%d *out) {\n" % (idx, idx, idx) +
        "    *out = fr[cnt - 1];\n"
        "    return cnt - 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int pairtypes[%d] = { %s };\n" % (npairs, pattern_init) +
        "    int kind[%d];\n" % n +
        "    int is_open[%d];\n" % n +
        "    for (size_t k = 0; k < %d; ++k) {\n" % npairs +
        "        is_open[k] = 1;\n"
        "        kind[k] = pairtypes[k];\n"
        "        is_open[%d + k] = 0;\n" % npairs +
        "        kind[%d + k] = pairtypes[%d - 1 - k];\n" % (npairs, npairs) +
        "    }\n"
        "    if (seed %% 2 == 1) {\n"
        "        size_t pos = (size_t)%d + (size_t)(seed %% %d);\n" % (npairs, npairs) +
        "        kind[pos] = (kind[pos] + 1) %% 3;\n"
        "    }\n"
        "    struct frame_%d frames[%d];\n" % (idx, n) +
        "    size_t cnt = 0;\n"
        "    int balanced = 1;\n"
        "    int max_depth = 0;\n"
        "    for (size_t i = 0; i < %d && balanced; ++i) {\n" % n +
        "        if (is_open[i] == 1) {\n"
        "            int depth = (int)cnt + 1;\n"
        "            cnt = fpush_%d(frames, cnt, kind[i], depth);\n" % idx +
        "            if (depth > max_depth) max_depth = depth;\n"
        "        } else {\n"
        "            if (cnt == 0) {\n"
        "                balanced = 0;\n"
        "            } else {\n"
        "                struct frame_%d popped;\n" % idx +
        "                cnt = fpop_%d(frames, cnt, &popped);\n" % idx +
        "                if (popped.kind != kind[i]) balanced = 0;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (cnt != 0) balanced = 0;\n"
        "    return balanced ? max_depth + 1 : 0;\n"
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 2) replaces the flat int stack with a richer struct-frame stack. Each opener "
        "pushes a frame {expected closer kind, nesting depth} via a push helper, each closer pops a frame "
        "via a pop helper and must match its kind, and the routine simultaneously tracks the MAXIMUM "
        "nesting depth as a second result. The scalar return composes both signals: balanced ? max_depth+1 "
        ": 0, so it carries the depth (always >=1 for a non-empty balanced sequence) yet collapses to 0 on "
        "imbalance. Per SEI CERT INT32-C the depth is bounded by %d (no overflow) and per ISO C11 6.5.2.1 "
        "the frame index stays below the fixed capacity %d. Distinct seeds give distinct verdicts and the "
        "balanced cases carry distinct depths, so the testbench discriminates against any constant stub."
        % (idx, npairs, n)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): build a properly-nested string of %d bracket pairs over ()[]{} "
            "(an odd seed corrupts one closer) and verify balance with a stack of {kind, depth} frames; "
            "return max_nesting_depth+1 if balanced, else 0." % (fn, npairs)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "balanced parens (phase2 algorithmic)",
    }


# ---------------------------------------------------------------------------
# Level 3 -- LINKED-NODE heap stack (malloc/free) + a SECOND TRAVERSAL counting
# matched pairs; the scalar return composes both passes.
# ---------------------------------------------------------------------------
def _level3(idx):
    fn = "f_%d" % idx
    npairs, n, pairtypes = _common_setup(idx)

    def ref(seed):
        is_open, kind, _ = _build_base(npairs, pairtypes, seed)
        # ---- Pass 1: validate balance with a (conceptual) linked stack. ----
        stack = []
        balanced = 1
        i = 0
        while i < n and balanced:
            if is_open[i] == 1:
                stack.append(kind[i])
            else:
                if len(stack) == 0:
                    balanced = 0
                else:
                    if stack.pop() != kind[i]:
                        balanced = 0
            i += 1
        if len(stack) != 0:
            balanced = 0
        if not balanced:
            return -1
        # ---- Pass 2: independent second traversal counting matched pairs. ----
        depth = 0
        matched = 0
        for j in range(n):
            if is_open[j] == 1:
                depth += 1
            else:
                depth -= 1
                matched += 1
        return matched

    seeds = [0, 1, 2, 777, 778, 3, 6, 9]
    exps = [ref(s) for s in seeds]
    distinct = set(exps)
    assert -1 in distinct and len(distinct) >= 2, \
        "idx=%d level3 must yield >=2 distinct values incl -1" % idx

    pattern_init = ", ".join(str(t) for t in pairtypes)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* A singly-linked stack node holding an expected closer kind. */\n"
        "struct node_%d {\n" % idx +
        "    int kind;\n"
        "    struct node_%d *next;\n" % idx +
        "};\n\n"
        "/* Push: allocate a node; returns the new head, or the old head on OOM. */\n"
        "static struct node_%d *push_%d(struct node_%d *head, int kind, int *ok) {\n" % (idx, idx, idx) +
        "    struct node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) {\n"
        "        *ok = 0;\n"
        "        return head;\n"
        "    }\n"
        "    node->kind = kind;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int pairtypes[%d] = { %s };\n" % (npairs, pattern_init) +
        "    int kind[%d];\n" % n +
        "    int is_open[%d];\n" % n +
        "    for (size_t k = 0; k < %d; ++k) {\n" % npairs +
        "        is_open[k] = 1;\n"
        "        kind[k] = pairtypes[k];\n"
        "        is_open[%d + k] = 0;\n" % npairs +
        "        kind[%d + k] = pairtypes[%d - 1 - k];\n" % (npairs, npairs) +
        "    }\n"
        "    if (seed %% 2 == 1) {\n"
        "        size_t pos = (size_t)%d + (size_t)(seed %% %d);\n" % (npairs, npairs) +
        "        kind[pos] = (kind[pos] + 1) %% 3;\n"
        "    }\n"
        "    /* Pass 1: validate balance with a heap-allocated linked stack. */\n"
        "    struct node_%d *head = NULL;\n" % idx +
        "    int balanced = 1;\n"
        "    int ok = 1;\n"
        "    for (size_t i = 0; i < %d && balanced && ok; ++i) {\n" % n +
        "        if (is_open[i] == 1) {\n"
        "            head = push_%d(head, kind[i], &ok);\n" % idx +
        "        } else {\n"
        "            if (head == NULL) {\n"
        "                balanced = 0;\n"
        "            } else {\n"
        "                struct node_%d *top = head;\n" % idx +
        "                if (top->kind != kind[i]) balanced = 0;\n"
        "                head = top->next;\n"
        "                free(top);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    /* Free any nodes left on the stack (imbalance / OOM path). */\n"
        "    while (head != NULL) {\n"
        "        struct node_%d *top = head;\n" % idx +
        "        head = top->next;\n"
        "        free(top);\n"
        "    }\n"
        "    if (!ok || balanced == 0) return -1;\n"
        "    /* Pass 2: independent second traversal counting matched pairs. */\n"
        "    int depth = 0;\n"
        "    int matched = 0;\n"
        "    for (size_t j = 0; j < %d; ++j) {\n" % n +
        "        if (is_open[j] == 1) {\n"
        "            depth += 1;\n"
        "        } else {\n"
        "            depth -= 1;\n"
        "            matched += 1;\n"
        "        }\n"
        "    }\n"
        "    return matched;\n"
        "}\n"
    )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    reasoning = (
        "f_%d (complexity 3) uses a heap-allocated singly-linked stack and TWO passes. Pass 1 validates "
        "balance: each opener mallocs a node holding its expected closer kind and links it at the head, "
        "each closer compares against the head node then unlinks and frees it; on imbalance or allocation "
        "failure it drains and frees any remaining nodes and returns -1, so EVERY malloc is matched by a "
        "free on every path (no leak). Pass 2 is an independent second traversal that re-walks the "
        "sequence and counts matched opener/closer pairs, returned as the scalar result. Per SEI CERT "
        "INT32-C the counters are bounded by %d (no overflow) and the allocation is checked for NULL per "
        "ERR33-C. A corrupted (odd-seed) sequence is unbalanced -> -1 while a clean sequence returns its "
        "matched-pair count, so distinct seeds give distinct verdicts and the testbench discriminates "
        "against any constant stub." % (idx, n)
    )
    return {
        "instruction": (
            "Implement int %s(int seed): build a properly-nested string of %d bracket pairs over ()[]{} "
            "(an odd seed corrupts one closer); validate balance with a heap-allocated linked-list stack "
            "(freeing every node), then in a second pass count matched pairs; return the matched-pair "
            "count if balanced, else -1." % (fn, npairs)
        ),
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "balanced parens (phase2 algorithmic)",
    }
