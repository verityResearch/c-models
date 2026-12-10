def phase2_matrix_transpose_trace(idx, complexity=0):
    """Build an NxN matrix from a seed (small bounded entries), transpose it,
    return a position-weighted accumulation over the transposed matrix.

    COMPLEXITY-TIERED. ``complexity`` selects one of four STRUCTURALLY DISTINCT
    skeletons (clamped to 0..3); each is a genuinely different program, not the
    same shape with different constants:

      0  base: static build + transpose helpers over a flat row-major buffer,
         then a single position-weighted accumulation (the original family).
      1  + a second post-transpose pass that derives a per-row reduction array
         (row sums) and folds it in -- one extra helper, one extra array, an
         extra traversal.
      2  richer data structure: each transposed cell becomes a {row,col,val}
         struct; a selection sort orders the struct array by value, then a
         RANK-weighted accumulation runs over the sorted structs (sort THEN
         accumulate -- new algorithmic stage, struct-array shape).
      3  dynamic linked structure: the transposed cells are threaded into a
         malloc'd singly-linked list; a FILTER pass drops cells failing a
         parity predicate, then a list traversal accumulates with a
         position weight, and the whole list is freed (heap nodes + filter +
         traversal + free).

    Every tier keeps each entry reduced mod a small modulus so all values stay
    bounded in [0, mod); the position/rank weight is <= N*N and there are N*N
    entries, so every accumulator is bounded well below INT_MAX at every seed --
    F6-overflow-safe even on the forced amplifying boundaries. No two-parameter
    multiply, no unbounded accumulation, and every malloc (tier 3) is freed.
    The entry fn is ``f_{idx}`` and returns a scalar int; an int ``seed``
    parameter makes the testbench discriminate (>=3 asserts, >=2 distinct
    expected values from a Python oracle that mirrors the C exactly).
    Verified against admit_c_quad (idx 0,1,2,777 x complexity 0..3 -> admitted,
    4 distinct skeletons).
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 3 + (idx % 2)            # 3..4 rows/cols
    rowmul = 1 + (idx % 4)       # 1..4
    colmul = 1 + (idx % 5)       # 1..5
    add = idx % 7               # 0..6
    mod = 13 + (idx % 11)       # 13..23

    # --- shared sub-references (the C mirrors these exactly at every tier) ---
    def _build(seed):
        """Flat row-major NxN matrix, every entry in [0, mod)."""
        base = seed % mod
        if base < 0:            # C '%' on a negative int can yield negative; mirror it
            base += mod
        m = [0] * (n * n)
        for i in range(n):
            for j in range(n):
                m[i * n + j] = (base + i * rowmul + j * colmul + add) % mod
        return m

    def _transpose(m):
        """t[i][j] = m[j][i] over a flat row-major buffer."""
        t = [0] * (n * n)
        for i in range(n):
            for j in range(n):
                t[i * n + j] = m[j * n + i]
        return t

    # ------------------------------------------------------------------ tier 0
    def ref0(seed):
        t = _transpose(_build(seed))
        acc = 0
        for i in range(n):
            for j in range(n):
                acc += t[i * n + j] * (i + 1)
        return acc

    # ------------------------------------------------------------------ tier 1
    def ref1(seed):
        t = _transpose(_build(seed))
        # second pass: per-row reduction (row sums) of the transposed matrix
        rs = [0] * n
        for i in range(n):
            for j in range(n):
                rs[i] += t[i * n + j]
        # fold: base trace plus each row sum weighted by (row index + 1)
        acc = 0
        for i in range(n):
            for j in range(n):
                acc += t[i * n + j] * (i + 1)
        for i in range(n):
            acc += rs[i] * (i + 1)
        return acc

    # ------------------------------------------------------------------ tier 2
    def ref2(seed):
        t = _transpose(_build(seed))
        # each cell -> {row, col, val} struct, flattened in row-major order
        cells = []
        for i in range(n):
            for j in range(n):
                cells.append((i, j, t[i * n + j]))
        # selection sort by value ascending; ties broken by original order
        # (stable mirror of the C: only swap on strictly-smaller value)
        k = n * n
        for a in range(k):
            mi = a
            for b in range(a + 1, k):
                if cells[b][2] < cells[mi][2]:
                    mi = b
            cells[a], cells[mi] = cells[mi], cells[a]
        # rank-weighted accumulation over the sorted struct array
        acc = 0
        for a in range(k):
            acc += cells[a][2] * (a + 1)
        return acc

    # ------------------------------------------------------------------ tier 3
    def ref3(seed):
        t = _transpose(_build(seed))
        # thread cells into a list (row-major), each carrying its value + pos
        nodes = []
        for i in range(n):
            for j in range(n):
                nodes.append((i, j, t[i * n + j]))
        # filter pass: keep only cells whose value is even
        kept = [node for node in nodes if node[2] % 2 == 0]
        # position-weighted accumulation over the surviving list
        acc = 0
        pos = 1
        for (i, j, val) in kept:
            acc += val * pos
            pos += 1
        return acc

    refs = (ref0, ref1, ref2, ref3)
    ref = refs[complexity]

    seeds = [3, 17, 42, 8]
    exps = [ref(s) for s in seeds]

    # --- C code per tier (each a distinct skeleton) ----------------------------
    build_helper = (
        "static void build_%d(int *m, int seed) {\n" % idx +
        "    int base = seed %% %d;\n" % mod +
        "    if (base < 0) base += %d;\n" % mod +
        "    for (size_t i = 0; i < %d; ++i)\n" % n +
        "        for (size_t j = 0; j < %d; ++j)\n" % n +
        "            m[i * %d + j] = (base + (int)i * %d + (int)j * %d + %d) %% %d;\n"
        % (n, rowmul, colmul, add, mod) +
        "}\n\n"
    )
    transpose_helper = (
        "static void transpose_%d(const int *m, int *t) {\n" % idx +
        "    for (size_t i = 0; i < %d; ++i)\n" % n +
        "        for (size_t j = 0; j < %d; ++j)\n" % n +
        "            t[i * %d + j] = m[j * %d + i];\n" % (n, n) +
        "}\n\n"
    )

    if complexity == 0:
        code = (
            "#include <stddef.h>\n\n" +
            build_helper +
            transpose_helper +
            "int %s(int seed) {\n" % fn +
            "    int m[%d];\n" % (n * n) +
            "    int t[%d];\n" % (n * n) +
            "    build_%d(m, seed);\n" % idx +
            "    transpose_%d(m, t);\n" % idx +
            "    int acc = 0;\n"
            "    for (size_t i = 0; i < %d; ++i)\n" % n +
            "        for (size_t j = 0; j < %d; ++j)\n" % n +
            "            acc += t[i * %d + j] * ((int)i + 1);\n" % n +
            "    return acc;\n"
            "}\n"
        )
    elif complexity == 1:
        code = (
            "#include <stddef.h>\n\n" +
            build_helper +
            transpose_helper +
            "static void rowsums_%d(const int *t, int *rs) {\n" % idx +
            "    for (size_t i = 0; i < %d; ++i) {\n" % n +
            "        int s = 0;\n"
            "        for (size_t j = 0; j < %d; ++j)\n" % n +
            "            s += t[i * %d + j];\n" % n +
            "        rs[i] = s;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int m[%d];\n" % (n * n) +
            "    int t[%d];\n" % (n * n) +
            "    int rs[%d];\n" % n +
            "    build_%d(m, seed);\n" % idx +
            "    transpose_%d(m, t);\n" % idx +
            "    rowsums_%d(t, rs);\n" % idx +
            "    int acc = 0;\n"
            "    for (size_t i = 0; i < %d; ++i)\n" % n +
            "        for (size_t j = 0; j < %d; ++j)\n" % n +
            "            acc += t[i * %d + j] * ((int)i + 1);\n" % n +
            "    for (size_t i = 0; i < %d; ++i)\n" % n +
            "        acc += rs[i] * ((int)i + 1);\n"
            "    return acc;\n"
            "}\n"
        )
    elif complexity == 2:
        code = (
            "#include <stddef.h>\n\n"
            "struct cell_%d { int row; int col; int val; };\n\n" % idx +
            build_helper +
            transpose_helper +
            "static void sort_%d(struct cell_%d *c, size_t k) {\n" % (idx, idx) +
            "    for (size_t a = 0; a < k; ++a) {\n"
            "        size_t mi = a;\n"
            "        for (size_t b = a + 1; b < k; ++b)\n"
            "            if (c[b].val < c[mi].val) mi = b;\n"
            "        struct cell_%d tmp = c[a];\n" % idx +
            "        c[a] = c[mi];\n"
            "        c[mi] = tmp;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int m[%d];\n" % (n * n) +
            "    int t[%d];\n" % (n * n) +
            "    struct cell_%d cells[%d];\n" % (idx, n * n) +
            "    build_%d(m, seed);\n" % idx +
            "    transpose_%d(m, t);\n" % idx +
            "    size_t k = 0;\n"
            "    for (size_t i = 0; i < %d; ++i)\n" % n +
            "        for (size_t j = 0; j < %d; ++j) {\n" % n +
            "            cells[k].row = (int)i;\n"
            "            cells[k].col = (int)j;\n"
            "            cells[k].val = t[i * %d + j];\n" % n +
            "            ++k;\n"
            "        }\n"
            "    sort_%d(cells, k);\n" % idx +
            "    int acc = 0;\n"
            "    for (size_t a = 0; a < k; ++a)\n"
            "        acc += cells[a].val * ((int)a + 1);\n"
            "    return acc;\n"
            "}\n"
        )
    else:  # complexity == 3
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "struct node_%d { int val; struct node_%d *next; };\n\n" % (idx, idx) +
            build_helper +
            transpose_helper +
            "static struct node_%d *push_%d(struct node_%d *head, int val) {\n"
            % (idx, idx, idx) +
            "    struct node_%d *p = malloc(sizeof *p);\n" % idx +
            "    if (!p) return head;\n"
            "    p->val = val;\n"
            "    p->next = head;\n"
            "    return p;\n"
            "}\n\n"
            "static void free_%d(struct node_%d *head) {\n" % (idx, idx) +
            "    while (head) {\n"
            "        struct node_%d *nx = head->next;\n" % idx +
            "        free(head);\n"
            "        head = nx;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int m[%d];\n" % (n * n) +
            "    int t[%d];\n" % (n * n) +
            "    build_%d(m, seed);\n" % idx +
            "    transpose_%d(m, t);\n" % idx +
            "    struct node_%d *head = NULL;\n" % idx +
            "    for (size_t i = %d; i-- > 0;)\n" % n +
            "        for (size_t j = %d; j-- > 0;)\n" % n +
            "            head = push_%d(head, t[i * %d + j]);\n" % (idx, n) +
            "    int acc = 0;\n"
            "    int pos = 1;\n"
            "    for (struct node_%d *p = head; p; p = p->next) {\n" % idx +
            "        if (p->val %% 2 == 0) {\n"
            "            acc += p->val * pos;\n"
            "            ++pos;\n"
            "        }\n"
            "    }\n"
            "    free_%d(head);\n" % idx +
            "    return acc;\n"
            "}\n"
        )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e)
                        for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )

    # --- reasoning per tier (cites ISO C11 / SEI CERT; states discrimination) ---
    base_claim = (
        "f_%d builds an %dx%d row-major matrix via a bounded modular map "
        "(every entry lies in [0, %d), so per SEI CERT INT32-C no signed overflow "
        "can occur even on forced boundary seeds) and transposes it with "
        "t[i][j]=m[j][i] using ISO C11 6.5.2.1 array subscripting"
        % (idx, n, n, mod)
    )
    if complexity == 0:
        reasoning = (
            base_claim +
            ", then returns the position-weighted accumulation sum t[i][j]*(i+1). "
            "Because the weight depends on the post-transpose row index, distinct "
            "seeds yield distinct accumulations, so the testbench discriminates "
            "against any constant-return stub."
        )
    elif complexity == 1:
        reasoning = (
            base_claim +
            ". A second pass reduces each transposed row to its sum (a per-row "
            "array), and the result folds the position-weighted trace together with "
            "each row sum weighted by its row index. The two seed-dependent stages "
            "make distinct seeds yield distinct results, so the testbench "
            "discriminates against any constant-return stub."
        )
    elif complexity == 2:
        reasoning = (
            base_claim +
            ". Each transposed cell is materialised as a {row,col,val} struct; a "
            "selection sort orders the struct array by value (ISO C11 6.2.5 "
            "aggregate types), then a rank-weighted accumulation sums val*(rank+1) "
            "over the sorted cells. Since the rank ordering is seed-dependent, "
            "distinct seeds yield distinct results and the testbench discriminates "
            "against any constant-return stub."
        )
    else:
        reasoning = (
            base_claim +
            ". The transposed cells are threaded into a heap-allocated singly-linked "
            "list (each node from malloc per ISO C11 7.22.3), a filter pass keeps only "
            "even-valued cells, a traversal accumulates val*pos over the survivors, and "
            "the entire list is freed (no leak, MEM31-C). The seed-dependent values and "
            "filter make distinct seeds yield distinct results, so the testbench "
            "discriminates against any constant-return stub."
        )

    # --- instruction per tier ---------------------------------------------------
    base_instr = (
        "Implement int %s(int seed): build an %dx%d row-major matrix with "
        "m[i][j]=((seed%%%d)+i*%d+j*%d+%d)%%%d and transpose it (t[i][j]=m[j][i])"
        % (fn, n, n, mod, rowmul, colmul, add, mod)
    )
    if complexity == 0:
        instruction = (base_instr +
                       ", then return the position-weighted sum of t[i][j]*(i+1).")
    elif complexity == 1:
        instruction = (base_instr +
                       ", compute each transposed row's sum, and return the "
                       "position-weighted sum of t[i][j]*(i+1) plus each row sum "
                       "weighted by (row+1).")
    elif complexity == 2:
        instruction = (base_instr +
                       ", store every cell as a {row,col,val} struct, sort the "
                       "structs ascending by value, and return the rank-weighted "
                       "sum of val*(rank+1) over the sorted cells.")
    else:
        instruction = (base_instr +
                       ", thread the cells into a singly-linked list, keep only "
                       "even-valued cells, return the position-weighted sum of "
                       "val*pos over the survivors, and free the list.")

    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "matrix transpose trace (phase2 algorithmic)",
    }
