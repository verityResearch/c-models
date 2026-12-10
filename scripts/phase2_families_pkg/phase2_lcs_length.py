def phase2_lcs_length(idx, complexity=0):
    """Longest-common-subsequence LENGTH of seed-derived strings, complexity-tiered.

    Four STRUCTURALLY DISTINCT skeletons over the same LCS theme; each passes the real
    admit_c_quad gate (warning-clean ISO C11 + ASan/UBSan, F6-safe, leak-free) with an int
    `seed` parameter that discriminates (>=3 asserts, >=2 distinct expecteds from a Python
    oracle that EXACTLY mirrors the emitted C).

      complexity 0: classic (m+1)x(n+1) 2D DP table on the heap (the original family).
      complexity 1: a pre-pass TRANSFORM stage (folds each char through a small permutation)
                    then a SPACE-OPTIMIZED rolling 1D DP (prev/curr arrays swapped per row) --
                    a different memory shape and an extra processing stage.
      complexity 2: a richer DATA STRUCTURE (each string packed into a `struct Seq` with build/
                    free helpers) plus a SECOND traversal -- LCS(A,B) and LCS(A,reverse(B)) are
                    both computed and the MAX returned (two cores composed).
      complexity 3: a multi-STAGE pipeline -- a third sequence C is sorted (insertion sort) THEN
                    deduped (extra stages), one operand is held in a singly-linked NODE list, the
                    2D LCS of (A,B) is taken, and a post-aggregation adds the count of distinct
                    values surviving the sort+dedup. More helpers, more nesting.

    F6-safe across all levels: tiny alphabet (alpha=5), all string lengths are small compile-time
    constants, every char stays in (-alpha,alpha), every DP cell is bounded by min(m,n), and the
    final post-aggregations add at most a small constant -- no two-param multiply, no unbounded
    accumulation. Every malloc is freed before return.
    Verified against admit_c_quad (idx 0,1,2,777 x complexity 0..3 -> admitted, 4 distinct skeletons).
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    alpha = 5                    # small alphabet -> meaningful, seed-variable LCS overlap
    m = 7 + (idx % 3)            # length of string A: 7..9
    n = 7 + ((idx // 2) % 3)     # length of string B: 7..9 (decoupled from m)
    amul = 1 + (idx % 4)         # 1..4 (A's progression step)
    aadd = idx % 6

    # --- shared sequence builders (the Python oracle mirrors the emitted C EXACTLY) ---------
    def _seq_a(seed):
        base_a = seed % alpha
        return [(base_a + i * amul + aadd) % alpha for i in range(m)]

    def _seq_b(seed, bmul, badd):
        base_b = ((seed % alpha) + (seed // alpha) % alpha) % alpha
        return [(base_b + j * bmul + badd) % alpha for j in range(n)]

    def _lcs(sa, sb):
        ma, nb = len(sa), len(sb)
        dp = [[0] * (nb + 1) for _ in range(ma + 1)]
        for i in range(1, ma + 1):
            for j in range(1, nb + 1):
                if sa[i - 1] == sb[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    a, b = dp[i - 1][j], dp[i][j - 1]
                    dp[i][j] = a if a >= b else b
        return dp[ma][nb]

    # Level-1 transform: fold each char through a fixed permutation of {0..alpha-1}.
    # perm[k] = (k * 2 + 1) % alpha is a permutation for alpha=5 (gcd(2,5)=1). Mirrored in C.
    def _perm(k):
        return (k * 2 + 1) % alpha

    # ---- per-level Python oracle (mirrors the emitted C for that level exactly) -----------
    def _ref0(seed, bmul, badd):
        return _lcs(_seq_a(seed), _seq_b(seed, bmul, badd))

    def _ref1(seed, bmul, badd):
        sa = [_perm(v) for v in _seq_a(seed)]
        sb = [_perm(v) for v in _seq_b(seed, bmul, badd)]
        return _lcs(sa, sb)

    def _ref2(seed, bmul, badd):
        sa = _seq_a(seed)
        sb = _seq_b(seed, bmul, badd)
        sb_rev = list(reversed(sb))
        f = _lcs(sa, sb)
        r = _lcs(sa, sb_rev)
        return f if f >= r else r

    def _ref3(seed, bmul, badd):
        sa = _seq_a(seed)
        sb = _seq_b(seed, bmul, badd)
        # third sequence C derived from A+B sums, then sort + dedup (extra stages)
        kc = m if m <= n else n
        sc = [(sa[t] + sb[t]) % alpha for t in range(kc)]
        sc.sort()                       # insertion sort in C
        # dedup adjacent -> count of distinct survivors
        distinct = 0
        prev = -1
        for v in sc:
            if v != prev:
                distinct += 1
                prev = v
        core = _lcs(sa, sb)
        return core + distinct          # post-aggregation; distinct in [1, alpha]

    _refs = {0: _ref0, 1: _ref1, 2: _ref2, 3: _ref3}
    _ref = _refs[complexity]

    candidate_seeds = list(range(1, 40))

    def _eval(bmul, badd):
        seeds = candidate_seeds[:4]
        exps = [_ref(s, bmul, badd) for s in seeds]
        k = 4
        while len(set(exps)) < 2 and k < len(candidate_seeds):
            seeds.append(candidate_seeds[k])
            exps.append(_ref(candidate_seeds[k], bmul, badd))
            k += 1
        return seeds, exps, len(set(exps))

    # Default phase, then a deterministic repair scan over (bmul, badd) for the rare collapse.
    bmul = 1 + (idx % 5)         # 1..5 (B's progression step)
    badd = (idx + 2) % 9
    seeds, exps, ndist = _eval(bmul, badd)
    if ndist < 2:
        found = False
        for bm in range(1, alpha + 1):
            for db in range(0, 9):
                bd = (idx + 2 + db) % 9
                s2, e2, nd2 = _eval(bm, bd)
                if nd2 >= 2:
                    bmul, badd, seeds, exps = bm, bd, s2, e2
                    found = True
                    break
            if found:
                break

    # --- emit C for the selected level ----------------------------------------------------
    if complexity == 0:
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "static void fill_%d(int *s, size_t len, int base, int mul, int add) {\n" % idx +
            "    for (size_t i = 0; i < len; ++i)\n"
            "        s[i] = ((base + (int)i * mul + add) %% %d);\n" % alpha +
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            "    const size_t n = %d;\n" % n +
            "    int base_a = seed %% %d;\n" % alpha +
            "    int base_b = ((seed %% %d) + (seed / %d) %% %d) %% %d;\n" % (alpha, alpha, alpha, alpha) +
            "    int sa[%d];\n" % m +
            "    int sb[%d];\n" % n +
            "    fill_%d(sa, m, base_a, %d, %d);\n" % (idx, amul, aadd) +
            "    fill_%d(sb, n, base_b, %d, %d);\n" % (idx, bmul, badd) +
            "    int *dp = malloc((m + 1) * (n + 1) * sizeof(int));\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i <= m; ++i)\n"
            "        for (size_t j = 0; j <= n; ++j)\n"
            "            dp[i * (n + 1) + j] = 0;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        for (size_t j = 1; j <= n; ++j) {\n"
            "            if (sa[i - 1] == sb[j - 1]) {\n"
            "                dp[i * (n + 1) + j] = dp[(i - 1) * (n + 1) + (j - 1)] + 1;\n"
            "            } else {\n"
            "                int up = dp[(i - 1) * (n + 1) + j];\n"
            "                int left = dp[i * (n + 1) + (j - 1)];\n"
            "                dp[i * (n + 1) + j] = up >= left ? up : left;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    int result = dp[m * (n + 1) + n];\n"
            "    free(dp);\n"
            "    return result;\n"
            "}\n"
        )
    elif complexity == 1:
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "static int perm_%d(int k) {\n" % idx +
            "    return (k * 2 + 1) %% %d;\n" % alpha +
            "}\n\n"
            "static void fill_%d(int *s, size_t len, int base, int mul, int add) {\n" % idx +
            "    for (size_t i = 0; i < len; ++i)\n"
            "        s[i] = perm_%d((base + (int)i * mul + add) %% %d);\n" % (idx, alpha) +
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            "    const size_t n = %d;\n" % n +
            "    int base_a = seed %% %d;\n" % alpha +
            "    int base_b = ((seed %% %d) + (seed / %d) %% %d) %% %d;\n" % (alpha, alpha, alpha, alpha) +
            "    int sa[%d];\n" % m +
            "    int sb[%d];\n" % n +
            "    fill_%d(sa, m, base_a, %d, %d);\n" % (idx, amul, aadd) +
            "    fill_%d(sb, n, base_b, %d, %d);\n" % (idx, bmul, badd) +
            "    /* space-optimized rolling 1D DP: prev/curr rows over sb, swapped per i */\n"
            "    int *prev = malloc((n + 1) * sizeof(int));\n"
            "    int *curr = malloc((n + 1) * sizeof(int));\n"
            "    if (prev == NULL || curr == NULL) { free(prev); free(curr); return -1; }\n"
            "    for (size_t j = 0; j <= n; ++j) prev[j] = 0;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        curr[0] = 0;\n"
            "        for (size_t j = 1; j <= n; ++j) {\n"
            "            if (sa[i - 1] == sb[j - 1]) {\n"
            "                curr[j] = prev[j - 1] + 1;\n"
            "            } else {\n"
            "                int up = prev[j];\n"
            "                int left = curr[j - 1];\n"
            "                curr[j] = up >= left ? up : left;\n"
            "            }\n"
            "        }\n"
            "        int *tmp = prev; prev = curr; curr = tmp;\n"
            "    }\n"
            "    int result = prev[n];\n"
            "    free(prev);\n"
            "    free(curr);\n"
            "    return result;\n"
            "}\n"
        )
    elif complexity == 2:
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "struct Seq_%d {\n" % idx +
            "    int *vals;\n"
            "    size_t len;\n"
            "};\n\n"
            "static int build_seq_%d(struct Seq_%d *s, size_t len, int base, int mul, int add) {\n" % (idx, idx) +
            "    s->vals = malloc(len * sizeof(int));\n"
            "    if (s->vals == NULL) return -1;\n"
            "    s->len = len;\n"
            "    for (size_t i = 0; i < len; ++i)\n"
            "        s->vals[i] = ((base + (int)i * mul + add) %% %d);\n" % alpha +
            "    return 0;\n"
            "}\n\n"
            "static void free_seq_%d(struct Seq_%d *s) {\n" % (idx, idx) +
            "    free(s->vals);\n"
            "    s->vals = NULL;\n"
            "}\n\n"
            "static int lcs_%d(const struct Seq_%d *a, const int *b, size_t bn) {\n" % (idx, idx) +
            "    size_t an = a->len;\n"
            "    int *dp = malloc((an + 1) * (bn + 1) * sizeof(int));\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i <= an; ++i)\n"
            "        for (size_t j = 0; j <= bn; ++j)\n"
            "            dp[i * (bn + 1) + j] = 0;\n"
            "    for (size_t i = 1; i <= an; ++i) {\n"
            "        for (size_t j = 1; j <= bn; ++j) {\n"
            "            if (a->vals[i - 1] == b[j - 1]) {\n"
            "                dp[i * (bn + 1) + j] = dp[(i - 1) * (bn + 1) + (j - 1)] + 1;\n"
            "            } else {\n"
            "                int up = dp[(i - 1) * (bn + 1) + j];\n"
            "                int left = dp[i * (bn + 1) + (j - 1)];\n"
            "                dp[i * (bn + 1) + j] = up >= left ? up : left;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    int r = dp[an * (bn + 1) + bn];\n"
            "    free(dp);\n"
            "    return r;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            "    const size_t n = %d;\n" % n +
            "    int base_a = seed %% %d;\n" % alpha +
            "    int base_b = ((seed %% %d) + (seed / %d) %% %d) %% %d;\n" % (alpha, alpha, alpha, alpha) +
            "    struct Seq_%d a;\n" % idx +
            "    struct Seq_%d b;\n" % idx +
            "    if (build_seq_%d(&a, m, base_a, %d, %d) != 0) return -1;\n" % (idx, amul, aadd) +
            "    if (build_seq_%d(&b, n, base_b, %d, %d) != 0) { free_seq_%d(&a); return -1; }\n" % (idx, bmul, badd, idx) +
            "    /* second operand for the reverse traversal */\n"
            "    int *b_rev = malloc(n * sizeof(int));\n"
            "    if (b_rev == NULL) { free_seq_%d(&a); free_seq_%d(&b); return -1; }\n" % (idx, idx) +
            "    for (size_t j = 0; j < n; ++j)\n"
            "        b_rev[j] = b.vals[n - 1 - j];\n"
            "    int forward = lcs_%d(&a, b.vals, b.len);\n" % idx +
            "    int reverse = lcs_%d(&a, b_rev, n);\n" % idx +
            "    int result = forward >= reverse ? forward : reverse;\n"
            "    free(b_rev);\n"
            "    free_seq_%d(&a);\n" % idx +
            "    free_seq_%d(&b);\n" % idx +
            "    return result;\n"
            "}\n"
        )
    else:  # complexity == 3
        kc = m if m <= n else n
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "struct Node_%d {\n" % idx +
            "    int val;\n"
            "    struct Node_%d *next;\n" % idx +
            "};\n\n"
            "static void fill_%d(int *s, size_t len, int base, int mul, int add) {\n" % idx +
            "    for (size_t i = 0; i < len; ++i)\n"
            "        s[i] = ((base + (int)i * mul + add) %% %d);\n" % alpha +
            "}\n\n"
            "static void isort_%d(int *s, size_t len) {\n" % idx +
            "    for (size_t i = 1; i < len; ++i) {\n"
            "        int key = s[i];\n"
            "        size_t j = i;\n"
            "        while (j > 0 && s[j - 1] > key) {\n"
            "            s[j] = s[j - 1];\n"
            "            --j;\n"
            "        }\n"
            "        s[j] = key;\n"
            "    }\n"
            "}\n\n"
            "/* build a linked list of distinct values from a SORTED array; returns count */\n"
            "static int dedup_list_%d(const int *sorted, size_t len, struct Node_%d **head) {\n" % (idx, idx) +
            "    *head = NULL;\n"
            "    struct Node_%d **tail = head;\n" % idx +
            "    int count = 0;\n"
            "    int prev = -1;\n"
            "    for (size_t i = 0; i < len; ++i) {\n"
            "        if (i == 0 || sorted[i] != prev) {\n"
            "            struct Node_%d *node = malloc(sizeof(struct Node_%d));\n" % (idx, idx) +
            "            if (node == NULL) return -1;\n"
            "            node->val = sorted[i];\n"
            "            node->next = NULL;\n"
            "            *tail = node;\n"
            "            tail = &node->next;\n"
            "            prev = sorted[i];\n"
            "            ++count;\n"
            "        }\n"
            "    }\n"
            "    return count;\n"
            "}\n\n"
            "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
            "    while (head != NULL) {\n"
            "        struct Node_%d *nxt = head->next;\n" % idx +
            "        free(head);\n"
            "        head = nxt;\n"
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            "    const size_t n = %d;\n" % n +
            "    const size_t kc = %d;\n" % kc +
            "    int base_a = seed %% %d;\n" % alpha +
            "    int base_b = ((seed %% %d) + (seed / %d) %% %d) %% %d;\n" % (alpha, alpha, alpha, alpha) +
            "    int sa[%d];\n" % m +
            "    int sb[%d];\n" % n +
            "    int sc[%d];\n" % kc +
            "    fill_%d(sa, m, base_a, %d, %d);\n" % (idx, amul, aadd) +
            "    fill_%d(sb, n, base_b, %d, %d);\n" % (idx, bmul, badd) +
            "    /* stage 1: third sequence C from elementwise (A+B) mod alpha */\n"
            "    for (size_t t = 0; t < kc; ++t)\n"
            "        sc[t] = (sa[t] + sb[t]) %% %d;\n" % alpha +
            "    /* stage 2: sort C, then dedup into a linked list -> distinct count */\n"
            "    isort_%d(sc, kc);\n" % idx +
            "    struct Node_%d *head = NULL;\n" % idx +
            "    int distinct = dedup_list_%d(sc, kc, &head);\n" % idx +
            "    if (distinct < 0) { free_list_%d(head); return -1; }\n" % idx +
            "    free_list_%d(head);\n" % idx +
            "    /* stage 3: classic 2D LCS of (A,B) */\n"
            "    int *dp = malloc((m + 1) * (n + 1) * sizeof(int));\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i <= m; ++i)\n"
            "        for (size_t j = 0; j <= n; ++j)\n"
            "            dp[i * (n + 1) + j] = 0;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        for (size_t j = 1; j <= n; ++j) {\n"
            "            if (sa[i - 1] == sb[j - 1]) {\n"
            "                dp[i * (n + 1) + j] = dp[(i - 1) * (n + 1) + (j - 1)] + 1;\n"
            "            } else {\n"
            "                int up = dp[(i - 1) * (n + 1) + j];\n"
            "                int left = dp[i * (n + 1) + (j - 1)];\n"
            "                dp[i * (n + 1) + j] = up >= left ? up : left;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    int core = dp[m * (n + 1) + n];\n"
            "    free(dp);\n"
            "    /* stage 4: post-aggregation (LCS length + distinct-value count) */\n"
            "    return core + distinct;\n"
            "}\n"
        )

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )

    _level_desc = {
        0: ("fills an (m+1)x(n+1) dynamic-programming table on the heap with the classic LCS "
            "recurrence and returns dp[m][n]"),
        1: ("folds each derived char through a fixed permutation (k*2+1 mod %d, a bijection on the "
            "alphabet) as a pre-pass, then runs a space-optimized rolling 1D DP (two row buffers "
            "swapped per outer step) and returns the LCS length" % alpha),
        2: ("packs each string into a struct Seq with build/free helpers, then computes LCS(A,B) and "
            "LCS(A,reverse(B)) in two separate traversals and returns the larger"),
        3: ("derives a third sequence C from the elementwise (A+B) residues, sorts it (insertion sort) "
            "and dedups it into a singly-linked list to count distinct survivors, computes the 2D LCS "
            "of (A,B), and returns their sum"),
    }
    reasoning = (
        "f_%d derives two short lowercase strings from the seed via a bounded modular map onto a "
        "%d-letter alphabet (every char lands in (-%d,%d) so per SEI CERT INT32-C no signed "
        "overflow occurs), then %s. String B's base mixes two seed residues so distinct seeds "
        "realign the strings and yield distinct results. Every malloc'd buffer is freed before "
        "return (no leak), and the size_t loop counters match the size_t array dimensions per ISO "
        "C11 6.5.3.4, so the testbench discriminates against any constant-return stub."
        % (idx, alpha, alpha, alpha, _level_desc[complexity])
    )

    instruction = (
        "Implement int %s(int seed): with base_a=seed%%%d and "
        "base_b=((seed%%%d)+(seed/%d)%%%d)%%%d, derive a length-%d lowercase string A via "
        "(base_a+i*%d+%d)%%%d and a length-%d string B via (base_b+j*%d+%d)%%%d, then "
        % (fn, alpha, alpha, alpha, alpha, alpha, m, amul, aadd, alpha, n, bmul, badd, alpha)
    )
    _level_instr = {
        0: "compute and return the length of their longest common subsequence using a "
           "dynamic-programming table.",
        1: "map every derived char through the permutation (k*2+1)%%%d, then compute and return "
           "the LCS length using a space-optimized rolling DP." % alpha,
        2: "compute the LCS of A with B and of A with B reversed, returning the larger of the two.",
        3: "form a third sequence C=(A+B)%%%d elementwise, sort and dedup it to count its distinct "
           "values, then return that count plus the LCS length of A and B." % alpha,
    }
    instruction = instruction + _level_instr[complexity]

    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "lcs length (phase2 algorithmic)",
    }
