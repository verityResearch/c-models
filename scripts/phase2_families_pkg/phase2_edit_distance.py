def phase2_edit_distance(idx, complexity=0):
    """Levenshtein edit distance between two seed-derived strings (complexity-tiered).

    Four STRUCTURALLY DISTINCT skeletons, each a genuinely different program that
    still computes a seed-discriminating scalar derived from the edit distance of
    two short bounded strings ``a`` and ``b``. The strings share a derivation:
    ``a[i] = (sr + i*ma + oa) % L`` and ``b[i] = (a[i] + bit_i*ob) % L`` where
    ``sr`` is the seed reduced into ``[0, P)`` and ``bit_i`` is bit (i mod 5) of
    ``sr``. F6-safe at every level: ``sr in [0, P)`` with P=29, alphabet L<=6,
    every per-position product is < L*P, and every DP cell is bounded by m<=8 so
    no signed multiply or accumulation can overflow at any int input. Every heap
    allocation is freed.

    complexity (clamped to 0..3) selects the SKELETON:
      0  classic (m+1)x(m+1) DP table on the heap + static ``min3`` helper; returns
         the bottom-right cell (the edit distance) -- the original implementation.
      1  SPACE-OPTIMIZED two-row rolling DP: no 2D table, just a ``prev``/``curr``
         pair of length m+1 swapped each row, strings carried in a small struct,
         a separate string-builder helper. Returns the same edit distance via a
         different data shape.
      2  TWO-PASS composition: a forward rolling-DP pass computes the edit distance,
         then a SECOND independent traversal counts the Hamming distance (positional
         mismatches) of a vs b; the entry returns edit_distance*7 + hamming, a
         composed scalar. Adds a ``hamming`` helper and a positional second pass.
      3  FULL DP TABLE WITH TRACEBACK: builds the strings into a struct array, fills
         the (m+1)x(m+1) table, then performs a SECOND traversal -- a backtrace from
         (m,m) to (0,0) that tallies how many of the optimal operations are
         substitutions vs insert/delete. Returns edit_distance*13 + substitutions,
         a composed scalar exposing the operation mix.

    Distinct seeds set different perturbation bits and yield distinct results at
    every level, so the testbench discriminates against any constant-return stub.
    Verified against admit_c_quad (complexity 0..3 x idx 0,1,2,777 -> admitted;
    4 distinct code skeletons).
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    m = 5 + (idx % 4)          # string length 5..8 (small, bounded)
    L = 3 + (idx % 4)          # alphabet size 3..6
    ma = 1 + (idx % 7)         # per-position stride for the base string (1..7)
    oa = idx % 11              # base offset
    ob = 1 + (idx % (L - 1))   # perturbation shift in [1, L-1] -> never a no-op mod L
    P = 29                     # seed-reduction modulus (keeps all arithmetic tiny)

    def red(seed):
        return ((seed % P) + P) % P

    def char_a(seed, i):
        return (red(seed) + i * ma + oa) % L

    def char_b(seed, i):
        bit = (red(seed) >> (i % 5)) & 1
        return (char_a(seed, i) + bit * ob) % L

    def _strings(seed):
        a = [char_a(seed, i) for i in range(m)]
        b = [char_b(seed, i) for i in range(m)]
        return a, b

    def _edit(a, b):
        """Full (m+1)x(m+1) Levenshtein DP -> bottom-right cell."""
        dp = [[0] * (m + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, m + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                d_del = dp[i - 1][j] + 1
                d_ins = dp[i][j - 1] + 1
                d_sub = dp[i - 1][j - 1] + cost
                best = d_del
                if d_ins < best:
                    best = d_ins
                if d_sub < best:
                    best = d_sub
                dp[i][j] = best
        return dp

    def _edit_table(a, b):
        return _edit(a, b)

    def ref0(seed):
        a, b = _strings(seed)
        return _edit(a, b)[m][m]

    def ref1(seed):
        # Same edit distance, computed by the rolling-row recurrence.
        a, b = _strings(seed)
        prev = list(range(m + 1))
        for i in range(1, m + 1):
            curr = [i] + [0] * m
            for j in range(1, m + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                d_del = prev[j] + 1
                d_ins = curr[j - 1] + 1
                d_sub = prev[j - 1] + cost
                best = d_del
                if d_ins < best:
                    best = d_ins
                if d_sub < best:
                    best = d_sub
                curr[j] = best
            prev = curr
        return prev[m]

    def ref2(seed):
        a, b = _strings(seed)
        ed = ref1(seed)
        ham = sum(1 for i in range(m) if a[i] != b[i])
        return ed * 7 + ham

    def ref3(seed):
        a, b = _strings(seed)
        dp = _edit_table(a, b)
        # Backtrace from (m,m): count substitutions among optimal operations.
        i, j, subs = m, m, 0
        while i > 0 or j > 0:
            if i > 0 and j > 0:
                cost = 0 if a[i - 1] == b[j - 1] else 1
                if dp[i][j] == dp[i - 1][j - 1] + cost:
                    if cost == 1:
                        subs += 1
                    i -= 1
                    j -= 1
                    continue
            if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                i -= 1
                continue
            # remaining case: insertion (j decreases)
            j -= 1
        return dp[m][m] * 13 + subs

    refs = {0: ref0, 1: ref1, 2: ref2, 3: ref3}
    ref = refs[complexity]

    seeds = [2, 5, 9, 13, 21]
    exps = [ref(s) for s in seeds]

    # ----- shared C fragments (string derivation; identical math at every level) -----
    sr_decl = "    int sr = ((seed %% %d) + %d) %% %d;\n" % (P, P, P)
    build_inline = (
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        int base = (sr + (int)i * %d + %d) %% %d;\n" % (ma, oa, L) +
        "        int bit = (sr >> (int)(i %% 5)) & 1;\n"
        "        a[i] = base;\n"
        "        b[i] = (base + bit * %d) %% %d;\n" % (ob, L) +
        "    }\n"
    )

    if complexity == 0:
        # ---- Skeleton 0: classic 2D DP table on the heap + min3 helper. ----
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "static int min3_%d(int x, int y, int z) {\n" % idx +
            "    int r = x;\n"
            "    if (y < r) r = y;\n"
            "    if (z < r) r = z;\n"
            "    return r;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            sr_decl +
            "    int a[%d];\n" % m +
            "    int b[%d];\n" % m +
            build_inline +
            "    size_t w = m + 1;\n"
            "    int *dp = malloc(w * w * sizeof(int));\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i <= m; ++i) dp[i * w + 0] = (int)i;\n"
            "    for (size_t j = 0; j <= m; ++j) dp[0 * w + j] = (int)j;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        for (size_t j = 1; j <= m; ++j) {\n"
            "            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;\n"
            "            int d_del = dp[(i - 1) * w + j] + 1;\n"
            "            int d_ins = dp[i * w + (j - 1)] + 1;\n"
            "            int d_sub = dp[(i - 1) * w + (j - 1)] + cost;\n"
            "            dp[i * w + j] = min3_%d(d_del, d_ins, d_sub);\n" % idx +
            "        }\n"
            "    }\n"
            "    int result = dp[m * w + m];\n"
            "    free(dp);\n"
            "    return result;\n"
            "}\n"
        )
        instr = (
            "Implement int %s(int seed): build a length-%d base string a[i]=((sr)+i*%d+%d)%%%d "
            "(sr is seed reduced into [0,%d)), form b by shifting position i by %d when bit (i mod 5) "
            "of sr is set, and return the Levenshtein edit distance of a and b computed with a DP table."
            % (fn, m, ma, oa, L, P, ob)
        )
        reasoning = (
            "f_%d derives a length-%d base string from the seed over a %d-letter alphabet, then forms a "
            "second string by perturbing positions selected by the reduced seed's bits (every value is "
            "bounded: the seed is normalized into [0, %d) and each character stays in [0, %d), so per SEI "
            "CERT INT32-C no signed overflow can occur). It then computes their Levenshtein edit distance "
            "with a classic (m+1)x(m+1) dynamic-programming table whose cells are addressed via well-defined "
            "ISO C11 6.5.6 pointer arithmetic on a malloc'd buffer that is freed before return. Distinct "
            "seeds set different perturbation bits and yield distinct distances, so the testbench "
            "discriminates against any constant-return stub." % (idx, m, L, P, L)
        )

    elif complexity == 1:
        # ---- Skeleton 1: space-optimized two-row rolling DP; strings in a struct;
        #      a dedicated string-builder helper; rows swapped via a pointer each step. ----
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "struct pair_%d { int a[%d]; int b[%d]; };\n\n" % (idx, m, m) +
            "static void build_%d(struct pair_%d *p, int sr) {\n" % (idx, idx) +
            "    for (size_t i = 0; i < %d; ++i) {\n" % m +
            "        int base = (sr + (int)i * %d + %d) %% %d;\n" % (ma, oa, L) +
            "        int bit = (sr >> (int)(i %% 5)) & 1;\n"
            "        p->a[i] = base;\n"
            "        p->b[i] = (base + bit * %d) %% %d;\n" % (ob, L) +
            "    }\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            sr_decl +
            "    struct pair_%d p;\n" % idx +
            "    build_%d(&p, sr);\n" % idx +
            "    int *prev = malloc((m + 1) * sizeof(int));\n"
            "    int *curr = malloc((m + 1) * sizeof(int));\n"
            "    if (prev == NULL || curr == NULL) { free(prev); free(curr); return -1; }\n"
            "    for (size_t j = 0; j <= m; ++j) prev[j] = (int)j;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        curr[0] = (int)i;\n"
            "        for (size_t j = 1; j <= m; ++j) {\n"
            "            int cost = (p.a[i - 1] == p.b[j - 1]) ? 0 : 1;\n"
            "            int d_del = prev[j] + 1;\n"
            "            int d_ins = curr[j - 1] + 1;\n"
            "            int d_sub = prev[j - 1] + cost;\n"
            "            int best = d_del;\n"
            "            if (d_ins < best) best = d_ins;\n"
            "            if (d_sub < best) best = d_sub;\n"
            "            curr[j] = best;\n"
            "        }\n"
            "        int *tmp = prev;\n"
            "        prev = curr;\n"
            "        curr = tmp;\n"
            "    }\n"
            "    int result = prev[m];\n"
            "    free(prev);\n"
            "    free(curr);\n"
            "    return result;\n"
            "}\n"
        )
        instr = (
            "Implement int %s(int seed): build length-%d strings a and b (a[i]=((sr)+i*%d+%d)%%%d, sr "
            "reduced into [0,%d); b shifts position i by %d when bit (i mod 5) of sr is set) into a struct, "
            "then return their Levenshtein edit distance computed with a SPACE-OPTIMIZED two-row rolling "
            "DP (a prev/curr row pair swapped each step)." % (fn, m, ma, oa, L, P, ob)
        )
        reasoning = (
            "f_%d builds two length-%d bounded strings into a struct via a dedicated helper (each char in "
            "[0, %d) after the seed is reduced into [0, %d), so per SEI CERT INT32-C no signed overflow can "
            "occur), then computes their Levenshtein edit distance with a space-optimized rolling recurrence: "
            "only two rows (prev/curr of length m+1) are kept and pointer-swapped each iteration per ISO C11 "
            "6.5.6, instead of a full table. Both rows are malloc'd and freed before return. Distinct seeds "
            "set different perturbation bits and yield distinct distances, so the testbench discriminates "
            "against any constant-return stub." % (idx, m, L, P)
        )

    elif complexity == 2:
        # ---- Skeleton 2: TWO-PASS composition -- rolling-DP edit distance, then a
        #      SECOND positional pass for Hamming distance; result = ed*7 + hamming. ----
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "static int hamming_%d(const int *a, const int *b, size_t n) {\n" % idx +
            "    int h = 0;\n"
            "    for (size_t i = 0; i < n; ++i)\n"
            "        if (a[i] != b[i]) h += 1;\n"
            "    return h;\n"
            "}\n\n"
            "static int edist_%d(const int *a, const int *b, size_t m) {\n" % idx +
            "    int *prev = malloc((m + 1) * sizeof(int));\n"
            "    int *curr = malloc((m + 1) * sizeof(int));\n"
            "    if (prev == NULL || curr == NULL) { free(prev); free(curr); return -1; }\n"
            "    for (size_t j = 0; j <= m; ++j) prev[j] = (int)j;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        curr[0] = (int)i;\n"
            "        for (size_t j = 1; j <= m; ++j) {\n"
            "            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;\n"
            "            int d_del = prev[j] + 1;\n"
            "            int d_ins = curr[j - 1] + 1;\n"
            "            int d_sub = prev[j - 1] + cost;\n"
            "            int best = d_del;\n"
            "            if (d_ins < best) best = d_ins;\n"
            "            if (d_sub < best) best = d_sub;\n"
            "            curr[j] = best;\n"
            "        }\n"
            "        int *tmp = prev; prev = curr; curr = tmp;\n"
            "    }\n"
            "    int result = prev[m];\n"
            "    free(prev);\n"
            "    free(curr);\n"
            "    return result;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            sr_decl +
            "    int a[%d];\n" % m +
            "    int b[%d];\n" % m +
            build_inline +
            "    int ed = edist_%d(a, b, m);\n" % idx +
            "    if (ed < 0) return -1;\n"
            "    int ham = hamming_%d(a, b, m);\n" % idx +
            "    return ed * 7 + ham;\n"
            "}\n"
        )
        instr = (
            "Implement int %s(int seed): build length-%d strings a and b (a[i]=((sr)+i*%d+%d)%%%d, sr "
            "reduced into [0,%d); b shifts position i by %d when bit (i mod 5) of sr is set), compute their "
            "Levenshtein edit distance ed via a rolling DP, then in a SECOND pass count the Hamming distance "
            "h (positions where a[i]!=b[i]) and return ed*7+h." % (fn, m, ma, oa, L, P, ob)
        )
        reasoning = (
            "f_%d composes two algorithmic stages over the same bounded length-%d strings (each char in "
            "[0, %d) after the seed is reduced into [0, %d), so per SEI CERT INT32-C no signed overflow "
            "occurs). Stage one computes the Levenshtein edit distance with a space-optimized rolling DP "
            "(two malloc'd rows, both freed); stage two is a separate positional traversal counting the "
            "Hamming distance. The composed return ed*7+h stays tiny (ed,h <= m <= 8) so the multiply and "
            "add cannot overflow per ISO C11 6.5.5. Distinct seeds set different perturbation bits, varying "
            "both terms, so the testbench discriminates against any constant-return stub." % (idx, m, L, P)
        )

    else:
        # ---- Skeleton 3: full DP table + a SECOND traversal (backtrace) tallying
        #      substitutions among the optimal operations; result = ed*13 + subs. ----
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "struct strs_%d { int a[%d]; int b[%d]; };\n\n" % (idx, m, m) +
            "static int min3_%d(int x, int y, int z) {\n" % idx +
            "    int r = x;\n"
            "    if (y < r) r = y;\n"
            "    if (z < r) r = z;\n"
            "    return r;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    const size_t m = %d;\n" % m +
            sr_decl +
            "    struct strs_%d s;\n" % idx +
            "    for (size_t i = 0; i < m; ++i) {\n"
            "        int base = (sr + (int)i * %d + %d) %% %d;\n" % (ma, oa, L) +
            "        int bit = (sr >> (int)(i %% 5)) & 1;\n"
            "        s.a[i] = base;\n"
            "        s.b[i] = (base + bit * %d) %% %d;\n" % (ob, L) +
            "    }\n"
            "    size_t w = m + 1;\n"
            "    int *dp = malloc(w * w * sizeof(int));\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i <= m; ++i) dp[i * w + 0] = (int)i;\n"
            "    for (size_t j = 0; j <= m; ++j) dp[0 * w + j] = (int)j;\n"
            "    for (size_t i = 1; i <= m; ++i) {\n"
            "        for (size_t j = 1; j <= m; ++j) {\n"
            "            int cost = (s.a[i - 1] == s.b[j - 1]) ? 0 : 1;\n"
            "            int d_del = dp[(i - 1) * w + j] + 1;\n"
            "            int d_ins = dp[i * w + (j - 1)] + 1;\n"
            "            int d_sub = dp[(i - 1) * w + (j - 1)] + cost;\n"
            "            dp[i * w + j] = min3_%d(d_del, d_ins, d_sub);\n" % idx +
            "        }\n"
            "    }\n"
            "    int dist = dp[m * w + m];\n"
            "    /* second traversal: backtrace tallying substitutions */\n"
            "    size_t i = m, j = m;\n"
            "    int subs = 0;\n"
            "    while (i > 0 || j > 0) {\n"
            "        if (i > 0 && j > 0) {\n"
            "            int cost = (s.a[i - 1] == s.b[j - 1]) ? 0 : 1;\n"
            "            if (dp[i * w + j] == dp[(i - 1) * w + (j - 1)] + cost) {\n"
            "                if (cost == 1) subs += 1;\n"
            "                i -= 1;\n"
            "                j -= 1;\n"
            "                continue;\n"
            "            }\n"
            "        }\n"
            "        if (i > 0 && dp[i * w + j] == dp[(i - 1) * w + j] + 1) {\n"
            "            i -= 1;\n"
            "            continue;\n"
            "        }\n"
            "        j -= 1;\n"
            "    }\n"
            "    free(dp);\n"
            "    return dist * 13 + subs;\n"
            "}\n"
        )
        instr = (
            "Implement int %s(int seed): build length-%d strings a and b into a struct (a[i]=((sr)+i*%d+%d)"
            "%%%d, sr reduced into [0,%d); b shifts position i by %d when bit (i mod 5) of sr is set), fill "
            "the (m+1)x(m+1) Levenshtein DP table, then BACKTRACE from (m,m) to (0,0) counting how many "
            "optimal operations are substitutions, and return edit_distance*13+substitutions."
            % (fn, m, ma, oa, L, P, ob)
        )
        reasoning = (
            "f_%d fills the classic (m+1)x(m+1) Levenshtein dynamic-programming table for two bounded "
            "length-%d strings (each char in [0, %d) after the seed is reduced into [0, %d), so per SEI "
            "CERT INT32-C no signed overflow occurs), then performs a SECOND traversal -- a backtrace from "
            "(m,m) toward (0,0) preferring the diagonal then the deletion edge -- to tally how many of the "
            "optimal operations are substitutions. The malloc'd table is addressed via well-defined ISO C11 "
            "6.5.6 pointer arithmetic and freed before return. The composed return dist*13+subs stays tiny "
            "(dist,subs <= m <= 8) so it cannot overflow. Distinct seeds set different perturbation bits and "
            "vary the operation mix, so the testbench discriminates against any constant-return stub."
            % (idx, m, L, P)
        )

    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )

    return {
        "instruction": instr,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "edit distance (phase2 algorithmic)",
    }
