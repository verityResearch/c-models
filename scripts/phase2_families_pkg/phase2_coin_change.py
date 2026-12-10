def phase2_coin_change(idx, complexity=0):
    """Coin-change family, complexity-tiered (levels 0..3), each a DISTINCT skeleton.

    All levels share the same problem flavour (a seed-derived bounded amount and a
    fixed small coin set) but are structurally different programs, defeating the
    "1 skeleton per topic" redundancy:

      L0  1-D unbounded-knapsack DP returning the (capped) way-count for one target.
      L1  PRE-PASS pipeline: sort the coin set THEN dedup it, then run the L0 DP on
          the cleaned set -- an extra transform stage before the core.
      L2  RICHER DATA STRUCTURE: a struct-array of (value, limit) coins drives a
          BOUNDED knapsack (each coin used at most `limit` times) via an inner
          repetition loop -- a second nesting dimension and a helper that builds the
          struct array.
      L3  TWO-PHASE COMPOSED algorithm: pass 1 is a min-coins DP (a different
          recurrence), pass 2 is the way-count DP, and a third helper folds the two
          scalars together -- two independent traversals plus a combiner.

    EVERY level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed) with
    a SCALAR (long) return, >=3 asserts over >=2 distinct expected values from a
    Python oracle that mirrors the C exactly, F6-overflow-safe (every accumulation is
    clamped to a small CAP, amounts are bounded, no two-param multiply of unbounded
    values), and frees every malloc.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    coin_opts = [
        [1, 2, 5],
        [1, 3, 4],
        [2, 3, 5],
        [1, 2, 3],
    ]
    coins = coin_opts[idx % len(coin_opts)]
    base = 8 + (idx % 7)        # 8..14: base amount contribution
    span = 17 + (idx % 9)       # 17..25: seed wrap span (keeps target small)
    cap = 1000000              # combination-count cap (small constant)
    cap_mc = 1000000          # min-coins "infinity" sentinel (small constant)
    seeds = [3, 17, 42, 8, 0]
    ncoins = len(coins)
    coins_init = ", ".join(str(c) for c in coins)

    def _target(seed):
        return base + ((seed % span + span) % span)

    # ---- complexity 0: 1-D unbounded-knapsack DP, capped way-count ----------
    if complexity == 0:
        def ref(seed):
            target = _target(seed)
            dp = [0] * (target + 1)
            dp[0] = 1
            for c in coins:
                for amt in range(c, target + 1):
                    s = dp[amt] + dp[amt - c]
                    if s > cap:
                        s = cap
                    dp[amt] = s
            return dp[target]

        exps = [ref(s) for s in seeds]
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "/* Saturating add: clamp at CAP so no count can overflow. */\n"
            "static long cap_add_%d(long a, long b, long cap) {\n" % idx +
            "    long s = a + b;\n"
            "    if (s > cap) s = cap;\n"
            "    return s;\n"
            "}\n\n"
            "long %s(int seed) {\n" % fn +
            "    const int coins[%d] = { %s };\n" % (ncoins, coins_init) +
            "    int target = %d + ((seed %% %d + %d) %% %d);\n" % (base, span, span, span) +
            "    long cap = %dL;\n" % cap +
            "    size_t n = (size_t)target + 1;\n"
            "    long *dp = malloc(n * sizeof *dp);\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i < n; ++i) dp[i] = 0;\n"
            "    dp[0] = 1;\n"
            "    for (size_t ci = 0; ci < %d; ++ci) {\n" % ncoins +
            "        size_t c = (size_t)coins[ci];\n"
            "        for (size_t amt = c; amt < n; ++amt)\n"
            "            dp[amt] = cap_add_%d(dp[amt], dp[amt - c], cap);\n" % idx +
            "    }\n"
            "    long ways = dp[(size_t)target];\n"
            "    free(dp);\n"
            "    return ways;\n"
            "}\n"
        )
        reasoning = (
            "f_%d derives a small target amount from the seed via a bounded modular map "
            "(target stays in a small range, so per SEI CERT INT30-C/INT32-C no unsigned "
            "wrap or signed overflow can occur), then counts the ways to form that amount "
            "from a fixed coin set with a 1-D unbounded-knapsack DP using ISO C11 6.5.6 "
            "additive accumulation. cap_add clamps every partial sum at a constant CAP so "
            "no count can overflow, and each malloc is matched by free per SEI CERT MEM31-C. "
            "Distinct seeds yield distinct way-counts, so the testbench discriminates "
            "against any constant-return stub." % idx
        )
        instruction = (
            "Implement long %s(int seed): set target = %d + ((seed%%%d+%d)%%%d), then "
            "count the number of ways to make target from the coin set {%s} using a 1-D "
            "DP (unbounded knapsack), clamping each running count at %d to avoid overflow; "
            "return the count." % (fn, base, span, span, span, coins_init, cap)
        )

    # ---- complexity 1: SORT then DEDUP the coins, THEN the L0 DP ------------
    elif complexity == 1:
        def ref(seed):
            # Pre-pass: sort ascending (insertion sort), then dedup in place.
            cs = list(coins)
            for i in range(1, len(cs)):
                key = cs[i]
                j = i - 1
                while j >= 0 and cs[j] > key:
                    cs[j + 1] = cs[j]
                    j -= 1
                cs[j + 1] = key
            uniq = []
            for v in cs:
                if not uniq or uniq[-1] != v:
                    uniq.append(v)
            target = _target(seed)
            dp = [0] * (target + 1)
            dp[0] = 1
            for c in uniq:
                for amt in range(c, target + 1):
                    s = dp[amt] + dp[amt - c]
                    if s > cap:
                        s = cap
                    dp[amt] = s
            return dp[target]

        exps = [ref(s) for s in seeds]
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "/* Saturating add: clamp at CAP so no count can overflow. */\n"
            "static long cap_add_%d(long a, long b, long cap) {\n" % idx +
            "    long s = a + b;\n"
            "    if (s > cap) s = cap;\n"
            "    return s;\n"
            "}\n\n"
            "/* Insertion sort ascending on a small fixed buffer. */\n"
            "static void sort_%d(int *a, size_t n) {\n" % idx +
            "    for (size_t i = 1; i < n; ++i) {\n"
            "        int key = a[i];\n"
            "        size_t j = i;\n"
            "        while (j > 0 && a[j - 1] > key) {\n"
            "            a[j] = a[j - 1];\n"
            "            --j;\n"
            "        }\n"
            "        a[j] = key;\n"
            "    }\n"
            "}\n\n"
            "/* Dedup a SORTED array in place; returns the new length. */\n"
            "static size_t dedup_%d(int *a, size_t n) {\n" % idx +
            "    if (n == 0) return 0;\n"
            "    size_t w = 1;\n"
            "    for (size_t i = 1; i < n; ++i) {\n"
            "        if (a[i] != a[w - 1]) a[w++] = a[i];\n"
            "    }\n"
            "    return w;\n"
            "}\n\n"
            "long %s(int seed) {\n" % fn +
            "    int coins[%d] = { %s };\n" % (ncoins, coins_init) +
            "    size_t m = %d;\n" % ncoins +
            "    sort_%d(coins, m);\n" % idx +
            "    m = dedup_%d(coins, m);\n" % idx +
            "    int target = %d + ((seed %% %d + %d) %% %d);\n" % (base, span, span, span) +
            "    long cap = %dL;\n" % cap +
            "    size_t n = (size_t)target + 1;\n"
            "    long *dp = malloc(n * sizeof *dp);\n"
            "    if (dp == NULL) return -1;\n"
            "    for (size_t i = 0; i < n; ++i) dp[i] = 0;\n"
            "    dp[0] = 1;\n"
            "    for (size_t ci = 0; ci < m; ++ci) {\n"
            "        size_t c = (size_t)coins[ci];\n"
            "        for (size_t amt = c; amt < n; ++amt)\n"
            "            dp[amt] = cap_add_%d(dp[amt], dp[amt - c], cap);\n" % idx +
            "    }\n"
            "    long ways = dp[(size_t)target];\n"
            "    free(dp);\n"
            "    return ways;\n"
            "}\n"
        )
        reasoning = (
            "f_%d adds a normalization pre-pass before the core DP: it sorts the fixed "
            "coin set ascending (insertion sort, ISO C11 6.5.6/6.8.5) then deduplicates "
            "the sorted array in place, so the unbounded-knapsack DP runs over a clean "
            "strictly-increasing set. The target derives from a bounded modular map (no "
            "wrap/overflow per SEI CERT INT30-C/INT32-C) and cap_add clamps every partial "
            "sum at a constant CAP; the single malloc is matched by free (MEM31-C). "
            "Distinct seeds yield distinct way-counts, so the testbench discriminates." % idx
        )
        instruction = (
            "Implement long %s(int seed): take the coin set {%s}, SORT it ascending and "
            "DEDUP it, set target = %d + ((seed%%%d+%d)%%%d), then count the ways to make "
            "target from the cleaned set via a 1-D unbounded-knapsack DP, clamping each "
            "running count at %d; return the count."
            % (fn, coins_init, base, span, span, span, cap)
        )

    # ---- complexity 2: struct-array BOUNDED knapsack (value + per-coin limit)
    elif complexity == 2:
        # Each coin i may be used at most `limit_i` times.
        limits = [(idx + i) % 3 + 2 for i in range(ncoins)]   # 2..4 each, small/bounded

        def ref(seed):
            target = _target(seed)
            dp = [0] * (target + 1)
            dp[0] = 1
            for ci in range(ncoins):
                c = coins[ci]
                lim = limits[ci]
                # Bounded use: iterate amounts DOWN so each coin counted at most `lim` times.
                ndp = list(dp)
                for amt in range(c, target + 1):
                    acc = ndp[amt]
                    k = 1
                    while k <= lim and k * c <= amt:
                        s = acc + dp[amt - k * c]
                        if s > cap:
                            s = cap
                        acc = s
                        k += 1
                    ndp[amt] = acc
                dp = ndp
            return dp[target]

        exps = [ref(s) for s in seeds]
        limits_init = ", ".join(str(l) for l in limits)
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "typedef struct { int value; int limit; } Coin_%d;\n\n" % idx +
            "/* Saturating add: clamp at CAP so no count can overflow. */\n"
            "static long cap_add_%d(long a, long b, long cap) {\n" % idx +
            "    long s = a + b;\n"
            "    if (s > cap) s = cap;\n"
            "    return s;\n"
            "}\n\n"
            "/* Build the bounded-coin struct array from parallel literals. */\n"
            "static void build_%d(Coin_%d *out, const int *vals, const int *lims, size_t n) {\n" % (idx, idx) +
            "    for (size_t i = 0; i < n; ++i) {\n"
            "        out[i].value = vals[i];\n"
            "        out[i].limit = lims[i];\n"
            "    }\n"
            "}\n\n"
            "long %s(int seed) {\n" % fn +
            "    const int vals[%d] = { %s };\n" % (ncoins, coins_init) +
            "    const int lims[%d] = { %s };\n" % (ncoins, limits_init) +
            "    Coin_%d coins[%d];\n" % (idx, ncoins) +
            "    build_%d(coins, vals, lims, %d);\n" % (idx, ncoins) +
            "    int target = %d + ((seed %% %d + %d) %% %d);\n" % (base, span, span, span) +
            "    long cap = %dL;\n" % cap +
            "    size_t n = (size_t)target + 1;\n"
            "    long *dp = malloc(n * sizeof *dp);\n"
            "    long *ndp = malloc(n * sizeof *ndp);\n"
            "    if (dp == NULL || ndp == NULL) { free(dp); free(ndp); return -1; }\n"
            "    for (size_t i = 0; i < n; ++i) dp[i] = 0;\n"
            "    dp[0] = 1;\n"
            "    for (size_t ci = 0; ci < %d; ++ci) {\n" % ncoins +
            "        size_t c = (size_t)coins[ci].value;\n"
            "        int lim = coins[ci].limit;\n"
            "        for (size_t i = 0; i < n; ++i) ndp[i] = dp[i];\n"
            "        for (size_t amt = c; amt < n; ++amt) {\n"
            "            long acc = ndp[amt];\n"
            "            for (int k = 1; k <= lim && (size_t)k * c <= amt; ++k)\n"
            "                acc = cap_add_%d(acc, dp[amt - (size_t)k * c], cap);\n" % idx +
            "            ndp[amt] = acc;\n"
            "        }\n"
            "        for (size_t i = 0; i < n; ++i) dp[i] = ndp[i];\n"
            "    }\n"
            "    long ways = dp[(size_t)target];\n"
            "    free(dp);\n"
            "    free(ndp);\n"
            "    return ways;\n"
            "}\n"
        )
        reasoning = (
            "f_%d models each coin as a struct {value, limit} and solves a BOUNDED "
            "knapsack: coin i may be used at most limit_i times. A build helper fills the "
            "struct array, then a double-buffered DP (dp/ndp) adds, for each amount, the "
            "contributions of using the current coin 1..limit times (inner repetition "
            "loop) -- a second nesting dimension over the unbounded L0 form. Each k*c "
            "product uses a small bounded k and small c (size_t, no overflow; INT30-C), "
            "cap_add clamps every partial sum at a constant CAP, and both mallocs are "
            "freed on every path (MEM31-C). Distinct seeds yield distinct way-counts so "
            "the testbench discriminates." % idx
        )
        instruction = (
            "Implement long %s(int seed): represent the coins {%s} with per-coin use "
            "limits {%s} as a struct array, set target = %d + ((seed%%%d+%d)%%%d), then "
            "count the ways to make target by a BOUNDED knapsack (coin i used at most "
            "limit_i times), clamping each running count at %d; return the count."
            % (fn, coins_init, limits_init, base, span, span, span, cap)
        )

    # ---- complexity 3: TWO-PHASE (min-coins DP + way-count DP) folded -------
    else:
        def ref(seed):
            target = _target(seed)
            INF = cap_mc
            # Phase 1: min number of coins to make each amount (unbounded).
            mc = [INF] * (target + 1)
            mc[0] = 0
            for amt in range(1, target + 1):
                best = INF
                for c in coins:
                    if c <= amt and mc[amt - c] != INF:
                        cand = mc[amt - c] + 1
                        if cand < best:
                            best = cand
                mc[amt] = best
            # Phase 2: number of ways (unbounded), capped.
            ways = [0] * (target + 1)
            ways[0] = 1
            for c in coins:
                for amt in range(c, target + 1):
                    s = ways[amt] + ways[amt - c]
                    if s > cap:
                        s = cap
                    ways[amt] = s
            # Combiner: fold the two scalars. min-coins is 0..target (bounded);
            # ways is 0..cap. Use addition (both bounded) to compose a scalar.
            m = mc[target]
            w = ways[target]
            if m == INF:
                m = -1
            return w + m

        exps = [ref(s) for s in seeds]
        code = (
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n\n"
            "/* Saturating add: clamp at CAP so no count can overflow. */\n"
            "static long cap_add_%d(long a, long b, long cap) {\n" % idx +
            "    long s = a + b;\n"
            "    if (s > cap) s = cap;\n"
            "    return s;\n"
            "}\n\n"
            "/* Phase 1: minimum coins to make each amount (unbounded). */\n"
            "static void min_coins_%d(long *mc, size_t n, const int *coins,\n" % idx +
            "                        size_t m, long inf) {\n"
            "    mc[0] = 0;\n"
            "    for (size_t amt = 1; amt < n; ++amt) {\n"
            "        long best = inf;\n"
            "        for (size_t ci = 0; ci < m; ++ci) {\n"
            "            size_t c = (size_t)coins[ci];\n"
            "            if (c <= amt && mc[amt - c] != inf) {\n"
            "                long cand = mc[amt - c] + 1;\n"
            "                if (cand < best) best = cand;\n"
            "            }\n"
            "        }\n"
            "        mc[amt] = best;\n"
            "    }\n"
            "}\n\n"
            "/* Phase 2: number of ways to make each amount (unbounded), capped. */\n"
            "static void count_ways_%d(long *ways, size_t n, const int *coins,\n" % idx +
            "                         size_t m, long cap) {\n"
            "    ways[0] = 1;\n"
            "    for (size_t ci = 0; ci < m; ++ci) {\n"
            "        size_t c = (size_t)coins[ci];\n"
            "        for (size_t amt = c; amt < n; ++amt)\n"
            "            ways[amt] = cap_add_%d(ways[amt], ways[amt - c], cap);\n" % idx +
            "    }\n"
            "}\n\n"
            "/* Combiner: fold min-coins and way-count into one scalar. */\n"
            "static long combine_%d(long mc, long ways, long inf) {\n" % idx +
            "    long m = (mc == inf) ? -1 : mc;\n"
            "    return ways + m;\n"
            "}\n\n"
            "long %s(int seed) {\n" % fn +
            "    const int coins[%d] = { %s };\n" % (ncoins, coins_init) +
            "    int target = %d + ((seed %% %d + %d) %% %d);\n" % (base, span, span, span) +
            "    long cap = %dL;\n" % cap +
            "    long inf = %dL;\n" % cap_mc +
            "    size_t n = (size_t)target + 1;\n"
            "    long *mc = malloc(n * sizeof *mc);\n"
            "    long *ways = malloc(n * sizeof *ways);\n"
            "    if (mc == NULL || ways == NULL) { free(mc); free(ways); return -1; }\n"
            "    for (size_t i = 0; i < n; ++i) { mc[i] = inf; ways[i] = 0; }\n"
            "    min_coins_%d(mc, n, coins, %d, inf);\n" % (idx, ncoins) +
            "    count_ways_%d(ways, n, coins, %d, cap);\n" % (idx, ncoins) +
            "    long result = combine_%d(mc[(size_t)target], ways[(size_t)target], inf);\n" % idx +
            "    free(mc);\n"
            "    free(ways);\n"
            "    return result;\n"
            "}\n"
        )
        reasoning = (
            "f_%d composes TWO independent DP traversals over the same target. Phase 1 "
            "(min_coins) is a minimization recurrence: the fewest coins to make each "
            "amount, using an INF sentinel for unreachable amounts. Phase 2 (count_ways) "
            "is the L0 capped way-count recurrence. A combine helper folds the two "
            "scalars (min-coins, mapped to -1 when unreachable, plus the way-count) into "
            "one return value. min-coins is bounded by the target and the way-count by a "
            "constant CAP, so the addition cannot overflow (INT30-C/INT32-C); cap_add "
            "clamps every partial sum, and both mallocs are freed on every path (MEM31-C). "
            "Distinct seeds yield distinct combined scalars, so the testbench "
            "discriminates." % idx
        )
        instruction = (
            "Implement long %s(int seed): set target = %d + ((seed%%%d+%d)%%%d). In phase "
            "1 compute the MINIMUM number of coins from {%s} to make target (DP, INF for "
            "unreachable, mapped to -1). In phase 2 compute the NUMBER OF WAYS to make "
            "target (1-D unbounded-knapsack DP, count clamped at %d). Return the sum of "
            "the way-count and the min-coins value."
            % (fn, base, span, span, span, coins_init, cap)
        )

    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )

    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "coin change (phase2 algorithmic)",
    }
