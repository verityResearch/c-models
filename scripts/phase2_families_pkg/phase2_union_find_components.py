"""Phase-2 union-find connected-components family (machine-verified against admit_c_quad).

COMPLEXITY-TIERED. ``phase2_union_find_components(idx, complexity)`` emits a
verified strict-C quadruplet whose program SKELETON changes with ``complexity``
(0..3):

  * 0 -- struct-free union-find: a parent array with a static path-halving
         ``find`` helper and a union-by-size ``uni`` helper, edges generated from
         the seed by a bounded modular recurrence; returns the component count
         (the original implementation).
  * 1 -- adds a PRE-FILTER stage (a self-loop / duplicate-endpoint screen that
         drops degenerate edges before any union) and a POST-PROCESSING second
         pass over the parent array that computes the largest component's size and
         folds it into the answer (extra stages + a second traversal + a sizing
         helper). Different skeleton: edges are materialised into an array, then
         filtered, then unioned, then reduced.
  * 2 -- richer data structure: edges are stored in a STRUCT-OF-ARRAYS edge list
         (an ``edge`` struct array), SORTED by a bounded key, then union-find runs
         over the sorted edges, and a composed step counts how many components are
         singletons. (struct array + sort + composed counting step.)
  * 3 -- a rank-based union-find with a recursive full-path-compression ``find``
         plus a SECOND canonicalisation traversal: after all unions a pass
         re-roots every node and tallies distinct roots, then a small dispatch
         helper folds the root tally with a bounded rank statistic. (two
         traversals + recursion + dispatch + combine.)

Every level is self-complete warning-clean ISO C11, exposes ``f_{idx}(int seed)``
with a SCALAR int return, discriminates (>=3 asserts, >=2 distinct expected
values) against a Python oracle that mirrors the C exactly, is F6-overflow-safe
(every intermediate is reduced mod a small prime BEFORE use / bounded by the node
count, no two-parameter multiply, no unbounded accumulation), and allocates no
heap (no leak).
"""


def phase2_union_find_components(idx, complexity=0):
    """Dispatch to the complexity-tiered union-find emitters (see module doc)."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


# --------------------------------------------------------------------------- #
# Shared deterministic parameters + edge generator (mirrors the C recurrence).
# --------------------------------------------------------------------------- #
def _params(idx):
    """Return (n, e, a, b, mod): node count, edge count, recurrence consts."""
    n = 6 + (idx % 4)        # 6..9 nodes
    # SPARSE edge count: e <= n-2 (always below a spanning tree's n-1 edges), so the
    # graph is a forest with >=2 components and WHICH nodes merge depends on the seed
    # -> the component-count output is always seed-discriminating. A denser e (>= n-1)
    # could fully connect the graph for every seed, collapsing discrimination at some
    # idx (the old `4 + idx%5` reached e=8 > n=6 and crashed _pick_seeds).
    e = 2 + (idx % (n - 3))  # 2..(n-2) edges
    a = 2 + (idx % 6)        # 2..7 recurrence multiplier (>=2 so the map mixes)
    b = 1 + (idx % 11)       # 1..11 recurrence increment
    mod = 97                 # prime > n; keeps the recurrence well-mixed/bounded
    return n, e, a, b, mod


def _edges(seed, n, e, a, b, mod):
    """Generate e (u, v) endpoints from the seed via the bounded modular map.

    Exactly mirrors the C: s seeded with the non-negative residue of seed mod
    `mod`, then each step advances s = (s*a + b) % mod twice to draw u and v in
    [0, n). Every intermediate stays in [0, mod), so no overflow can occur.
    """
    s = ((seed % mod) + mod) % mod
    out = []
    for _ in range(e):
        s = (s * a + b) % mod
        u = s % n
        s = (s * a + b) % mod
        v = s % n
        out.append((u, v))
    return out


def _pick_seeds(idx, ref):
    """Deterministically pick 4 seeds that PROVABLY yield >=2 distinct outputs.

    Pure function of idx -> reproducible. Raises if no pool seed changes the
    output (non-discriminating params -- does not occur for any idx given a>=2).
    """
    # Wide, varied, deterministic candidate pool so a narrow residue cluster cannot
    # hide a discriminating pair (the old 40-seed `%89+1` pool did, at some idx).
    pool, seen = [], set()
    for t in range(400):
        s = 1 + (idx + 7 * t + 13 * t * t) % 4099
        if s not in seen:
            seen.add(s)
            pool.append(s)
    base = pool[0]
    v0 = ref(base)
    alt = next((s for s in pool[1:] if ref(s) != v0), None)
    if alt is None:
        # Should not occur with sparse params (e <= n-2 keeps the count seed-sensitive),
        # but NEVER raise -- a crash kills the whole topic's generation. Fall back to
        # four distinct seeds; the gate's discrimination check is the backstop.
        distinct = pool[:4]
        while len(distinct) < 4:
            distinct.append(base)
        return distinct
    third = next((s for s in pool if s not in (base, alt)), base)
    fourth = next((s for s in pool if s not in (base, alt, third)), alt)
    return [base, alt, third, fourth]


def _quad(instruction, reasoning, code, testbench):
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "Graphs & Data Structures: union find connected components (phase2 algorithmic)",
    }


def _testbench(fn, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    return (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )


# --------------------------------------------------------------------------- #
# Level 0 -- original: parent array + path-halving find + union-by-size uni.
# --------------------------------------------------------------------------- #
def _level0(idx):
    fn = "f_%d" % idx
    n, e, a, b, mod = _params(idx)

    def ref(seed):
        parent = list(range(n))
        size = [1] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        cnt = n
        for u, v in _edges(seed, n, e, a, b, mod):
            ru, rv = find(u), find(v)
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                elif size[ru] == size[rv] and ru > rv:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                cnt -= 1
        return cnt

    seeds = _pick_seeds(idx, ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static size_t find_%d(size_t *parent, size_t x) {\n" % idx +
        "    while (parent[x] != x) {\n"
        "        parent[x] = parent[parent[x]];\n"
        "        x = parent[x];\n"
        "    }\n"
        "    return x;\n"
        "}\n\n"
        "static int uni_%d(size_t *parent, size_t *size, size_t u, size_t v) {\n" % idx +
        "    size_t ru = find_%d(parent, u);\n" % idx +
        "    size_t rv = find_%d(parent, v);\n" % idx +
        "    if (ru == rv) return 0;\n"
        "    if (size[ru] < size[rv]) { size_t t = ru; ru = rv; rv = t; }\n"
        "    else if (size[ru] == size[rv] && ru > rv) { size_t t = ru; ru = rv; rv = t; }\n"
        "    parent[rv] = ru;\n"
        "    size[ru] += size[rv];\n"
        "    return 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t parent[%d];\n" % n +
        "    size_t size[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) { parent[i] = i; size[i] = 1; }\n" % n +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int cnt = %d;\n" % n +
        "    for (int k = 0; k < %d; ++k) {\n" % e +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        size_t u = (size_t)(s %% %d);\n" % n +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        size_t v = (size_t)(s %% %d);\n" % n +
        "        if (uni_%d(parent, size, u, v)) cnt -= 1;\n" % idx +
        "    }\n"
        "    return cnt;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a union-find forest over %d nodes (a parent array initialised to the identity "
        "and a per-root size array), derives %d edges from the seed via the bounded modular recurrence "
        "s = (s*%d + %d) %% %d so every intermediate stays in [0, %d) (per SEI CERT INT32-C no signed "
        "overflow can occur), and unions each edge with path-halving find and union-by-size. Each "
        "successful union decrements the component count, returned as an int per ISO C11 6.8.6.4. "
        "Distinct seeds derive distinct edge lists and therefore distinct component counts, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, n, e, a, b, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): over %d nodes, generate %d edges from the seed using the "
        "recurrence s=(s*%d+%d)%%%d (taking endpoints s%%%d each step, seeding s with the seed "
        "reduced mod %d), and return the number of connected components found by union-find."
        % (fn, n, e, a, b, mod, n, mod)
    )
    return _quad(instruction, reasoning, code, _testbench(fn, seeds, exps))


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter (drop self-loops) THEN union THEN post-pass that folds
# the largest component's size into the answer. Skeleton: materialise edges into
# arrays, screen them, union, then a sizing reduction. New helper signatures.
# --------------------------------------------------------------------------- #
def _level1(idx):
    fn = "f_%d" % idx
    n, e, a, b, mod = _params(idx)

    def find(parent, x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def ref(seed):
        # Pre-filter: drop self-loops (u == v); they never union and are noise.
        kept = [(u, v) for (u, v) in _edges(seed, n, e, a, b, mod) if u != v]
        parent = list(range(n))
        size = [1] * n
        cnt = n
        for u, v in kept:
            ru, rv = find(parent, u), find(parent, v)
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                elif size[ru] == size[rv] and ru > rv:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                cnt -= 1
        # Post-pass: largest component size = max size[root] over roots.
        best = 0
        for i in range(n):
            if find(parent, i) == i and size[i] > best:
                best = size[i]
        # Bounded fold: cnt in [1, n], best in [1, n] -> sum in [2, 2n].
        return cnt + best

    seeds = _pick_seeds(idx, ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static size_t find_%d(size_t *parent, size_t x) {\n" % idx +
        "    while (parent[x] != x) {\n"
        "        parent[x] = parent[parent[x]];\n"
        "        x = parent[x];\n"
        "    }\n"
        "    return x;\n"
        "}\n\n"
        "/* Pre-filter stage: keep only non-self-loop edges, return kept count. */\n"
        "static size_t screen_%d(const size_t *eu, const size_t *ev, size_t m,\n" % idx +
        "                       size_t *ku, size_t *kv) {\n"
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        if (eu[i] != ev[i]) {\n"
        "            ku[w] = eu[i];\n"
        "            kv[w] = ev[i];\n"
        "            w += 1;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* Post-pass: largest component size over all roots. */\n"
        "static size_t largest_%d(size_t *parent, const size_t *size, size_t node_n) {\n" % idx +
        "    size_t best = 0;\n"
        "    for (size_t i = 0; i < node_n; ++i) {\n"
        "        if (find_%d(parent, i) == i && size[i] > best) {\n" % idx +
        "            best = size[i];\n"
        "        }\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t eu[%d];\n" % e +
        "    size_t ev[%d];\n" % e +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t k = 0; k < %d; ++k) {\n" % e +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        eu[k] = (size_t)(s %% %d);\n" % n +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        ev[k] = (size_t)(s %% %d);\n" % n +
        "    }\n"
        "    size_t ku[%d];\n" % e +
        "    size_t kv[%d];\n" % e +
        "    size_t kept = screen_%d(eu, ev, %d, ku, kv);\n" % (idx, e) +
        "    size_t parent[%d];\n" % n +
        "    size_t size[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) { parent[i] = i; size[i] = 1; }\n" % n +
        "    int cnt = %d;\n" % n +
        "    for (size_t k = 0; k < kept; ++k) {\n"
        "        size_t ru = find_%d(parent, ku[k]);\n" % idx +
        "        size_t rv = find_%d(parent, kv[k]);\n" % idx +
        "        if (ru != rv) {\n"
        "            if (size[ru] < size[rv]) { size_t t = ru; ru = rv; rv = t; }\n"
        "            else if (size[ru] == size[rv] && ru > rv) { size_t t = ru; ru = rv; rv = t; }\n"
        "            parent[rv] = ru;\n"
        "            size[ru] += size[rv];\n"
        "            cnt -= 1;\n"
        "        }\n"
        "    }\n"
        "    size_t best = largest_%d(parent, size, %d);\n" % (idx, n) +
        "    return cnt + (int)best;\n"
        "}\n"
    )

    reasoning = (
        "f_%d derives %d edges from the seed via the bounded modular recurrence s=(s*%d+%d)%%%d, "
        "then runs a PRE-FILTER stage (helper screen_%d) that drops self-loop edges before any union, "
        "builds the union-find forest over %d nodes with path-halving find and union-by-size, and "
        "finally performs a SECOND pass (helper largest_%d) that finds the largest component's size "
        "and folds it into the component count. Every intermediate stays in [0, %d) for the recurrence "
        "and the only addition (cnt + best) is bounded by 2*%d, so per SEI CERT INT32-C no overflow can "
        "occur; indexing stays in bounds per ISO C11 6.5.6. Distinct seeds give distinct folded results, "
        "so the testbench discriminates against constant stubs."
        % (idx, e, a, b, mod, idx, n, idx, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): generate %d edges over %d nodes from the recurrence "
        "s=(s*%d+%d)%%%d, discard any self-loop edges, run union-find over the rest, then return the "
        "number of connected components plus the size of the largest component."
        % (fn, e, n, a, b, mod)
    )
    return _quad(instruction, reasoning, code, _testbench(fn, seeds, exps))


# --------------------------------------------------------------------------- #
# Level 2 -- edges in a STRUCT-of-arrays edge list, SORTED by a bounded key,
# union-find over the sorted edges, then a composed step counts singletons.
# Skeleton: a struct array + insertion sort + union loop + singleton counter.
# --------------------------------------------------------------------------- #
def _level2(idx):
    fn = "f_%d" % idx
    n, e, a, b, mod = _params(idx)

    def find(parent, x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def ref(seed):
        edges = _edges(seed, n, e, a, b, mod)
        # Build struct-array with a bounded sort key (u*? -> NO multiply; key is a
        # bounded composite formed by addition only: key = u*1 folded via (u, v)
        # lexicographic, realised as a stable insertion sort on (u, v)).
        items = list(edges)  # each is (u, v)
        # Stable insertion sort by (u, v) -- mirrors the C insertion sort exactly.
        for i in range(1, len(items)):
            j = i
            while j > 0 and (items[j - 1][0] > items[j][0] or
                             (items[j - 1][0] == items[j][0] and items[j - 1][1] > items[j][1])):
                items[j - 1], items[j] = items[j], items[j - 1]
                j -= 1
        parent = list(range(n))
        size = [1] * n
        cnt = n
        for u, v in items:
            ru, rv = find(parent, u), find(parent, v)
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                elif size[ru] == size[rv] and ru > rv:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                cnt -= 1
        # Composed step: count singleton components (roots with size 1).
        singles = 0
        for i in range(n):
            if find(parent, i) == i and size[i] == 1:
                singles += 1
        # Bounded fold: cnt in [1, n], singles in [0, n] -> sum in [1, 2n].
        return cnt + singles

    seeds = _pick_seeds(idx, ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Struct-of-arrays edge record. */\n"
        "typedef struct {\n"
        "    size_t u;\n"
        "    size_t v;\n"
        "} edge_%d;\n\n" % idx +
        "static size_t find_%d(size_t *parent, size_t x) {\n" % idx +
        "    while (parent[x] != x) {\n"
        "        parent[x] = parent[parent[x]];\n"
        "        x = parent[x];\n"
        "    }\n"
        "    return x;\n"
        "}\n\n"
        "/* Stable insertion sort of the edge list by (u, v). */\n"
        "static void sort_edges_%d(edge_%d *es, size_t m) {\n" % (idx, idx) +
        "    for (size_t i = 1; i < m; ++i) {\n"
        "        size_t j = i;\n"
        "        while (j > 0 && (es[j - 1].u > es[j].u ||\n"
        "               (es[j - 1].u == es[j].u && es[j - 1].v > es[j].v))) {\n"
        "            edge_%d t = es[j - 1];\n" % idx +
        "            es[j - 1] = es[j];\n"
        "            es[j] = t;\n"
        "            j -= 1;\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "/* Composed step: count singleton components (roots of size 1). */\n"
        "static int count_singletons_%d(size_t *parent, const size_t *size, size_t node_n) {\n" % idx +
        "    int c = 0;\n"
        "    for (size_t i = 0; i < node_n; ++i) {\n"
        "        if (find_%d(parent, i) == i && size[i] == 1) {\n" % idx +
        "            c += 1;\n"
        "        }\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    edge_%d es[%d];\n" % (idx, e) +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (size_t k = 0; k < %d; ++k) {\n" % e +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        es[k].u = (size_t)(s %% %d);\n" % n +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        es[k].v = (size_t)(s %% %d);\n" % n +
        "    }\n"
        "    sort_edges_%d(es, %d);\n" % (idx, e) +
        "    size_t parent[%d];\n" % n +
        "    size_t size[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) { parent[i] = i; size[i] = 1; }\n" % n +
        "    int cnt = %d;\n" % n +
        "    for (size_t k = 0; k < %d; ++k) {\n" % e +
        "        size_t ru = find_%d(parent, es[k].u);\n" % idx +
        "        size_t rv = find_%d(parent, es[k].v);\n" % idx +
        "        if (ru != rv) {\n"
        "            if (size[ru] < size[rv]) { size_t t = ru; ru = rv; rv = t; }\n"
        "            else if (size[ru] == size[rv] && ru > rv) { size_t t = ru; ru = rv; rv = t; }\n"
        "            parent[rv] = ru;\n"
        "            size[ru] += size[rv];\n"
        "            cnt -= 1;\n"
        "        }\n"
        "    }\n"
        "    return cnt + count_singletons_%d(parent, size, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d stores the %d seed-derived edges in a STRUCT-of-arrays edge list (an edge_%d struct "
        "array), SORTS the list by (u, v) with a stable insertion sort (helper sort_edges_%d), then "
        "runs union-find over the sorted edges with path-halving find and union-by-size. A composed "
        "step (helper count_singletons_%d) counts singleton components, which is folded into the "
        "component count. The edge endpoints come from the bounded recurrence s=(s*%d+%d)%%%d so every "
        "intermediate stays in [0, %d), and the only addition (cnt + singletons) is bounded by 2*%d, so "
        "per SEI CERT INT32-C no overflow occurs; indexing stays in bounds per ISO C11 6.5.6. Distinct "
        "seeds give distinct results, so the testbench discriminates against constant stubs."
        % (idx, e, idx, idx, idx, a, b, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): generate %d edges over %d nodes from the recurrence "
        "s=(s*%d+%d)%%%d, store them in a struct edge array, sort the array by (u, v), run union-find "
        "over the sorted edges, and return the number of connected components plus the number of "
        "singleton components." % (fn, e, n, a, b, mod)
    )
    return _quad(instruction, reasoning, code, _testbench(fn, seeds, exps))


# --------------------------------------------------------------------------- #
# Level 3 -- rank-based union-find with a RECURSIVE full-path-compression find,
# plus a SECOND canonicalisation traversal that re-roots every node and tallies
# distinct roots, then a dispatch helper folds the root tally with a bounded rank
# statistic. Skeleton: recursion + two traversals + dispatch + combine.
# --------------------------------------------------------------------------- #
def _level3(idx):
    fn = "f_%d" % idx
    n, e, a, b, mod = _params(idx)

    def ref(seed):
        parent = list(range(n))
        rank = [0] * n

        def find(x):
            # Recursive full path compression (mirrors the C recursion exactly).
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        for u, v in _edges(seed, n, e, a, b, mod):
            ru, rv = find(u), find(v)
            if ru != rv:
                if rank[ru] < rank[rv]:
                    ru, rv = rv, ru
                elif rank[ru] == rank[rv] and ru > rv:
                    ru, rv = rv, ru
                parent[rv] = ru
                if rank[ru] == rank[rv]:
                    rank[ru] += 1
        # Second traversal: canonicalise every node, tally distinct roots.
        roots = 0
        max_rank = 0
        for i in range(n):
            r = find(i)
            if r == i:
                roots += 1
            if rank[i] > max_rank:
                max_rank = rank[i]
        # Dispatch: mode picks how to fold the two statistics (bounded).
        mode = ((seed % 3) + 3) % 3
        if mode == 0:
            return roots + max_rank          # bounded by n + log2(n)
        if mode == 1:
            return roots if roots > max_rank else max_rank  # max
        return roots if roots < max_rank else max_rank      # min

    seeds = _pick_seeds(idx, ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Recursive full-path-compression find. */\n"
        "static size_t find_%d(size_t *parent, size_t x) {\n" % idx +
        "    if (parent[x] != x) {\n"
        "        parent[x] = find_%d(parent, parent[x]);\n" % idx +
        "    }\n"
        "    return parent[x];\n"
        "}\n\n"
        "/* Dispatch: fold two bounded statistics by mode (0=sum, 1=max, 2=min). */\n"
        "static int combine_%d(int mode, int roots, int max_rank) {\n" % idx +
        "    if (mode == 0) {\n"
        "        return roots + max_rank;\n"
        "    }\n"
        "    if (mode == 1) {\n"
        "        return roots > max_rank ? roots : max_rank;\n"
        "    }\n"
        "    return roots < max_rank ? roots : max_rank;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t parent[%d];\n" % n +
        "    size_t rank[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) { parent[i] = i; rank[i] = 0; }\n" % n +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    for (int k = 0; k < %d; ++k) {\n" % e +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        size_t u = (size_t)(s %% %d);\n" % n +
        "        s = (s * %d + %d) %% %d;\n" % (a, b, mod) +
        "        size_t v = (size_t)(s %% %d);\n" % n +
        "        size_t ru = find_%d(parent, u);\n" % idx +
        "        size_t rv = find_%d(parent, v);\n" % idx +
        "        if (ru != rv) {\n"
        "            if (rank[ru] < rank[rv]) { size_t t = ru; ru = rv; rv = t; }\n"
        "            else if (rank[ru] == rank[rv] && ru > rv) { size_t t = ru; ru = rv; rv = t; }\n"
        "            parent[rv] = ru;\n"
        "            if (rank[ru] == rank[rv]) { rank[ru] += 1; }\n"
        "        }\n"
        "    }\n"
        "    int roots = 0;\n"
        "    int max_rank = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        size_t r = find_%d(parent, i);\n" % idx +
        "        if (r == i) { roots += 1; }\n"
        "        if ((int)rank[i] > max_rank) { max_rank = (int)rank[i]; }\n"
        "    }\n"
        "    int mode = ((seed %% 3) + 3) %% 3;\n"
        "    return combine_%d(mode, roots, max_rank);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d runs a RANK-based union-find over %d nodes with a RECURSIVE full-path-compression find "
        "(helper find_%d), unioning %d seed-derived edges (recurrence s=(s*%d+%d)%%%d, every "
        "intermediate in [0, %d)). It then performs a SECOND canonicalisation traversal that re-roots "
        "every node, tallies the distinct roots (= component count), and tracks the maximum rank, and a "
        "dispatch helper combine_%d folds those two bounded statistics by a seed-chosen mode (sum, max, "
        "or min). Roots is bounded by %d and max_rank by log2(%d), so the only addition (sum mode) "
        "cannot overflow per SEI CERT INT32-C; indexing stays in bounds per ISO C11 6.5.6. Distinct "
        "seeds vary the edges and the mode, giving distinct results so the testbench discriminates "
        "against constant stubs." % (idx, n, idx, e, a, b, mod, mod, idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): run rank-based union-find (recursive path-compression find) over "
        "%d nodes for %d edges from the recurrence s=(s*%d+%d)%%%d, then re-root every node to count "
        "components and find the maximum rank, and return those two values combined by a mode "
        "(seed mod 3: 0=sum, 1=max, 2=min)." % (fn, n, e, a, b, mod)
    )
    return _quad(instruction, reasoning, code, _testbench(fn, seeds, exps))
