"""Candidate-template family for strict-C generator.

Topic: Data Structures: Graphs (Adjacency Lists/Matrices)

f_{idx}(int seed) builds a small directed graph INTERNALLY from the seed and
returns a SCALAR graph metric. COMPLEXITY-TIERED into four structurally
distinct skeletons (complexity 0..3, clamped internally):

  complexity 0 -- adjacency MATRIX baseline: build a V x V 0/1 adjacency matrix
    in a heap block from a seed-derived edge rule, then count the populated
    edges (the number of 1-entries). One forward build pass + one count pass.

  complexity 1 -- matrix + a DEGREE pre/post stage: build the same matrix, then
    a second pass computes each vertex's out-degree into a degree array, and a
    filter pass sums (out_degree + vertex_index) over the vertices whose
    out-degree is odd. Adds a degree-array stage and a filter->transform shape.

  complexity 2 -- adjacency LIST + BFS reachability: build per-vertex neighbour
    slices in one contiguous heap slab, run a breadth-first search from a
    seed-derived source, and
    return a folded quantity: the number of reachable vertices times a small
    constant plus the source id (a second computed quantity in the result).

  complexity 3 -- adjacency LIST + RECURSIVE DFS depth fold: build the same
    adjacency-list structure, then a recursive depth-first traversal records
    each vertex's discovery depth from the source; return the modular sum of
    (depth + 1) over the reached vertices. A recursive accumulator over a
    pointer-backed neighbour structure (the most elaborate variant).

Every level is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (>=3 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C), is F6-overflow-safe
(vertex count V capped small, all per-vertex quantities bounded by V, every fold
is taken modulo a small modulus or bounded by V so no intermediate can overflow),
and every malloc/calloc is freed on every path (no ASan leak).
"""

_TOPIC = "Data Structures: Graphs (Adjacency Lists/Matrices)"


def family_topic_07(idx, complexity=0):
    """Return a verified strict-C quadruplet for the graphs family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


# --------------------------------------------------------------------------- #
# Shared graph model (the Python oracle MUST mirror the C bit-for-bit).        #
#                                                                             #
# The edge rule is deterministic in (seed, idx): for an ordered pair (u, w)   #
# with u != w over V vertices, an edge u->w exists iff                        #
#     ((s + u * pu + w * pw + off) mod gmod) < thr                            #
# where s is the floored-positive seed reduced mod gmod. All operands are     #
# small (< V*max_p + off < a few hundred), so the intermediate never          #
# overflows; the modulus keeps the test value in [0, gmod).                   #
# --------------------------------------------------------------------------- #
def _params(idx):
    V = 5 + (idx % 4)            # 5..8 vertices (small, F6-safe)
    pu = 1 + (idx % 5)          # 1..5
    pw = 1 + (idx % 7)          # 1..7
    off = idx % 13              # 0..12
    gmod = 7 + (idx % 5)        # 7..11
    thr = 2 + (idx % 4)         # 2..5  (edge density knob, < gmod)
    return V, pu, pw, off, gmod, thr


def _edge(seed, u, w, pu, pw, off, gmod, thr):
    """Mirror the C edge test. Floored modulo keeps Python == C for any seed."""
    s = ((seed % gmod) + gmod) % gmod
    val = (s + u * pu + w * pw + off) % gmod
    return val < thr


def _adj(seed, V, pu, pw, off, gmod, thr):
    """Adjacency-list oracle: adj[u] = ascending list of out-neighbours."""
    adj = [[] for _ in range(V)]
    for u in range(V):
        for w in range(V):
            if u != w and _edge(seed, u, w, pu, pw, off, gmod, thr):
                adj[u].append(w)
    return adj


SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647)


def _oracle_with_params(seed, idx, complexity, params):
    """Mirror one graph tier for an exact effective parameter tuple."""
    complexity = max(0, min(int(complexity), 3))
    V, pu, pw, off, gmod, thr = params
    adj = _adj(seed, V, pu, pw, off, gmod, thr)
    if complexity == 0:
        return sum(len(row) for row in adj)
    if complexity == 1:
        return sum(
            len(adj[u]) + u for u in range(V) if len(adj[u]) % 2 == 1
        )

    src = ((seed % V) + V) % V
    if complexity == 2:
        src = src * (1 + idx % 3) % V
        visited = {src}
        queue = [src]
        for x in queue:
            for y in adj[x]:
                if y not in visited:
                    visited.add(y)
                    queue.append(y)
        return len(visited) * 3 + src

    depth = [-1] * V

    def dfs(x, current_depth):
        depth[x] = current_depth
        for y in adj[x]:
            if depth[y] < 0:
                dfs(y, current_depth + 1)

    dfs(src, 0)
    rmod = 17 + (idx % 11)
    return sum(value + 1 for value in depth if value >= 0) % rmod


def _tier_params(idx, complexity):
    """Choose the first nearby modulus discriminating signed-bound probes."""
    base = _params(idx)
    V, pu, pw, off, gmod, thr = base
    for candidate_mod in range(gmod, gmod + 3):
        params = (V, pu, pw, off, candidate_mod, thr)
        outputs = {
            _oracle_with_params(seed, idx, complexity, params) for seed in SEEDS
        }
        if len(outputs) >= 2:
            return params
    raise RuntimeError("topic 07 could not build a discriminating bench")


def _oracle_topic_07(seed, idx, complexity=0):
    """Public mutation oracle using the generator's effective parameters."""
    return _oracle_with_params(seed, idx, complexity, _tier_params(idx, complexity))


# C snippet shared by every tier: declare the edge predicate as a static helper.
# Returns 1 iff there is a directed edge u->w (u != w handled by the caller).
def _edge_helper_c(idx, pu, pw, off, gmod, thr):
    return (
        "/* Directed-edge predicate: edge u->w exists iff a bounded modular\n"
        " * test value falls under the density threshold. All operands are\n"
        " * small (V<=8, p<=7), so the sum cannot overflow int. */\n"
        "static int edge_%d(int seed, int u, int w) {\n" % idx +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (gmod, gmod, gmod) +
        "    int val = (s + u * %d + w * %d + %d) %% %d;\n" % (pu, pw, off, gmod) +
        "    return val < %d;\n" % thr +
        "}\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- adjacency MATRIX baseline: build matrix, count 1-entries.         #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    V, pu, pw, off, gmod, thr = _tier_params(idx, 0)
    exps = [_oracle_topic_07(seed, idx, 0) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _edge_helper_c(idx, pu, pw, off, gmod, thr) +
        "\n"
        "int %s(int seed) {\n" % fn +
        "    int V = %d;\n" % V +
        "    /* V x V adjacency matrix, row-major, 0/1 entries. */\n"
        "    int *m = calloc((size_t)V * (size_t)V, sizeof(int));\n"
        "    if (m == NULL) return -1;\n"
        "    for (int u = 0; u < V; ++u) {\n"
        "        for (int w = 0; w < V; ++w) {\n"
        "            if (u != w && edge_%d(seed, u, w)) {\n" % idx +
        "                m[u * V + w] = 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    /* Count populated edges (bounded by V*V <= 64). */\n"
        "    int count = 0;\n"
        "    for (int i = 0; i < V * V; ++i) {\n"
        "        count += m[i];\n"
        "    }\n"
        "    free(m);\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d x %d directed adjacency matrix in a calloc'd block from a bounded "
        "modular edge predicate (the test value is reduced mod %d so it lies in [0, %d) and the "
        "operands u*%d + w*%d + offset are all < a few hundred, so per SEI CERT INT30-C/INT32-C "
        "no signed overflow can occur), then counts the populated edges. The count is bounded by "
        "V*V <= 64 so it cannot overflow either. The row-major index u*V + w stays within the "
        "calloc'd V*V object per ISO C11 6.5.6, and the single allocation is freed before every "
        "return per SEI CERT MEM31-C. Distinct seeds populate different edge sets, so the edge "
        "count differs across seeds and the testbench discriminates against any constant stub."
        % (idx, V, V, gmod, gmod, pu, pw)
    )
    instruction = (
        "Implement int %s(int seed): build a %d x %d directed adjacency matrix where edge u->w "
        "exists iff ((seed mod %d) + u*%d + w*%d + %d) mod %d < %d (and u != w), then return the "
        "total number of edges." % (fn, V, V, gmod, pu, pw, off, gmod, thr)
    )
    return _quad(fn, exps, code, reasoning, instruction,
                 "Data Structures: adjacency matrix build + edge count (graphs)")


# --------------------------------------------------------------------------- #
# Level 1 -- matrix + out-degree array + odd-degree filter/transform sum.      #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    V, pu, pw, off, gmod, thr = _tier_params(idx, 1)
    exps = [_oracle_topic_07(seed, idx, 1) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _edge_helper_c(idx, pu, pw, off, gmod, thr) +
        "\n"
        "int %s(int seed) {\n" % fn +
        "    int V = %d;\n" % V +
        "    int *storage = calloc((size_t)V * (size_t)(V + 1), sizeof(int));\n"
        "    if (storage == NULL) return -1;\n"
        "    int *m = storage;\n"
        "    int *deg = storage + V * V;\n"
        "    /* Stage 1: build the matrix. */\n"
        "    for (int u = 0; u < V; ++u) {\n"
        "        for (int w = 0; w < V; ++w) {\n"
        "            if (u != w && edge_%d(seed, u, w)) {\n" % idx +
        "                m[u * V + w] = 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    /* Stage 2: out-degree per vertex from the matrix rows. */\n"
        "    for (int u = 0; u < V; ++u) {\n"
        "        for (int w = 0; w < V; ++w) {\n"
        "            deg[u] += m[u * V + w];\n"
        "        }\n"
        "    }\n"
        "    /* Stage 3: filter+transform -- sum (out_degree + index) over\n"
        "     * vertices whose out-degree is odd. Bounded by V*(V+V) <= 128. */\n"
        "    int total = 0;\n"
        "    for (int u = 0; u < V; ++u) {\n"
        "        if (deg[u] % 2 == 1) {\n"
        "            total += deg[u] + u;\n"
        "        }\n"
        "    }\n"
        "    free(storage);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d x %d directed adjacency matrix from a bounded modular edge predicate "
        "(value reduced mod %d into [0, %d), operands < a few hundred, so per SEI CERT "
        "INT30-C/INT32-C no overflow), then runs a three-stage pipeline: stage 2 computes each "
        "vertex's out-degree by summing its matrix row (each degree <= V <= 8), and stage 3 is a "
        "filter+transform that sums (out_degree + vertex_index) over only the odd-out-degree "
        "vertices. The accumulator is bounded by V*(V + V) <= 128 so it cannot overflow. Both "
        "matrix and degree slices share one calloc'd block freed on every path per SEI CERT MEM31-C; matrix indexing u*V + w "
        "stays in bounds per ISO C11 6.5.6. Distinct seeds yield distinct degree profiles and thus "
        "distinct sums, so the testbench discriminates against any constant stub."
        % (idx, V, V, gmod, gmod)
    )
    instruction = (
        "Implement int %s(int seed): build a %d x %d directed adjacency matrix (edge u->w iff "
        "((seed mod %d) + u*%d + w*%d + %d) mod %d < %d, u != w), compute each vertex's out-degree, "
        "and return the sum of (out_degree + vertex_index) over the vertices with odd out-degree."
        % (fn, V, V, gmod, pu, pw, off, gmod, thr)
    )
    return _quad(fn, exps, code, reasoning, instruction,
                 "Data Structures: adjacency matrix + out-degree filter fold (graphs)")


# --------------------------------------------------------------------------- #
# Level 2 -- adjacency LIST (heap neighbour arrays) + BFS reachability fold.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    V, pu, pw, off, gmod, thr = _tier_params(idx, 2)
    src_mul = 1 + (idx % 3)     # source = (seed-derived) mod V

    exps = [_oracle_topic_07(seed, idx, 2) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _edge_helper_c(idx, pu, pw, off, gmod, thr) +
        "\n"
        "/* Adjacency-list bucket: a heap array of out-neighbour ids. */\n"
        "typedef struct AdjList_%d { int *to; int len; } AdjList_%d;\n\n" % (idx, idx) +
        "static void free_adj_%d(AdjList_%d *lists, int *edges) {\n" % (idx, idx) +
        "    free(edges);\n"
        "    free(lists);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int V = %d;\n" % V +
        "    AdjList_%d *lists = calloc((size_t)V, sizeof(AdjList_%d));\n" % (idx, idx) +
        "    if (lists == NULL) return -1;\n"
        "    int *edges = malloc((size_t)V * (size_t)V * sizeof(int));\n"
        "    if (edges == NULL) { free(lists); return -1; }\n"
        "    /* One pass fills fixed-capacity contiguous neighbour slices. */\n"
        "    for (int u = 0; u < V; ++u) {\n"
        "        lists[u].to = edges + u * V;\n"
        "        for (int w = 0; w < V; ++w) {\n"
        "            if (u != w && edge_%d(seed, u, w)) {\n" % idx +
        "                lists[u].to[lists[u].len] = w;\n"
        "                lists[u].len += 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    /* BFS from a seed-derived source over the adjacency list. */\n"
        "    int src = ((((seed %% V) + V) %% V) * %d) %% V;\n" % src_mul +
        "    int *work = calloc((size_t)V * 2U, sizeof(int));\n"
        "    if (work == NULL) { free_adj_%d(lists, edges); return -1; }\n" % idx +
        "    int *visited = work;\n"
        "    int *queue = work + V;\n"
        "    int head = 0, tail = 0, reachable = 0;\n"
        "    visited[src] = 1;\n"
        "    queue[tail++] = src;\n"
        "    while (head < tail) {\n"
        "        int x = queue[head++];\n"
        "        reachable += 1;\n"
        "        for (int k = 0; k < lists[x].len; ++k) {\n"
        "            int y = lists[x].to[k];\n"
        "            if (!visited[y]) { visited[y] = 1; queue[tail++] = y; }\n"
        "        }\n"
        "    }\n"
        "    free(work);\n"
        "    free_adj_%d(lists, edges);\n" % idx +
        "    /* Fold a second quantity in: reachable*3 + src (bounded by 4*V). */\n"
        "    return reachable * 3 + src;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a genuine adjacency-list graph over %d vertices: one contiguous V*V heap slab "
        "provides fixed-capacity per-vertex neighbour slices, populated in one pass (the bounded modular edge predicate "
        "reduced mod %d into [0, %d), so per SEI CERT INT30-C/INT32-C no "
        "operand overflows). A breadth-first search from a seed-derived source (reduced mod V so it "
        "is a valid vertex) counts reachable vertices into a queue of size V; head/tail never exceed "
        "V because each vertex is enqueued at most once (visited guard). The result folds a second "
        "quantity, reachable*3 + src, which is bounded by 4*V <= 32 so it cannot overflow. Every "
        "allocation is freed on every success and error path per SEI CERT MEM31-C. Distinct seeds "
        "produce different reachable sets and sources, so the testbench discriminates against any "
        "constant stub." % (idx, V, gmod, gmod)
    )
    instruction = (
        "Implement int %s(int seed): build a directed adjacency-list graph over %d vertices (edge "
        "u->w iff ((seed mod %d) + u*%d + w*%d + %d) mod %d < %d, u != w), run a BFS from source "
        "((seed mod V)*%d) mod V, and return reachable_count*3 + source."
        % (fn, V, gmod, pu, pw, off, gmod, thr, src_mul)
    )
    return _quad(fn, exps, code, reasoning, instruction,
                 "Data Structures: adjacency list build + BFS reachability fold (graphs)")


# --------------------------------------------------------------------------- #
# Level 3 -- adjacency LIST + RECURSIVE DFS depth fold (most elaborate).       #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    V, pu, pw, off, gmod, thr = _tier_params(idx, 3)
    rmod = 17 + (idx % 11)      # fold modulus (17..27)

    exps = [_oracle_topic_07(seed, idx, 3) for seed in SEEDS]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _edge_helper_c(idx, pu, pw, off, gmod, thr) +
        "\n"
        "typedef struct AdjList_%d { int *to; int len; } AdjList_%d;\n\n" % (idx, idx) +
        "static void free_adj_%d(AdjList_%d *lists, int *edges) {\n" % (idx, idx) +
        "    free(edges);\n"
        "    free(lists);\n"
        "}\n\n"
        "/* Recursive DFS: record each vertex's discovery depth; first visit wins\n"
        " * (the depth guard prevents re-entry, so recursion depth <= V). */\n"
        "static void dfs_%d(const AdjList_%d *lists, int x, int d, int *depth) {\n" % (idx, idx) +
        "    depth[x] = d;\n"
        "    for (int k = 0; k < lists[x].len; ++k) {\n"
        "        int y = lists[x].to[k];\n"
        "        if (depth[y] < 0) { dfs_%d(lists, y, d + 1, depth); }\n" % idx +
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int V = %d;\n" % V +
        "    AdjList_%d *lists = calloc((size_t)V, sizeof(AdjList_%d));\n" % (idx, idx) +
        "    if (lists == NULL) return -1;\n"
        "    int *edges = malloc((size_t)V * (size_t)V * sizeof(int));\n"
        "    if (edges == NULL) { free(lists); return -1; }\n"
        "    /* One pass fills fixed-capacity contiguous neighbour slices. */\n"
        "    for (int u = 0; u < V; ++u) {\n"
        "        lists[u].to = edges + u * V;\n"
        "        for (int w = 0; w < V; ++w) {\n"
        "            if (u != w && edge_%d(seed, u, w)) {\n" % idx +
        "                lists[u].to[lists[u].len] = w;\n"
        "                lists[u].len += 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    /* Recursive DFS from a seed-derived source, recording depths. */\n"
        "    int src = ((seed % V) + V) % V;\n" +
        "    int *depth = malloc((size_t)V * sizeof(int));\n"
        "    if (depth == NULL) { free_adj_%d(lists, edges); return -1; }\n" % idx +
        "    for (int i = 0; i < V; ++i) { depth[i] = -1; }\n"
        "    dfs_%d(lists, src, 0, depth);\n" % idx +
        "    /* Fold: modular sum of (depth + 1) over the reached vertices. */\n"
        "    int total = 0;\n"
        "    for (int x = 0; x < V; ++x) {\n"
        "        if (depth[x] >= 0) { total = (total + depth[x] + 1) %% %d; }\n" % rmod +
        "    }\n"
        "    free(depth);\n"
        "    free_adj_%d(lists, edges);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a directed adjacency-list graph over %d vertices in one contiguous V*V heap slab and one fill "
        "pass; the bounded modular edge predicate is reduced mod %d into [0, %d) so per SEI CERT "
        "INT30-C/INT32-C no operand overflows), then runs a RECURSIVE depth-first search from a "
        "seed-derived source. dfs records each vertex's discovery depth and only recurses into "
        "vertices not yet discovered (depth < 0), so each vertex is entered at most once and the "
        "recursion depth is at most V <= 8 -- no stack overflow and no infinite recursion even on a "
        "cyclic graph. The result is a modular sum of (depth + 1) over the reached vertices taken "
        "mod %d, so the accumulator stays in [0, %d) and cannot overflow. Each malloc'd neighbour "
        "array, the lists block, and the depth array are freed on every path per SEI CERT MEM31-C. "
        "Distinct seeds yield distinct reachable-depth profiles and thus distinct sums, so the "
        "testbench discriminates against any constant stub." % (idx, V, gmod, gmod, rmod, rmod)
    )
    instruction = (
        "Implement int %s(int seed): build a directed adjacency-list graph over %d vertices (edge "
        "u->w iff ((seed mod %d) + u*%d + w*%d + %d) mod %d < %d, u != w), run a recursive DFS from "
        "source (seed mod %d) recording each reached vertex's depth, and return the sum of (depth+1) "
        "over reached vertices modulo %d." % (fn, V, gmod, pu, pw, off, gmod, thr, V, rmod)
    )
    return _quad(fn, exps, code, reasoning, instruction,
                 "Data Structures: adjacency list + recursive DFS depth fold (graphs)")


# --- shared quadruplet assembly ---------------------------------------------
def _quad(fn, exps, code, reasoning, instruction, topic):
    if len(set(exps)) < 2:
        raise ValueError("topic 07 oracle inputs do not discriminate")
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e)
                        for s, e in zip(SEEDS, exps))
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
        "topic": _TOPIC,
    }


def gen_topic_07_tests(idx, complexity=0):
    """Spec-derived graph seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_07(seed, idx, complexity),
            discriminates_because=f"graph-seed:{seed}",
        )
        for seed in SEEDS
    ]


family_topic_07.gen_tests = gen_topic_07_tests


def gen_topic_07_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for graph metrics."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_07(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_07(seed, idx, complexity),
            sample_inputs=SEEDS,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=SEEDS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_07.gen_negatives = gen_topic_07_negatives
