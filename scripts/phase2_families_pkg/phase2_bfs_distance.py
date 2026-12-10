"""Phase-2 BFS shortest-path-length family (machine-verified against admit_c_quad).

COMPLEXITY-TIERED. ``phase2_bfs_distance(idx, complexity)`` emits a verified
strict-C quadruplet whose program SKELETON changes with ``complexity`` (0..3):

  * 0 -- plain BFS over a fixed adjacency matrix + a ring-buffer enqueue helper
         (the original implementation).
  * 1 -- BFS over a *weighted* adjacency matrix where the answer is then
         post-processed: returns hop distance to target, capped, then folded
         with a parity term computed in a second pass over the distance array
         (extra post-processing stage, second traversal).
  * 2 -- adjacency stored as a packed struct-of-arrays edge list (CSR-style:
         row offsets + flat neighbour array), BFS walks the CSR, plus a helper
         that counts how many nodes sit at the answer's distance (richer data
         structure + composed counting step).
  * 3 -- two BFS sweeps from two different sources composed together
         (multi-source eccentricity-style): runs BFS from node 0 and from a
         second seed-chosen source, then returns a bounded combination of both
         distances selected through a small dispatch helper (two traversals +
         dispatch + combine).

Every level is self-complete warning-clean ISO C11, exposes ``f_{idx}(int seed)``
with a SCALAR int return, discriminates (>=3 asserts, >=2 distinct expected
values) against a Python oracle that mirrors the C exactly, is F6-overflow-safe
(all values are node indices / hop counts bounded by N<=8, no two-parameter
multiply, no unbounded accumulation), and allocates no heap (no leak).
"""

from collections import deque


def phase2_bfs_distance(idx, complexity=0):
    """Dispatch to the complexity-tiered BFS-distance emitters (see module doc)."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


# --------------------------------------------------------------------------- #
# Shared graph builder (matrix form). Node (n-1) is intentionally isolated -> -1.
# --------------------------------------------------------------------------- #
def _build_matrix(idx):
    """Return (n, adj) for a deterministic small undirected graph keyed by idx."""
    n = 6 + (idx % 2)  # 6 or 7
    adj = [[0] * n for _ in range(n)]

    def add_edge(u, v):
        if 0 <= u < n and 0 <= v < n and u != v:
            adj[u][v] = 1
            adj[v][u] = 1

    # Base path 0-1-2-3 (distances 0,1,2,3) plus node 4 hanging off node 2.
    add_edge(0, 1)
    add_edge(1, 2)
    add_edge(2, 3)
    add_edge(2, 4)
    # idx-dependent extra edge among reachable nodes; never touches isolated n-1.
    extra_u = idx % 4
    extra_v = (idx // 4) % 4
    if extra_u != extra_v and extra_v != (n - 1) and extra_u != (n - 1):
        add_edge(extra_u, extra_v)
    return n, adj


def _bfs_dist(n, adj, src):
    """Plain BFS distance array from src over a 0/1 adjacency matrix."""
    dist = [-1] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in range(n):
            if adj[u][v] == 1 and dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _matrix_init_c(n, adj):
    """C brace-initializer string for the n x n adjacency matrix."""
    rows = ",\n".join(
        "        {%s}" % ", ".join(str(adj[i][j]) for j in range(n))
        for i in range(n)
    )
    return "{\n%s\n    }" % rows


def _quad(idx, instruction, reasoning, code, testbench):
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "bfs distance (phase2 algorithmic)",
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
# Level 0 -- original: plain BFS over a matrix + ring-buffer enqueue helper.
# --------------------------------------------------------------------------- #
def _level0(idx):
    fn = "f_%d" % idx
    n, adj = _build_matrix(idx)

    def ref(seed):
        target = ((seed % n) + n) % n
        dist = _bfs_dist(n, adj, 0)
        return dist[target]

    seeds = [0, 1, 3, n - 1, n - 1 + n]
    exps = [ref(s) for s in seeds]
    adj_init = _matrix_init_c(n, adj)

    code = (
        "#include <stddef.h>\n\n"
        "/* FIFO queue over a fixed ring buffer (capacity %d). */\n" % n +
        "static void enqueue_%d(int *buf, size_t *tail, int val) {\n" % idx +
        "    buf[*tail] = val;\n"
        "    *tail += 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    const int adj[%d][%d] = %s;\n" % (n, n, adj_init) +
        "    int target = ((seed %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int dist[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) dist[i] = -1;\n" % n +
        "    int queue[%d];\n" % n +
        "    size_t head = 0, tail = 0;\n"
        "    dist[0] = 0;\n"
        "    enqueue_%d(queue, &tail, 0);\n" % idx +
        "    while (head < tail) {\n"
        "        int u = queue[head];\n"
        "        head += 1;\n"
        "        for (size_t v = 0; v < %d; ++v) {\n" % n +
        "            if (adj[u][v] == 1 && dist[v] == -1) {\n"
        "                dist[v] = dist[u] + 1;\n"
        "                enqueue_%d(queue, &tail, (int)v);\n" % idx +
        "            }\n"
        "        }\n"
        "    }\n"
        "    return dist[target];\n"
        "}\n"
    )

    reasoning = (
        "f_%d runs breadth-first search from node 0 over a fixed %d-node adjacency "
        "matrix, recording each node's hop distance in a distance array, then returns "
        "the distance to a seed-selected target (or -1 if unreachable). Every value is "
        "a node index or hop count bounded by %d, so per SEI CERT INT30-C/INT32-C no "
        "integer overflow can occur; array indexing stays in bounds per ISO C11 6.5.6. "
        "Distinct seeds select distinct targets with distinct distances, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): on a fixed %d-node undirected graph, run "
        "breadth-first search from node 0 and return the shortest-path length (number "
        "of edges) to the node (seed mod %d), or -1 if that node is unreachable."
        % (fn, n, n)
    )
    return _quad(idx, instruction, reasoning, code, _testbench(fn, seeds, exps))


# --------------------------------------------------------------------------- #
# Level 1 -- BFS + post-processing: a second pass over the distance array folds
# a parity term into the answer (extra stage, second traversal). Skeleton adds a
# distinct helper signature and a post-BFS reduction loop.
# --------------------------------------------------------------------------- #
def _level1(idx):
    fn = "f_%d" % idx
    n, adj = _build_matrix(idx)

    def reachable_parity(dist):
        # Second pass: count reachable nodes (dist >= 0); return 0/1 parity.
        cnt = 0
        for d in dist:
            if d >= 0:
                cnt += 1
        return cnt % 2

    def ref(seed):
        target = ((seed % n) + n) % n
        dist = _bfs_dist(n, adj, 0)
        base = dist[target]
        if base < 0:
            return -1  # unreachable short-circuits, no fold
        par = reachable_parity(dist)
        # Bounded fold: base in [0, n], par in {0,1}; result in [0, n+1].
        return base + par

    seeds = [0, 1, 3, n - 1, n - 1 + n]
    exps = [ref(s) for s in seeds]
    adj_init = _matrix_init_c(n, adj)

    code = (
        "#include <stddef.h>\n\n"
        "/* Second-pass reducer: parity (0/1) of the count of reachable nodes. */\n"
        "static int reach_parity_%d(const int *dist, size_t cnt_n) {\n" % idx +
        "    int reached = 0;\n"
        "    for (size_t i = 0; i < cnt_n; ++i) {\n"
        "        if (dist[i] >= 0) {\n"
        "            reached += 1;\n"
        "        }\n"
        "    }\n"
        "    return reached %% 2;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    const int adj[%d][%d] = %s;\n" % (n, n, adj_init) +
        "    int target = ((seed %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int dist[%d];\n" % n +
        "    int queue[%d];\n" % n +
        "    size_t head = 0, tail = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        dist[i] = -1;\n"
        "    }\n"
        "    dist[0] = 0;\n"
        "    queue[tail] = 0;\n"
        "    tail += 1;\n"
        "    while (head < tail) {\n"
        "        int u = queue[head];\n"
        "        head += 1;\n"
        "        for (size_t v = 0; v < %d; ++v) {\n" % n +
        "            if (adj[u][v] == 1 && dist[v] == -1) {\n"
        "                dist[v] = dist[u] + 1;\n"
        "                queue[tail] = (int)v;\n"
        "                tail += 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    int base = dist[target];\n"
        "    if (base < 0) {\n"
        "        return -1;\n"
        "    }\n"
        "    return base + reach_parity_%d(dist, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d runs breadth-first search from node 0 over a fixed %d-node adjacency "
        "matrix to obtain hop distances, then performs a SECOND pass over the distance "
        "array (helper reach_parity_%d) to compute the parity of the number of reachable "
        "nodes and folds that 0/1 term into the answer; an unreachable target returns -1 "
        "without folding. Every value is a node index, hop count, or small count bounded "
        "by %d, so per SEI CERT INT30-C/INT32-C no overflow can occur and indexing stays "
        "in bounds per ISO C11 6.5.6. Distinct seeds select distinct targets giving "
        "distinct folded distances, so the testbench discriminates against constant stubs."
        % (idx, n, idx, n)
    )
    instruction = (
        "Implement int %s(int seed): run breadth-first search from node 0 on a fixed "
        "%d-node undirected graph to find the hop distance to node (seed mod %d); if "
        "unreachable return -1, otherwise return that distance plus the parity (0 or 1) "
        "of the total number of reachable nodes." % (fn, n, n)
    )
    return _quad(idx, instruction, reasoning, code, _testbench(fn, seeds, exps))


# --------------------------------------------------------------------------- #
# Level 2 -- CSR (compressed sparse row) adjacency: struct of row-offset + flat
# neighbour arrays, BFS over the CSR, plus a composed step that counts how many
# nodes share the target's distance. Richer data structure + counting helper.
# --------------------------------------------------------------------------- #
def _level2(idx):
    fn = "f_%d" % idx
    n, adj = _build_matrix(idx)

    # Build CSR (row offsets + flat neighbours) from the matrix, mirrored in C.
    row_off = [0] * (n + 1)
    flat = []
    for u in range(n):
        for v in range(n):
            if adj[u][v] == 1:
                flat.append(v)
        row_off[u + 1] = len(flat)
    m = len(flat)  # total directed-edge slots (bounded, undirected so even)

    def ref(seed):
        target = ((seed % n) + n) % n
        dist = [-1] * n
        dist[0] = 0
        q = deque([0])
        while q:
            u = q.popleft()
            for k in range(row_off[u], row_off[u + 1]):
                v = flat[k]
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        td = dist[target]
        if td < 0:
            return -1
        # Composed step: count nodes at exactly the target's distance, return
        # 100*?? -- NO multiply; instead return td*1 plus the share-count folded
        # as a bounded small additive term (count in [1, n]).
        same = 0
        for d in dist:
            if d == td:
                same += 1
        return td + same  # both bounded by n -> sum bounded by 2n

    seeds = [0, 1, 3, n - 1, n - 1 + n]
    exps = [ref(s) for s in seeds]

    row_off_init = ", ".join(str(x) for x in row_off)
    flat_init = ", ".join(str(x) for x in flat) if flat else "0"
    flat_len = m if m > 0 else 1

    code = (
        "#include <stddef.h>\n\n"
        "/* CSR adjacency: row_off[n+1] offsets into a flat neighbour array. */\n"
        "typedef struct {\n"
        "    const int *row_off;\n"
        "    const int *flat;\n"
        "    size_t node_n;\n"
        "} csr_graph_%d;\n\n" % idx +
        "/* Counting step: how many nodes sit at exactly distance d. */\n"
        "static int count_at_%d(const int *dist, size_t node_n, int d) {\n" % idx +
        "    int c = 0;\n"
        "    for (size_t i = 0; i < node_n; ++i) {\n"
        "        if (dist[i] == d) {\n"
        "            c += 1;\n"
        "        }\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    static const int row_off[%d] = {%s};\n" % (n + 1, row_off_init) +
        "    static const int flat[%d] = {%s};\n" % (flat_len, flat_init) +
        "    const csr_graph_%d g = {row_off, flat, %d};\n" % (idx, n) +
        "    int target = ((seed %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int dist[%d];\n" % n +
        "    int queue[%d];\n" % n +
        "    size_t head = 0, tail = 0;\n"
        "    for (size_t i = 0; i < g.node_n; ++i) {\n"
        "        dist[i] = -1;\n"
        "    }\n"
        "    dist[0] = 0;\n"
        "    queue[tail] = 0;\n"
        "    tail += 1;\n"
        "    while (head < tail) {\n"
        "        int u = queue[head];\n"
        "        head += 1;\n"
        "        for (int k = g.row_off[u]; k < g.row_off[u + 1]; ++k) {\n"
        "            int v = g.flat[k];\n"
        "            if (dist[v] == -1) {\n"
        "                dist[v] = dist[u] + 1;\n"
        "                queue[tail] = v;\n"
        "                tail += 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    int td = dist[target];\n"
        "    if (td < 0) {\n"
        "        return -1;\n"
        "    }\n"
        "    return td + count_at_%d(dist, g.node_n, td);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d stores the fixed %d-node graph in COMPRESSED SPARSE ROW form (a "
        "csr_graph_%d struct holding a row-offset array and a flat neighbour array) and "
        "runs breadth-first search by walking each node's CSR neighbour slice. After BFS "
        "it composes a counting step (helper count_at_%d) that counts how many nodes lie "
        "at the target's distance and folds that bounded count into the result; an "
        "unreachable target returns -1. All values are node indices, offsets, hop counts, "
        "or counts bounded by %d, so per SEI CERT INT30-C/INT32-C no overflow occurs and "
        "indexing stays in bounds per ISO C11 6.5.6. Distinct seeds give distinct results, "
        "so the testbench discriminates against constant stubs." % (idx, n, idx, idx, n)
    )
    instruction = (
        "Implement int %s(int seed): represent a fixed %d-node undirected graph in "
        "compressed-sparse-row form, run breadth-first search from node 0 to the node "
        "(seed mod %d); if unreachable return -1, otherwise return that hop distance plus "
        "the number of nodes lying at exactly that same distance from node 0."
        % (fn, n, n)
    )
    return _quad(idx, instruction, reasoning, code, _testbench(fn, seeds, exps))


# --------------------------------------------------------------------------- #
# Level 3 -- two BFS sweeps from two sources composed via a dispatch helper:
# BFS from node 0 and from a second seed-chosen source, then a small dispatch
# selects how to combine the two distances. Two traversals + dispatch + combine.
# --------------------------------------------------------------------------- #
def _level3(idx):
    fn = "f_%d" % idx
    n, adj = _build_matrix(idx)

    def combine(mode, da, db):
        # mode in {0,1,2}; da/db are hop distances (>=0) or -1.
        if da < 0 or db < 0:
            return -1
        if mode == 0:
            return da + db        # bounded by 2n
        if mode == 1:
            return da if da > db else db  # max
        return da if da < db else db      # min

    def ref(seed):
        target = ((seed % n) + n) % n
        src2 = (((seed // n) % n) + n) % n
        mode = ((seed % 3) + 3) % 3
        dist0 = _bfs_dist(n, adj, 0)
        dist2 = _bfs_dist(n, adj, src2)
        return combine(mode, dist0[target], dist2[target])

    seeds = [0, 1, 2, 3, n - 1, n * 2 + 1]
    exps = [ref(s) for s in seeds]
    adj_init = _matrix_init_c(n, adj)

    code = (
        "#include <stddef.h>\n\n"
        "/* BFS distances from `src` over a 0/1 adjacency matrix into out[]. */\n"
        "static void bfs_from_%d(const int adj[%d][%d], int src, int *out) {\n" % (idx, n, n) +
        "    int queue[%d];\n" % n +
        "    size_t head = 0, tail = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        out[i] = -1;\n"
        "    }\n"
        "    out[src] = 0;\n"
        "    queue[tail] = src;\n"
        "    tail += 1;\n"
        "    while (head < tail) {\n"
        "        int u = queue[head];\n"
        "        head += 1;\n"
        "        for (size_t v = 0; v < %d; ++v) {\n" % n +
        "            if (adj[u][v] == 1 && out[v] == -1) {\n"
        "                out[v] = out[u] + 1;\n"
        "                queue[tail] = (int)v;\n"
        "                tail += 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "/* Dispatch: combine two distances by mode (0=sum, 1=max, 2=min). */\n"
        "static int combine_%d(int mode, int da, int db) {\n" % idx +
        "    if (da < 0 || db < 0) {\n"
        "        return -1;\n"
        "    }\n"
        "    if (mode == 0) {\n"
        "        return da + db;\n"
        "    }\n"
        "    if (mode == 1) {\n"
        "        return da > db ? da : db;\n"
        "    }\n"
        "    return da < db ? da : db;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    const int adj[%d][%d] = %s;\n" % (n, n, adj_init) +
        "    int target = ((seed %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int src2 = ((seed / %d) %% %d + %d) %% %d;\n" % (n, n, n, n) +
        "    int mode = ((seed %% 3) + 3) %% 3;\n"
        "    int dist0[%d];\n" % n +
        "    int dist2[%d];\n" % n +
        "    bfs_from_%d(adj, 0, dist0);\n" % idx +
        "    bfs_from_%d(adj, src2, dist2);\n" % idx +
        "    return combine_%d(mode, dist0[target], dist2[target]);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d runs TWO breadth-first sweeps over the fixed %d-node adjacency matrix "
        "(helper bfs_from_%d): one from node 0 and one from a second seed-chosen source, "
        "then a dispatch helper combine_%d selects how to fold the target's two distances "
        "(sum, max, or min by a seed-chosen mode), returning -1 if either side is "
        "unreachable. All values are node indices or hop counts bounded by %d, and the "
        "only addition (sum mode) is bounded by 2*%d, so per SEI CERT INT30-C/INT32-C no "
        "overflow can occur and indexing stays in bounds per ISO C11 6.5.6. Distinct seeds "
        "vary target, source, and mode, giving distinct results so the testbench "
        "discriminates against constant stubs." % (idx, n, idx, idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): on a fixed %d-node undirected graph run "
        "breadth-first search from node 0 and from a second source (seed/%d mod %d), then "
        "for the target node (seed mod %d) combine the two hop distances by a mode "
        "(seed mod 3: 0=sum, 1=max, 2=min), returning -1 if either distance is "
        "unreachable." % (fn, n, n, n, n)
    )
    return _quad(idx, instruction, reasoning, code, _testbench(fn, seeds, exps))
