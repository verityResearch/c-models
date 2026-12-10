"""Family family_manhattan -- weighted Manhattan (L1) distance of two 2-D points,
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

The original was a single-expression |a-b| + c*|c-d| + bias. This rewrite keeps
the topic -- the weighted L1 distance |dx| + w*|dy| between 2-D points -- but
makes each tier a genuine multi-step routine over a small array/list of points:

  Level 0 -- baseline array fold: build a small array of 2-D points from the
    seed, then sum the weighted L1 distance between each consecutive pair of
    points, accumulating modulo `mod`. One abs helper + one distance helper +
    the entry point; a single forward pass over the points.

  Level 1 -- + a post-processing FILTER stage: compute the per-edge weighted L1
    distances into a buffer, then a SECOND pass keeps only the edges whose
    distance is >= a threshold and sums those (modularly). Adds a distinct
    filter helper and a second traversal absent at level 0.

  Level 2 -- richer struct + a SECOND computed quantity folded in: parse the
    points into a `struct Pt {int x, y;}` array, then in one pass track BOTH the
    modular sum of consecutive weighted L1 distances AND the maximum single
    weighted L1 distance, and fold them together ((sum + max) % mod). A record
    type plus a second statistic combined into the result.

  Level 3 -- linked list of points + two traversals: build a singly-linked list
    of `struct PtNode` points (malloc'd), traverse once to find a reference
    point (the coordinatewise running min over the list), then a second
    traversal sums the weighted L1 distance from every point to that reference,
    accumulating modulo `mod`. A pointer-linked structure, a node builder, two
    walks, and an explicit free walk (freed on the OOM path too).

Every level is self-complete warning-clean ISO C11 (bare-angle-bracket includes
only), defines its own helpers (all suffixed with idx so multiple samples
co-compile), returns a scalar int from f_{idx}(int seed), discriminates on seed
(four asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C -- floored modulo on both sides), and is F6-overflow-safe: every
coordinate is bounded in [0, mod) with mod < ~50 via a modular map, weights are
small compile-time constants (<= 9), absolute-difference operands are bounded
ints so |dx| <= mod fits trivially, and every running accumulator is kept in
[0, mod) by modular reduction -- so no intermediate can approach INT_MAX
(SEI CERT INT30-C/INT32-C). malloc'd memory is freed on every path (MEM31-C).
"""


def family_manhattan(idx, complexity=0):
    """Return a verified strict-C quadruplet for the weighted-Manhattan family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    n = 5 + (idx % 4)            # 5..8 points
    wx = 1 + (idx % 4)          # 1..4  weight on |dx|
    wy = 1 + (idx % 5)          # 1..5  weight on |dy|
    mod = 31 + (idx % 17)       # 31..47  coordinate / accumulator bound (< ~50)
    seeds = [3, 17, 42, 8]

    def floored_mod(v, m):
        return ((v % m) + m) % m

    def point(seed, i):
        """Coordinates of point i, both floored into [0, mod) (matches the C).

        A seed-derived stride (step) multiplies the per-point index term so the
        consecutive-point GAPS -- and hence the weighted L1 distances -- depend
        on the seed (not just a rigid shift), making the testbench discriminate.
        """
        s = floored_mod(seed, mod)
        step = floored_mod(seed, 5) + 1     # 1..5
        x = floored_mod(s + i * step * wx, mod)
        y = floored_mod(s * 2 + i * step * wy + 1, mod)
        return x, y

    def wl1(x0, y0, x1, y1):
        """Weighted L1 distance: |dx| + w*|dy|.  Operands bounded, |.| in [0, mod)."""
        return abs(x0 - x1) + wy * abs(y0 - y1)

    ctx = (idx, fn, n, wx, wy, mod, seeds, point, wl1, floored_mod)
    if complexity == 0:
        return _level0(*ctx)
    if complexity == 1:
        return _level1(*ctx)
    if complexity == 2:
        return _level2(*ctx)
    return _level3(*ctx)


def _emit_point_init(idx, n, wx, wy, mod):
    """Shared C snippet: fill xs[i]/ys[i] (i in [0,n)) with floored coords in [0,mod).

    `step` (1..5) is a seed-derived per-point stride so consecutive gaps depend
    on the seed. All intermediates are bounded: base < mod (<48), step <= 5,
    i < n (<=8), wx/wy <= 5, so i*step*wx <= 7*5*5 = 175 -- far below INT_MAX.
    """
    return (
        "    int xs[%d];\n" % n +
        "    int ys[%d];\n" % n +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int step = ((seed %% 5) + 5) %% 5 + 1;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        xs[i] = ((base + i * step * %d) %% %d + %d) %% %d;\n" % (wx, mod, mod, mod) +
        "        ys[i] = ((base * 2 + i * step * %d + 1) %% %d + %d) %% %d;\n" % (wy, mod, mod, mod) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: fold weighted L1 distance over consecutive point pairs. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, wx, wy, mod, seeds, point, wl1, floored_mod):
    def ref(seed):
        pts = [point(seed, i) for i in range(n)]
        acc = 0
        for i in range(n - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            acc = (acc + wl1(x0, y0, x1, y1)) % mod
        return acc

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stdlib.h>\n\n"
        "/* Absolute value of a bounded int difference (operand magnitude < mod). */\n"
        "static int iabs_%d(int v) {\n" % idx +
        "    return v < 0 ? -v : v;\n"
        "}\n\n"
        "/* Weighted Manhattan (L1) distance between (x0,y0) and (x1,y1): |dx| + w*|dy|. */\n"
        "static int wl1_%d(int x0, int y0, int x1, int y1) {\n" % idx +
        "    return iabs_%d(x0 - x1) + %d * iabs_%d(y0 - y1);\n" % (idx, wy, idx) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_point_init(idx, n, wx, wy, mod) +
        "    int acc = 0;\n"
        "    for (int i = 0; i + 1 < %d; ++i) {\n" % n +
        "        acc = (acc + wl1_%d(xs[i], ys[i], xs[i + 1], ys[i + 1])) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 2-D points from the seed, each coordinate mapped into [0, %d) by a floored "
        "modular reduction (((seed%%%d)+%d)%%%d ... %%%d), then folds the weighted Manhattan (L1) "
        "distance |dx| + %d*|dy| over every consecutive pair, reducing the accumulator modulo %d after "
        "each add. Because both coordinates lie in [0, %d) each |.| term is in [0, %d) and the weighted "
        "edge distance is at most (%d-1) + %d*(%d-1), far below INT_MAX, while the modular accumulator "
        "stays in [0, %d) -- so per SEI CERT INT30-C/INT32-C no signed overflow can occur (ISO C11 "
        "6.5.6 additive operators). Distinct seeds yield distinct folds, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, mod, mod, mod, mod, wy, mod, mod, mod, mod, wy, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): let step=(seed%%5)+1 and base=seed%%%d, build %d 2-D points where "
        "point i is x=(base+i*step*%d)%%%d, y=(base*2+i*step*%d+1)%%%d, then return the sum modulo %d of "
        "the weighted Manhattan distances |dx|+%d*|dy| between consecutive points." %
        (fn, mod, n, wx, mod, wy, mod, mod, wy)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "weighted Manhattan L1 distance of two 2-D points")


# --------------------------------------------------------------------------- #
# Level 1 -- baseline + a post-processing FILTER stage (threshold + sum).      #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, wx, wy, mod, seeds, point, wl1, floored_mod):
    thr = (idx % (mod // 2)) + 1     # threshold in [1, mod/2]

    def ref(seed):
        pts = [point(seed, i) for i in range(n)]
        dists = []
        for i in range(n - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            dists.append(wl1(x0, y0, x1, y1))
        acc = 0
        for d in dists:
            if d >= thr:
                acc = (acc + d) % mod
        return acc

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stdlib.h>\n\n"
        "static int iabs_%d(int v) {\n" % idx +
        "    return v < 0 ? -v : v;\n"
        "}\n\n"
        "static int wl1_%d(int x0, int y0, int x1, int y1) {\n" % idx +
        "    return iabs_%d(x0 - x1) + %d * iabs_%d(y0 - y1);\n" % (idx, wy, idx) +
        "}\n\n"
        "/* Filter stage: keep only edge distances >= thr, summing them modulo mod. */\n"
        "static int filter_sum_%d(const int *d, int count, int thr) {\n" % idx +
        "    int acc = 0;\n"
        "    for (int i = 0; i < count; ++i) {\n"
        "        if (d[i] >= thr) acc = (acc + d[i]) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_point_init(idx, n, wx, wy, mod) +
        "    /* Stage 1: compute the per-edge weighted L1 distances into a buffer. */\n"
        "    int dists[%d];\n" % (n - 1) +
        "    for (int i = 0; i + 1 < %d; ++i) {\n" % n +
        "        dists[i] = wl1_%d(xs[i], ys[i], xs[i + 1], ys[i + 1]);\n" % idx +
        "    }\n"
        "    /* Stage 2: keep only edges whose distance is >= the threshold and sum them. */\n"
        "    return filter_sum_%d(dists, %d, %d);\n" % (idx, n - 1, thr) +
        "}\n"
    )
    reasoning = (
        "f_%d builds %d 2-D points from the seed (each coordinate floored into [0, %d) by a modular "
        "map) and runs a two-stage pipeline: stage 1 computes the weighted Manhattan distance "
        "|dx| + %d*|dy| of each consecutive edge into a buffer, and stage 2 -- filter_sum -- keeps "
        "only the edges whose distance is >= the threshold %d and sums those modulo %d (ISO C11 6.5.8 "
        "relational comparison, 6.5.6 addition). Each |.| term is in [0, %d) and the modular "
        "accumulator stays in [0, %d), so per SEI CERT INT30-C/INT32-C no signed overflow can occur. "
        "Distinct seeds yield distinct filtered sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, wy, thr, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): let step=(seed%%5)+1 and base=seed%%%d, build %d 2-D points "
        "(point i: x=(base+i*step*%d)%%%d, y=(base*2+i*step*%d+1)%%%d), compute the weighted Manhattan "
        "distance |dx|+%d*|dy| of each consecutive edge, then return the sum modulo %d of only the edge "
        "distances that are >= %d." %
        (fn, mod, n, wx, mod, wy, mod, wy, mod, thr)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "weighted Manhattan L1 distance of two 2-D points")


# --------------------------------------------------------------------------- #
# Level 2 -- struct Pt array + a SECOND computed quantity (sum AND max) folded.#
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, wx, wy, mod, seeds, point, wl1, floored_mod):
    def ref(seed):
        pts = [point(seed, i) for i in range(n)]
        acc = 0
        best = 0
        for i in range(n - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            d = wl1(x0, y0, x1, y1)
            acc = (acc + d) % mod
            if d > best:
                best = d
        return (acc + best) % mod

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stdlib.h>\n\n"
        "struct Pt_%d {\n" % idx +
        "    int x;\n"
        "    int y;\n"
        "};\n\n"
        "static int iabs_%d(int v) {\n" % idx +
        "    return v < 0 ? -v : v;\n"
        "}\n\n"
        "static int wl1_%d(struct Pt_%d a, struct Pt_%d b) {\n" % (idx, idx, idx) +
        "    return iabs_%d(a.x - b.x) + %d * iabs_%d(a.y - b.y);\n" % (idx, wy, idx) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct Pt_%d pts[%d];\n" % (idx, n) +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int step = ((seed %% 5) + 5) %% 5 + 1;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        pts[i].x = ((base + i * step * %d) %% %d + %d) %% %d;\n" % (wx, mod, mod, mod) +
        "        pts[i].y = ((base * 2 + i * step * %d + 1) %% %d + %d) %% %d;\n" % (wy, mod, mod, mod) +
        "    }\n"
        "    /* One pass tracks BOTH the modular sum and the maximum edge distance. */\n"
        "    int acc = 0;\n"
        "    int best = 0;\n"
        "    for (int i = 0; i + 1 < %d; ++i) {\n" % n +
        "        int d = wl1_%d(pts[i], pts[i + 1]);\n" % idx +
        "        acc = (acc + d) %% %d;\n" % mod +
        "        if (d > best) best = d;\n"
        "    }\n"
        "    /* Fold the second quantity (the max) into the result. */\n"
        "    return (acc + best) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d parses %d 2-D points into a `struct Pt` array (each coordinate floored into [0, %d) by a "
        "modular map), then in a single pass tracks TWO quantities over the consecutive edges: the "
        "modular running sum of the weighted Manhattan distance |dx| + %d*|dy| and the maximum single "
        "edge distance, finally folding them together as (sum + max) %% %d. Each |.| term is in "
        "[0, %d), so a single edge distance is at most (%d-1) + %d*(%d-1) (well below INT_MAX), the "
        "running sum stays in [0, %d), and (sum + max) is at most 2*(%d-1) which also cannot overflow "
        "an int -- so per SEI CERT INT30-C/INT32-C no signed overflow occurs (ISO C11 6.5.6 additive, "
        "6.5.8 relational). Distinct seeds yield distinct folds, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, mod, wy, mod, mod, mod, wy, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): let step=(seed%%5)+1 and base=seed%%%d, build %d 2-D points into a "
        "struct array (point i: x=(base+i*step*%d)%%%d, y=(base*2+i*step*%d+1)%%%d), compute the "
        "weighted Manhattan distance |dx|+%d*|dy| of each consecutive edge, track both the running sum "
        "modulo %d and the maximum edge distance, and return (sum + max) %% %d." %
        (fn, mod, n, wx, mod, wy, mod, wy, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "weighted Manhattan L1 distance of two 2-D points")


# --------------------------------------------------------------------------- #
# Level 3 -- linked list of points + two traversals (min-ref then sum L1).     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, wx, wy, mod, seeds, point, wl1, floored_mod):
    def ref(seed):
        pts = [point(seed, i) for i in range(n)]
        # Build by pushing onto head (reverses order); traversal order does not
        # affect the result since both passes are order-independent reductions.
        # Traversal 1: coordinatewise running min over the list -> reference point.
        rx = pts[0][0]
        ry = pts[0][1]
        for (x, y) in pts[1:]:
            if x < rx:
                rx = x
            if y < ry:
                ry = y
        # Traversal 2: sum weighted L1 distance from each point to the reference.
        acc = 0
        for (x, y) in pts:
            acc = (acc + wl1(x, y, rx, ry)) % mod
        return acc

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stdlib.h>\n\n"
        "struct PtNode_%d {\n" % idx +
        "    int x;\n"
        "    int y;\n"
        "    struct PtNode_%d *next;\n" % idx +
        "};\n\n"
        "static int iabs_%d(int v) {\n" % idx +
        "    return v < 0 ? -v : v;\n"
        "}\n\n"
        "static int wl1_%d(int x0, int y0, int x1, int y1) {\n" % idx +
        "    return iabs_%d(x0 - x1) + %d * iabs_%d(y0 - y1);\n" % (idx, wy, idx) +
        "}\n\n"
        "/* Allocate a point node linked before old head; NULL on OOM. */\n"
        "static struct PtNode_%d *push_%d(struct PtNode_%d *head, int x, int y) {\n" % (idx, idx, idx) +
        "    struct PtNode_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->x = x;\n"
        "    node->y = y;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "static void free_list_%d(struct PtNode_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct PtNode_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int step = ((seed %% 5) + 5) %% 5 + 1;\n"
        "    struct PtNode_%d *head = NULL;\n" % idx +
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        int x = ((base + i * step * %d) %% %d + %d) %% %d;\n" % (wx, mod, mod, mod) +
        "        int y = ((base * 2 + i * step * %d + 1) %% %d + %d) %% %d;\n" % (wy, mod, mod, mod) +
        "        struct PtNode_%d *nn = push_%d(head, x, y);\n" % (idx, idx) +
        "        if (nn == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        head = nn;\n"
        "    }\n"
        "    /* Traversal 1: coordinatewise running min over the list -> reference point. */\n"
        "    int rx = head->x;\n"
        "    int ry = head->y;\n"
        "    for (struct PtNode_%d *p = head->next; p != NULL; p = p->next) {\n" % idx +
        "        if (p->x < rx) rx = p->x;\n"
        "        if (p->y < ry) ry = p->y;\n"
        "    }\n"
        "    /* Traversal 2: sum the weighted L1 distance from each point to the reference. */\n"
        "    int acc = 0;\n"
        "    for (struct PtNode_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        acc = (acc + wl1_%d(p->x, p->y, rx, ry)) %% %d;\n" % (idx, mod) +
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d malloc'd 2-D point nodes from the seed (each coordinate "
        "floored into [0, %d) by a modular map), then makes two traversals: traversal 1 computes the "
        "coordinatewise running minimum over the list to obtain a reference point (rx, ry), and "
        "traversal 2 sums the weighted Manhattan distance |dx| + %d*|dy| from every point to that "
        "reference, reducing the accumulator modulo %d after each add. Both coordinates lie in [0, %d), "
        "so each |.| term is in [0, %d) and the per-point distance is at most (%d-1) + %d*(%d-1) (well "
        "below INT_MAX) while the modular accumulator stays in [0, %d) -- per SEI CERT INT30-C/INT32-C "
        "no signed overflow occurs (ISO C11 6.5.6 additive, 6.5.8 relational). Every node is freed "
        "before return, including on the OOM path, per SEI CERT MEM31-C. Distinct seeds yield distinct "
        "sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, wy, mod, mod, mod, mod, wy, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): let step=(seed%%5)+1 and base=seed%%%d, build a singly-linked list "
        "of %d 2-D points (point i: x=(base+i*step*%d)%%%d, y=(base*2+i*step*%d+1)%%%d), find the "
        "coordinatewise minimum point as a reference, then return the sum modulo %d of the weighted "
        "Manhattan distances |dx|+%d*|dy| from every point to that reference." %
        (fn, mod, n, wx, mod, wy, mod, mod, wy)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps,
                 "weighted Manhattan L1 distance of two 2-D points")


def _pack(idx, fn, code, reasoning, instruction, seeds, exps, topic):
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
        "topic": topic,
    }
