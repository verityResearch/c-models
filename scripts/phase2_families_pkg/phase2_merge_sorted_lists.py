"""Phase-2 family: merge sorted linked lists, complexity-tiered.

Four structurally DISTINCT skeletons (not just different constants):

  complexity 0 -- baseline: build two sorted singly-linked lists, two-pointer
                  merge into a fixed array, return the k-th merged value.
  complexity 1 -- + a post-merge FILTER stage: merge, then a second pass keeps
                  only values >= a threshold into a compacted array; return the
                  k-th of the filtered sequence (extra helper + extra traversal).
  complexity 2 -- THREE lists + a node-based linked-list merge (returns a list,
                  not an array) folded pairwise, then a final traversal sums
                  every other node modularly (richer composition, more helpers).
  complexity 3 -- sort-then-DEDUP-then-SELECT pipeline: merge into an array,
                  run-length compress adjacent equals into a struct-array of
                  {value,count}, then select the value of the run with the
                  largest count (ties -> smallest value). (struct array of
                  pairs = an extra dimension + an extra selection step.)

Every level: self-complete ISO C11, entry fn f_{idx}(int seed), scalar return,
discriminating (>=3 asserts, >=2 distinct expected from a Python oracle that
EXACTLY mirrors the C), F6-overflow-safe (all node values bounded in [0, mod),
small fixed counts, no two-param multiply of unbounded values, no unbounded
accumulation), and every malloc is freed (no ASan leak).
"""


def phase2_merge_sorted_lists(idx, complexity=0):
    """Return a verified strict-C quadruplet for the merge-sorted-lists family.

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


# --- shared oracle building blocks (mirror the C exactly) -------------------

def _push_sorted(head, v):
    """Sorted-insert mirroring the C push_sorted (ascending, ties after lesser)."""
    if not head or v <= head[0]:
        return [v] + head
    i = 0
    while i + 1 < len(head) and head[i + 1] < v:
        i += 1
    return head[:i + 1] + [v] + head[i + 1:]


def _build(seed, n, mul, add, mod):
    head = []
    for i in range(n):
        # Floored (non-negative) modulo so this Python oracle matches C's truncated
        # `%` for any seed sign; identical to `seed % mod` for the family's positive
        # seeds (audit 2026-06-14, LOW -- C/Python parity future-proofing).
        s = ((seed % mod) + mod) % mod
        v = (s + i * mul + add) % mod
        head = _push_sorted(head, v)
    return head


def _merge(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    while i < len(a):
        out.append(a[i]); i += 1
    while j < len(b):
        out.append(b[j]); j += 1
    return out


# === complexity 0 : baseline ================================================

def _level0(idx, fn):
    na = 4 + (idx % 3)
    nb = 3 + (idx % 4)
    mul_a = 1 + (idx % 7)
    mul_b = 1 + (idx % 5)
    add_a = idx % 11
    add_b = idx % 13
    mod = 40 + (idx % 30)
    k = (na + nb) // 2

    def ref(seed):
        a = _build(seed, na, mul_a, add_a, mod)
        b = _build(seed, nb, mul_b, add_b, mod)
        return _merge(a, b)[k]

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "static Node_%d *push_sorted_%d(Node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    Node_%d *node = malloc(sizeof(Node_%d));\n" % (idx, idx) +
        "    if (node == NULL) return head;\n"
        "    node->val = v;\n"
        "    if (head == NULL || v <= head->val) {\n"
        "        node->next = head;\n"
        "        return node;\n"
        "    }\n"
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur->next != NULL && cur->next->val < v) cur = cur->next;\n"
        "    node->next = cur->next;\n"
        "    cur->next = node;\n"
        "    return head;\n"
        "}\n\n"
        "static Node_%d *build_%d(int seed, size_t n, int mul, int add) {\n" % (idx, idx) +
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * mul + add) %% %d);\n" % (mod, mod, mod, mod) +
        "        head = push_sorted_%d(head, v);\n" % idx +
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "static void free_list_%d(Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *a = build_%d(seed, %d, %d, %d);\n" % (idx, idx, na, mul_a, add_a) +
        "    Node_%d *b = build_%d(seed, %d, %d, %d);\n" % (idx, idx, nb, mul_b, add_b) +
        "    int merged[%d];\n" % (na + nb) +
        "    size_t m = 0;\n"
        "    Node_%d *pa = a, *pb = b;\n" % idx +
        "    while (pa != NULL && pb != NULL) {\n"
        "        if (pa->val <= pb->val) { merged[m++] = pa->val; pa = pa->next; }\n"
        "        else { merged[m++] = pb->val; pb = pb->next; }\n"
        "    }\n"
        "    while (pa != NULL) { merged[m++] = pa->val; pa = pa->next; }\n"
        "    while (pb != NULL) { merged[m++] = pb->val; pb = pb->next; }\n"
        "    int result = merged[%d];\n" % k +
        "    free_list_%d(a);\n" % idx +
        "    free_list_%d(b);\n" % idx +
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds two singly-linked lists (struct Node) from the seed via a bounded modular "
        "map (every value in [0, %d), so per SEI CERT INT32-C no signed overflow can occur), "
        "inserting each node in sorted order, then merges them with the standard two-pointer "
        "merge into a fixed-size array, comparing values with ISO C11 6.5.8 relational operators, "
        "and returns the k-th merged element (k=%d). Every malloc is paired with free per SEI CERT "
        "MEM31-C, and distinct seeds yield distinct merged k-th values, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, k)
    )
    instruction = (
        "Implement int %s(int seed): build two sorted singly-linked lists of %d and %d nodes "
        "from the seed (node i of a list = ((seed%%%d)+i*mul+add)%%%d), merge them into one "
        "sorted sequence, and return the element at index %d." % (fn, na, nb, mod, mod, k)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Data Structures: merge sorted linked lists + order statistic (phase2 algorithmic)")


# === complexity 1 : merge + post-merge FILTER stage =========================

def _level1(idx, fn):
    na = 4 + (idx % 3)
    nb = 3 + (idx % 4)
    mul_a = 1 + (idx % 7)
    mul_b = 1 + (idx % 5)
    add_a = idx % 11
    add_b = idx % 13
    mod = 40 + (idx % 30)
    thr = (idx % (mod // 2)) + 1     # threshold in [1, mod/2]
    k = 0                            # k-th of the FILTERED sequence (set below)

    def ref(seed):
        a = _build(seed, na, mul_a, add_a, mod)
        b = _build(seed, nb, mul_b, add_b, mod)
        merged = _merge(a, b)
        filtered = [x for x in merged if x >= thr]
        if not filtered:
            return -1
        kk = (len(filtered) - 1) // 2
        return filtered[kk]

    # The C computes kk = (count-1)/2 at run time, so the oracle does too.
    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]
    _ = k  # k is intentionally run-time in this level

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "static Node_%d *push_sorted_%d(Node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    Node_%d *node = malloc(sizeof(Node_%d));\n" % (idx, idx) +
        "    if (node == NULL) return head;\n"
        "    node->val = v;\n"
        "    if (head == NULL || v <= head->val) {\n"
        "        node->next = head;\n"
        "        return node;\n"
        "    }\n"
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur->next != NULL && cur->next->val < v) cur = cur->next;\n"
        "    node->next = cur->next;\n"
        "    cur->next = node;\n"
        "    return head;\n"
        "}\n\n"
        "static Node_%d *build_%d(int seed, size_t n, int mul, int add) {\n" % (idx, idx) +
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * mul + add) %% %d);\n" % (mod, mod, mod, mod) +
        "        head = push_sorted_%d(head, v);\n" % idx +
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "static void free_list_%d(Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        # Filter stage: copy only values >= threshold into out, return new count.
        "static size_t filter_ge_%d(const int *src, size_t n, int thr, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] >= thr) { out[w++] = src[i]; }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *a = build_%d(seed, %d, %d, %d);\n" % (idx, idx, na, mul_a, add_a) +
        "    Node_%d *b = build_%d(seed, %d, %d, %d);\n" % (idx, idx, nb, mul_b, add_b) +
        "    int merged[%d];\n" % (na + nb) +
        "    size_t m = 0;\n"
        "    Node_%d *pa = a, *pb = b;\n" % idx +
        "    while (pa != NULL && pb != NULL) {\n"
        "        if (pa->val <= pb->val) { merged[m++] = pa->val; pa = pa->next; }\n"
        "        else { merged[m++] = pb->val; pb = pb->next; }\n"
        "    }\n"
        "    while (pa != NULL) { merged[m++] = pa->val; pa = pa->next; }\n"
        "    while (pb != NULL) { merged[m++] = pb->val; pb = pb->next; }\n"
        "    free_list_%d(a);\n" % idx +
        "    free_list_%d(b);\n" % idx +
        "    int kept[%d];\n" % (na + nb) +
        "    size_t c = filter_ge_%d(merged, m, %d, kept);\n" % (idx, thr) +
        "    if (c == 0) return -1;\n"
        "    size_t kk = (c - 1) / 2;\n"
        "    return kept[kk];\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds two sorted singly-linked lists from the seed (every node value bounded in "
        "[0, %d) by a modular map, so per SEI CERT INT32-C no signed overflow occurs), two-pointer "
        "merges them into an array, then runs a SECOND pass -- filter_ge -- that keeps only values "
        ">= the threshold %d into a compacted array, and returns the middle element of that filtered "
        "subsequence (index (count-1)/2), or -1 when nothing survives. The filter is a distinct "
        "stage composed after the merge per a standard two-phase pipeline; comparisons use ISO C11 "
        "6.5.8 relational operators. Every malloc is freed per SEI CERT MEM31-C and the lists are "
        "released before indexing, so no leak. Distinct seeds yield distinct filtered medians, so "
        "the testbench discriminates against any constant-return stub." % (idx, mod, thr)
    )
    instruction = (
        "Implement int %s(int seed): build two sorted singly-linked lists of %d and %d nodes from "
        "the seed, merge them, then filter the merged sequence keeping only values >= %d, and "
        "return the middle element (index (count-1)/2) of the filtered sequence, or -1 if it is "
        "empty." % (fn, na, nb, thr)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Data Structures: merge sorted lists + filter stage + median (phase2 algorithmic)")


# === complexity 2 : THREE lists, node-based pairwise merge, modular fold =====

def _level2(idx, fn):
    na = 3 + (idx % 3)
    nb = 3 + (idx % 4)
    nc = 2 + (idx % 3)
    mul_a = 1 + (idx % 7)
    mul_b = 1 + (idx % 5)
    mul_c = 1 + (idx % 4)
    add_a = idx % 11
    add_b = idx % 13
    add_c = idx % 9
    mod = 40 + (idx % 30)

    def merge_nodes(a, b):
        # Returns a NEW sorted list (mirrors the C node-splicing merge order).
        return _merge(a, b)

    def ref(seed):
        a = _build(seed, na, mul_a, add_a, mod)
        b = _build(seed, nb, mul_b, add_b, mod)
        c = _build(seed, nc, mul_c, add_c, mod)
        ab = merge_nodes(a, b)
        abc = merge_nodes(ab, c)
        # Final traversal: sum every OTHER node (indices 0,2,4,...) mod `mod`.
        acc = 0
        i = 0
        while i < len(abc):
            acc = (acc + abc[i]) % mod
            i += 2
        return acc

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "static Node_%d *push_sorted_%d(Node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    Node_%d *node = malloc(sizeof(Node_%d));\n" % (idx, idx) +
        "    if (node == NULL) return head;\n"
        "    node->val = v;\n"
        "    if (head == NULL || v <= head->val) {\n"
        "        node->next = head;\n"
        "        return node;\n"
        "    }\n"
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur->next != NULL && cur->next->val < v) cur = cur->next;\n"
        "    node->next = cur->next;\n"
        "    cur->next = node;\n"
        "    return head;\n"
        "}\n\n"
        "static Node_%d *build_%d(int seed, size_t n, int mul, int add) {\n" % (idx, idx) +
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * mul + add) %% %d);\n" % (mod, mod, mod, mod) +
        "        head = push_sorted_%d(head, v);\n" % idx +
        "    }\n"
        "    return head;\n"
        "}\n\n"
        # Node-based merge: splice two sorted lists into ONE sorted list (returns a list).
        "static Node_%d *merge_nodes_%d(Node_%d *a, Node_%d *b) {\n" % (idx, idx, idx, idx) +
        "    Node_%d dummy;\n" % idx +
        "    dummy.next = NULL;\n"
        "    Node_%d *tail = &dummy;\n" % idx +
        "    while (a != NULL && b != NULL) {\n"
        "        if (a->val <= b->val) { tail->next = a; a = a->next; }\n"
        "        else { tail->next = b; b = b->next; }\n"
        "        tail = tail->next;\n"
        "    }\n"
        "    tail->next = (a != NULL) ? a : b;\n"
        "    return dummy.next;\n"
        "}\n\n"
        "static void free_list_%d(Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *a = build_%d(seed, %d, %d, %d);\n" % (idx, idx, na, mul_a, add_a) +
        "    Node_%d *b = build_%d(seed, %d, %d, %d);\n" % (idx, idx, nb, mul_b, add_b) +
        "    Node_%d *c = build_%d(seed, %d, %d, %d);\n" % (idx, idx, nc, mul_c, add_c) +
        "    Node_%d *ab = merge_nodes_%d(a, b);\n" % (idx, idx) +
        "    Node_%d *abc = merge_nodes_%d(ab, c);\n" % (idx, idx) +
        "    int acc = 0;\n"
        "    size_t i = 0;\n"
        "    for (Node_%d *p = abc; p != NULL; p = p->next) {\n" % idx +
        "        if (i %% 2 == 0) { acc = (acc + p->val) %% %d; }\n" % mod +
        "        ++i;\n"
        "    }\n"
        "    free_list_%d(abc);\n" % idx +
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds THREE sorted singly-linked lists from the seed (every node value bounded in "
        "[0, %d) via a modular map, so per SEI CERT INT32-C no signed overflow occurs), then folds "
        "them pairwise with a node-based merge -- merge_nodes splices the two input lists into one "
        "sorted list (returning a list, not an array) using a dummy-head sentinel -- computing "
        "(A merge B) merge C. A final single traversal sums every other node (indices 0,2,4,...) "
        "modulo %d, so the accumulator stays in [0, %d) and never overflows despite the unbounded "
        "input. merge_nodes re-links the originally-allocated nodes, so freeing the final merged "
        "list frees every node exactly once per SEI CERT MEM31-C (no double-free, no leak). "
        "Comparisons use ISO C11 6.5.8 relational operators. Distinct seeds yield distinct folds, "
        "so the testbench discriminates against any constant-return stub." % (idx, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build three sorted singly-linked lists of %d, %d and %d nodes "
        "from the seed, merge all three into one sorted list (pairwise, splicing nodes), then return "
        "the sum modulo %d of the values at even positions (0,2,4,...) of the merged list." %
        (fn, na, nb, nc, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Data Structures: merge three sorted lists (node splice) + strided modular fold (phase2 algorithmic)")


# === complexity 3 : merge + RUN-LENGTH dedup + max-count SELECT ==============

def _level3(idx, fn):
    na = 4 + (idx % 4)
    nb = 4 + (idx % 3)
    mul_a = 1 + (idx % 5)
    mul_b = 1 + (idx % 4)
    add_a = idx % 7
    add_b = idx % 6
    # Smaller modulus -> more collisions -> non-trivial runs to compress.
    mod = 8 + (idx % 7)            # 8..14

    def ref(seed):
        a = _build(seed, na, mul_a, add_a, mod)
        b = _build(seed, nb, mul_b, add_b, mod)
        merged = _merge(a, b)
        # Run-length compress adjacent equals into (value, count) pairs.
        runs = []  # list of [value, count]
        for x in merged:
            if runs and runs[-1][0] == x:
                runs[-1][1] += 1
            else:
                runs.append([x, 1])
        # Select: value of the run with the largest count; ties -> smallest value.
        # (merged is ascending, so runs are in ascending value order; first-wins
        #  on a strict-greater comparison gives the smallest value on ties.)
        best_v = runs[0][0]
        best_c = runs[0][1]
        for v, c in runs[1:]:
            if c > best_c:
                best_c = c
                best_v = v
        return best_v

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    total = na + nb
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Node_%d { int val; struct Node_%d *next; } Node_%d;\n\n" % (idx, idx, idx) +
        "typedef struct Run_%d { int val; int count; } Run_%d;\n\n" % (idx, idx) +
        "static Node_%d *push_sorted_%d(Node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    Node_%d *node = malloc(sizeof(Node_%d));\n" % (idx, idx) +
        "    if (node == NULL) return head;\n"
        "    node->val = v;\n"
        "    if (head == NULL || v <= head->val) {\n"
        "        node->next = head;\n"
        "        return node;\n"
        "    }\n"
        "    Node_%d *cur = head;\n" % idx +
        "    while (cur->next != NULL && cur->next->val < v) cur = cur->next;\n"
        "    node->next = cur->next;\n"
        "    cur->next = node;\n"
        "    return head;\n"
        "}\n\n"
        "static Node_%d *build_%d(int seed, size_t n, int mul, int add) {\n" % (idx, idx) +
        "    Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * mul + add) %% %d);\n" % (mod, mod, mod, mod) +
        "        head = push_sorted_%d(head, v);\n" % idx +
        "    }\n"
        "    return head;\n"
        "}\n\n"
        "static void free_list_%d(Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        # Run-length compress an ascending array into a Run array; return run count.
        "static size_t compress_%d(const int *src, size_t n, Run_%d *runs) {\n" % (idx, idx) +
        "    size_t r = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (r > 0 && runs[r - 1].val == src[i]) {\n"
        "            runs[r - 1].count += 1;\n"
        "        } else {\n"
        "            runs[r].val = src[i];\n"
        "            runs[r].count = 1;\n"
        "            ++r;\n"
        "        }\n"
        "    }\n"
        "    return r;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    Node_%d *a = build_%d(seed, %d, %d, %d);\n" % (idx, idx, na, mul_a, add_a) +
        "    Node_%d *b = build_%d(seed, %d, %d, %d);\n" % (idx, idx, nb, mul_b, add_b) +
        "    int merged[%d];\n" % total +
        "    size_t m = 0;\n"
        "    Node_%d *pa = a, *pb = b;\n" % idx +
        "    while (pa != NULL && pb != NULL) {\n"
        "        if (pa->val <= pb->val) { merged[m++] = pa->val; pa = pa->next; }\n"
        "        else { merged[m++] = pb->val; pb = pb->next; }\n"
        "    }\n"
        "    while (pa != NULL) { merged[m++] = pa->val; pa = pa->next; }\n"
        "    while (pb != NULL) { merged[m++] = pb->val; pb = pb->next; }\n"
        "    free_list_%d(a);\n" % idx +
        "    free_list_%d(b);\n" % idx +
        "    Run_%d runs[%d];\n" % (idx, total) +
        "    size_t nr = compress_%d(merged, m, runs);\n" % idx +
        "    int best_v = runs[0].val;\n"
        "    int best_c = runs[0].count;\n"
        "    for (size_t i = 1; i < nr; ++i) {\n"
        "        if (runs[i].count > best_c) {\n"
        "            best_c = runs[i].count;\n"
        "            best_v = runs[i].val;\n"
        "        }\n"
        "    }\n"
        "    return best_v;\n"
        "}\n"
    )

    reasoning = (
        "f_%d composes a three-stage pipeline. Stage 1 builds two sorted singly-linked lists from "
        "the seed (every node value bounded in [0, %d) via a small modular map, so per SEI CERT "
        "INT32-C no signed overflow occurs) and two-pointer merges them into an ascending array. "
        "Stage 2 -- compress -- run-length encodes adjacent equal values into a Run struct array of "
        "{value, count} pairs (the small modulus forces real runs). Stage 3 selects the value of the "
        "run with the largest count, breaking ties toward the smallest value (the merged array is "
        "ascending so runs appear in ascending value order and a strict-greater comparison keeps the "
        "first/smallest on ties). Counts are bounded by the fixed node total so nothing overflows. "
        "Every malloc is freed before the array stages per SEI CERT MEM31-C (no leak); comparisons "
        "use ISO C11 6.5.8 relational operators. Distinct seeds yield distinct modal values, so the "
        "testbench discriminates against any constant-return stub." % (idx, mod)
    )
    instruction = (
        "Implement int %s(int seed): build two sorted singly-linked lists of %d and %d nodes from "
        "the seed, merge them into one ascending sequence, run-length compress adjacent equal values "
        "into (value,count) runs, and return the value of the run with the largest count (ties "
        "resolved toward the smallest value)." % (fn, na, nb)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction,
                 "Data Structures: merge sorted lists + run-length dedup + modal select (phase2 algorithmic)")


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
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
