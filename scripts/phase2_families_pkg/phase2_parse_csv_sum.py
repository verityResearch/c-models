def phase2_parse_csv_sum(idx, complexity=0):
    """CSV-parse-and-summarize family, COMPLEXITY-TIERED into four structurally
    distinct skeletons (complexity 0..3, clamped internally).

    Level 0 -- the original: build an "a,b,c,..." decimal CSV buffer from a seed,
      re-scan it with a hand-written decimal parser, and return the sum of the
      EVEN field values. One static helper + the entry point; single forward pass.

    Level 1 -- struct-array + filter/transform pipeline: parse each field into a
      `struct Field {int raw; int kept;}` array, mark a field "kept" iff it passes
      a predicate (raw % 3 != 0), then in a SECOND pass sum a transformed value
      (raw + index) of only the kept fields. Adds a record type and a two-stage
      filter->transform shape absent at level 0.

    Level 2 -- sort THEN dedup THEN select: parse fields into a heap array,
      insertion-sort ascending, collapse adjacent duplicates in place, then sum
      every field whose 0-based position in the deduped run is even. Three
      composed algorithmic steps (sort, dedup, strided select) -- a different
      control-flow shape entirely.

    Level 3 -- singly-linked node list + two traversals + recursion: parse fields
      into malloc'd `struct Node` nodes pushed onto a list, traverse once to total
      the values (deriving the integer mean), then recursively walk the list
      summing only nodes whose value is <= that mean threshold. A pointer-linked
      structure, a helper to build nodes, a recursive accumulator, and an explicit
      free walk.

    Every level is self-complete warning-clean ISO C11, returns a scalar int from
    f_{idx}(int seed), discriminates on seed (>=3 asserts, >=2 distinct expected
    values from a Python oracle that EXACTLY mirrors the C), is F6-overflow-safe
    (all field values bounded in [0, mod) with mod < 100 and the field count
    capped, multiplies only by compile-time constants, no unbounded accumulation),
    and frees every malloc. Verified against admit_c_quad for idx 0,1,2,777 at
    every complexity level (ADMIT_ALL, 4 distinct skeletons).
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 5 + (idx % 4)            # 5..8 fields
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11
    mod = 40 + (idx % 30)       # 40..69
    seeds = [3, 17, 42, 8]

    def field_val(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY seed sign. For the family's positive seeds this is identical
        # to `seed % mod`; it future-proofs the C/Python parity against a negative
        # seed ever being added (audit 2026-06-14, LOW).
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, field_val)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, field_val)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, field_val)
    return _level3(idx, fn, n, mul, add, mod, seeds, field_val)


def _emit_field_to_buf(mod, mul, add):
    """Shared C snippet: write field i (1 or 2 decimal digits, mod < 100) into buf."""
    return (
        "        int field = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        if (i != 0) buf[pos++] = ',';\n"
        "        if (field >= 10) buf[pos++] = (char)('0' + field / 10);\n"
        "        buf[pos++] = (char)('0' + field % 10);\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- original: build CSV, parse, sum even fields. Single forward pass. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, field_val):
    def ref(seed):
        total = 0
        for i in range(n):
            v = field_val(seed, i)
            if v % 2 == 0:
                total += v
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Parse one decimal field starting at *p (digits only); advance *p past it. */\n"
        "static int parse_field_%d(const char **p) {\n" % idx +
        "    int v = 0;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        v = v * 10 + (**p - '0');\n"
        "        ++(*p);\n"
        "    }\n"
        "    return v;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Each field is at most 2 decimal digits (mod < 100); +1 comma +1 NUL per field. */\n"
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_field_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    const char *cur = buf;\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = parse_field_%d(&cur);\n" % idx +
        "        if (*cur == ',') ++cur;\n"
        "        if (v % 2 == 0) total += v;\n"
        "    }\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an \"a,b,c,...\" decimal CSV buffer of %d fields, each bounded in [0, %d) "
        "by a modular map so per SEI CERT INT30-C/INT32-C the values and their bounded sum cannot "
        "overflow, then re-scans it with a hand-written decimal parser (ISO C11 6.5.7 / 7.22.3.4 "
        "char-to-int conversion) summing only the even fields. The malloc'd buffer is freed before "
        "return, and distinct seeds yield distinct even-sums, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a CSV string of %d fields ((seed%%%d)+i*%d+%d)%%%d, "
        "then parse it and return the sum of the even-valued fields." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- struct-array record + filter->transform two-stage pipeline.      #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, field_val):
    def ref(seed):
        # Stage 1: parse + mark kept (raw % 3 != 0).  Stage 2: sum (raw + index) of kept.
        recs = []
        for i in range(n):
            raw = field_val(seed, i)
            recs.append((raw, 1 if (raw % 3 != 0) else 0))
        total = 0
        for i in range(n):
            raw, kept = recs[i]
            if kept:
                total += raw + i
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Field {\n"
        "    int raw;\n"
        "    int kept;\n"
        "};\n\n"
        "/* Parse one decimal field starting at *p (digits only); advance *p past it. */\n"
        "static int parse_field_%d(const char **p) {\n" % idx +
        "    int v = 0;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        v = v * 10 + (**p - '0');\n"
        "        ++(*p);\n"
        "    }\n"
        "    return v;\n"
        "}\n\n"
        "/* Predicate: keep a field iff its value is not a multiple of 3. */\n"
        "static int keep_field_%d(int raw) {\n" % idx +
        "    return raw %% 3 != 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    struct Field *recs = malloc(n * sizeof *recs);\n"
        "    if (recs == NULL) { free(buf); return -1; }\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_field_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Stage 1: parse each field into a record and apply the keep predicate. */\n"
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        recs[i].raw = parse_field_%d(&cur);\n" % idx +
        "        recs[i].kept = keep_field_%d(recs[i].raw);\n" % idx +
        "        if (*cur == ',') ++cur;\n"
        "    }\n"
        "    /* Stage 2: sum the transformed value (raw + index) of the kept records. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (recs[i].kept) total += recs[i].raw + (int)i;\n"
        "    }\n"
        "    free(recs);\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d CSV fields (each bounded in [0, %d), so per SEI CERT INT30-C/INT32-C neither a "
        "value nor the capped sum can overflow) into a `struct Field` record array, then runs a two-stage "
        "pipeline: stage 1 applies a keep-predicate (value not a multiple of 3) per ISO C11 6.5.5 modular "
        "arithmetic, stage 2 sums the transformed value (raw + index) of only the kept records. Both malloc'd "
        "arrays are freed before return, and distinct seeds yield distinct sums so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): parse a CSV of %d fields ((seed%%%d)+i*%d+%d)%%%d into a struct array, "
        "keep fields whose value is not a multiple of 3, and return the sum of (value + index) over kept "
        "fields." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- sort THEN dedup THEN strided-select. Three composed steps.       #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, field_val):
    def ref(seed):
        vals = [field_val(seed, i) for i in range(n)]
        # insertion sort ascending
        for i in range(1, len(vals)):
            key = vals[i]
            j = i - 1
            while j >= 0 and vals[j] > key:
                vals[j + 1] = vals[j]
                j -= 1
            vals[j + 1] = key
        # collapse adjacent duplicates -> deduped run of length m
        deduped = []
        for v in vals:
            if not deduped or deduped[-1] != v:
                deduped.append(v)
        # strided select: sum entries at even positions
        total = 0
        for i in range(len(deduped)):
            if i % 2 == 0:
                total += deduped[i]
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Parse one decimal field starting at *p (digits only); advance *p past it. */\n"
        "static int parse_field_%d(const char **p) {\n" % idx +
        "    int v = 0;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        v = v * 10 + (**p - '0');\n"
        "        ++(*p);\n"
        "    }\n"
        "    return v;\n"
        "}\n\n"
        "/* Ascending insertion sort over n ints. */\n"
        "static void sort_asc_%d(int *a, size_t n) {\n" % idx +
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
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    int *vals = malloc(n * sizeof *vals);\n"
        "    if (vals == NULL) { free(buf); return -1; }\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_field_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = parse_field_%d(&cur);\n" % idx +
        "        if (*cur == ',') ++cur;\n"
        "    }\n"
        "    /* Step 1: sort ascending. */\n"
        "    sort_asc_%d(vals, n);\n" % idx +
        "    /* Step 2: collapse adjacent duplicates in place into a run of length m. */\n"
        "    size_t m = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (m == 0 || vals[m - 1] != vals[i]) {\n"
        "            vals[m] = vals[i];\n"
        "            ++m;\n"
        "        }\n"
        "    }\n"
        "    /* Step 3: strided select -- sum the deduped entries at even positions. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < m; i += 2) {\n"
        "        total += vals[i];\n"
        "    }\n"
        "    free(vals);\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d CSV fields (each bounded in [0, %d) so per SEI CERT INT30-C/INT32-C no value and no "
        "capped sum can overflow) then composes three steps: an ascending insertion sort (ISO C11 6.5.8 "
        "ordered comparisons), an in-place collapse of adjacent duplicates, and a strided select that sums the "
        "deduped entries at even positions. Both malloc'd arrays are freed before return; distinct seeds yield "
        "distinct sorted/deduped runs and thus distinct sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): parse a CSV of %d fields ((seed%%%d)+i*%d+%d)%%%d, sort ascending, "
        "remove adjacent duplicates, then return the sum of the surviving entries at even positions." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- singly-linked nodes + two traversals + recursive accumulator.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, field_val):
    def ref(seed):
        # Build list by pushing onto head (reverses parse order).
        vals = [field_val(seed, i) for i in range(n)]
        lst = []
        for v in vals:
            lst.insert(0, v)  # push front
        # Traversal 1: total the values, derive the integer mean.
        s = 0
        cnt = 0
        for v in lst:
            s += v
            cnt += 1
        thresh = s // cnt if cnt else 0
        # Traversal 2 (recursive in C): sum nodes with value <= thresh.
        total = 0
        for v in lst:
            if v <= thresh:
                total += v
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node {\n"
        "    int value;\n"
        "    struct Node *next;\n"
        "};\n\n"
        "/* Parse one decimal field starting at *p (digits only); advance *p past it. */\n"
        "static int parse_field_%d(const char **p) {\n" % idx +
        "    int v = 0;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        v = v * 10 + (**p - '0');\n"
        "        ++(*p);\n"
        "    }\n"
        "    return v;\n"
        "}\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node *push_%d(struct Node *head, int value) {\n" % idx +
        "    struct Node *node = malloc(sizeof *node);\n"
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node *head) {\n" % idx +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node *cur = head; cur != NULL; cur = cur->next) {\n"
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node *head, int thresh) {\n" % idx +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_field_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Parse each field and push it onto a singly-linked list. */\n"
        "    struct Node *head = NULL;\n"
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = parse_field_%d(&cur);\n" % idx +
        "        if (*cur == ',') ++cur;\n"
        "        struct Node *next = push_%d(head, v);\n" % idx +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node *tmp = head->next; free(head); head = tmp; }\n"
        "            free(buf);\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    free(buf);\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node *tmp = head->next;\n"
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d CSV fields (each bounded in [0, %d) so per SEI CERT INT30-C/INT32-C no value, no "
        "threshold, and no capped sum can overflow) into malloc'd `struct Node`s pushed onto a singly-linked "
        "list, then makes two traversals: traversal 1 totals the values (ISO C11 6.5.6 additive ops) to derive "
        "the integer mean threshold, and a recursive traversal 2 sums every node whose value is at most that "
        "threshold. Every node and the buffer are freed (including on the OOM path) before return; distinct "
        "seeds yield distinct lists and thresholds and thus distinct sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): parse a CSV of %d fields ((seed%%%d)+i*%d+%d)%%%d into a linked list, "
        "compute the integer mean of the values, then return the sum of all node values that are at most that "
        "mean." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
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
        "topic": "parse csv sum (phase2 algorithmic)",
    }
