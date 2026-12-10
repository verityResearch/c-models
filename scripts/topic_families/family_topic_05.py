"""Strict-C candidate family: Hash Tables (Open Addressing, Chaining).

family_topic_05(idx, complexity) returns a deterministic 5-key quadruplet that
the real admission gate (admit_c_quad) ADMITS, complexity-tiered into FOUR
structurally distinct skeletons (complexity 0..3, clamped internally). Every
tier is genuinely on-topic: it builds a hash table, resolves collisions, and
returns a scalar summary that depends on the probe/chain behavior.

  complexity 0 -- OPEN ADDRESSING (linear probing): insert a seed-derived key
                  set into a fixed-capacity table, then run a lookup sequence
                  and return the TOTAL number of probe slots visited. One insert
                  loop + one lookup loop; single forward shape.

  complexity 1 -- tier 0 + a POST-PROCESSING FILTER stage: after building the
                  same open-addressing table, a second helper scans the occupied
                  slots and sums the keys that satisfy a predicate (key % 3 != 0),
                  and the result folds the total probe count with that filtered
                  sum. Adds a distinct second pass + helper absent at tier 0.

  complexity 2 -- RICHER STATE folded into the result: the open-addressing
                  insert tracks, per key, the probe distance to its final slot
                  and accumulates BOTH the maximum displacement and the count of
                  keys that displaced at all; the result combines the lookup
                  probe total with the max displacement and the displaced count
                  (a second + third computed quantity, more state per step).

  complexity 3 -- SEPARATE CHAINING with LINKED-LIST nodes in one heap slab:
                  each bucket is a singly-linked list; insertion prepends a new
                  node (skipping duplicates already in the chain), then one pass
                  finds maximum chain length and sums non-empty bucket heads.
                  The node slab is freed once. A pointer-linked structure +
                  traversal -- the most elaborate variant.

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar long, discriminating
(>=3 asserts, >=2 distinct expected from a Python oracle that EXACTLY mirrors the
C -- floored modulo on both sides), F6-overflow-safe (keys bounded in [0, mod)
with mod < 1000 and probe/chain counts bounded by the fixed capacity, so every
intermediate stays far inside long), and frees every malloc. Helpers are
idx-suffixed so multiple samples co-compile. Verified against admit_c_quad for
idx 0,1,2,777 at every complexity level (ADMIT_ALL, 4 distinct skeletons).

Implementation note: C bodies are templated via str.replace of $TOKENS (NOT
printf-style %), so the many literal `%` operators in the generated C never
collide with format substitution.
"""


# Signed-boundary probes shared by generated benches and mutation gates.
SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647)


def _params(idx):
    """Return effective parameters; capacity always leaves two spare slots."""
    n = 6 + idx % 4
    cap = 7 + 2 * (idx % 5)
    required = n + 2
    if cap < required:
        cap = required if required % 2 == 1 else required + 1
    return {
        "FN": "f_%d" % idx,
        "IDX": str(idx),
        "CAP": cap,
        "MULT": 1 + 2 * (idx % 4),
        "N": n,
        "MOD": 50 + (idx % 30),
        "KMUL": 1 + (idx % 6),
        "KADD": idx % 13,
        "NL": n + 2,
        "MISS1": 51 + (idx % 30),
        "MISS2": 52 + (idx % 30),
    }


def _keys(seed, p):
    reduced = ((seed % p["MOD"]) + p["MOD"]) % p["MOD"]
    return [
        (reduced + i * p["KMUL"] + p["KADD"]) % p["MOD"]
        for i in range(p["N"])
    ]


def _oracle_topic_05(seed, idx, complexity=0):
    """Mirror every hash-table tier over the full signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    p = _params(idx)
    cap, mult, mod = p["CAP"], p["MULT"], p["MOD"]
    keys = _keys(seed, p)

    def hash_key(key):
        return mult * key % cap

    if complexity < 3:
        table = [-1] * cap
        max_disp = 0
        disp_count = 0
        for key in keys:
            slot = hash_key(key)
            displacement = 0
            for _ in range(cap):
                if table[slot] == -1 or table[slot] == key:
                    table[slot] = key
                    break
                displacement += 1
                slot = (slot + 1) % cap
            max_disp = max(max_disp, displacement)
            if displacement > 0:
                disp_count += 1
        total = 0
        for key in keys + [mod + 1, mod + 2]:
            slot = hash_key(key)
            for _ in range(cap):
                total += 1
                if table[slot] == -1 or table[slot] == key:
                    break
                slot = (slot + 1) % cap
        if complexity == 0:
            return total
        if complexity == 1:
            return total + sum(
                key for key in table if key != -1 and key % 3 != 0
            )
        return total + max_disp * 100 + disp_count

    buckets = [[] for _ in range(cap)]
    for key in keys:
        bucket = hash_key(key)
        if key not in buckets[bucket]:
            buckets[bucket].insert(0, key)
    return max(map(len, buckets)) * 1000 + sum(
        chain[0] for chain in buckets if chain
    )


def family_topic_05(idx, complexity=0):
    """Return a verified strict-C quadruplet for the hash-table family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every body is globally unique.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    p = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, p)
    if complexity == 1:
        return _level1(idx, fn, p)
    if complexity == 2:
        return _level2(idx, fn, p)
    return _level3(idx, fn, p)


def _fill(tpl, p):
    """Substitute $TOKEN placeholders (no printf %), longest key first."""
    out = tpl
    for k in sorted(p, key=len, reverse=True):
        out = out.replace("$" + k, str(p[k]))
    return out


# Shared C snippet (template): fill keys[i] from the floored modular map.
_KEYS_FILL = (
    "    long keys[$N];\n"
    "    for (size_t i = 0; i < $Nu; ++i) {\n"
    "        long s = (((long)seed % $MODL) + $MODL) % $MODL;\n"
    "        keys[i] = (s + (long)i * $KMULL + $KADDL) % $MODL;\n"
    "    }\n"
)


# --------------------------------------------------------------------------- #
# Level 0 -- open addressing, total probe count over a lookup sequence.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, p):
    cap, n, mod = p["CAP"], p["N"], p["MOD"]

    exps = [_oracle_topic_05(seed, idx, 0) for seed in SEEDS]
    code = _fill(
        "#include <stddef.h>\n\n"
        "long $FN(int seed) {\n"
        "    enum { CAP = $CAP };\n"
        "    long table[CAP];\n"
        "    for (size_t i = 0; i < (size_t)CAP; ++i) table[i] = -1;\n"
        + _KEYS_FILL +
        "    /* Insert each key with linear probing. */\n"
        "    for (size_t i = 0; i < $Nu; ++i) {\n"
        "        long k = keys[i];\n"
        "        size_t slot = (size_t)(($MULTL * k) % CAP);\n"
        "        for (size_t step = 0; step < (size_t)CAP; ++step) {\n"
        "            if (table[slot] == -1 || table[slot] == k) { table[slot] = k; break; }\n"
        "            slot = (slot + 1u) % (size_t)CAP;\n"
        "        }\n"
        "    }\n"
        "    /* Lookup sequence: every key, plus two guaranteed misses. */\n"
        "    long total = 0;\n"
        "    for (size_t i = 0; i < $NLu; ++i) {\n"
        "        long k = i < $Nu ? keys[i] : (i == $Nu ? $MISS1L : $MISS2L);\n"
        "        size_t slot = (size_t)(($MULTL * k) % CAP);\n"
        "        for (size_t step = 0; step < (size_t)CAP; ++step) {\n"
        "            total += 1;\n"
        "            if (table[slot] == -1) break;\n"
        "            if (table[slot] == k) break;\n"
        "            slot = (slot + 1u) % (size_t)CAP;\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n",
        p,
    )
    reasoning = (
        "f_%s builds a fixed-capacity (%d) hash table with open addressing and linear probing, "
        "h(k) = (%d*k) mod %d. Keys come from a floored modular map so every key is in [0, %d) "
        "(SEI CERT INT30-C/INT32-C: no value overflows), and per ISO C11 6.5.5 the modulo result "
        "is non-negative and strictly less than CAP, so every probe index is in bounds (SEI CERT "
        "ARR30-C). Each insert and lookup loop is capped at CAP iterations, so the returned probe "
        "total is bounded by (n+2)*CAP and cannot overflow a long. Distinct seeds yield distinct "
        "key sets and thus distinct probe totals, so the testbench discriminates against any "
        "constant-return stub." % (p["IDX"], cap, p["MULT"], cap, mod)
    )
    instruction = (
        "Implement long %s(int seed): insert %d keys ((seed mod %d)+i*%d+%d) mod %d into a "
        "capacity-%d open-addressing hash table (linear probing, h(k)=(%d*k) mod %d), then run a "
        "lookup of every key plus two misses and return the total number of probe slots visited." %
        (fn, n, mod, p["KMUL"], p["KADD"], mod, cap, p["MULT"], cap)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + post-processing FILTER pass over occupied slots.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, p):
    cap, n, mod = p["CAP"], p["N"], p["MOD"]

    exps = [_oracle_topic_05(seed, idx, 1) for seed in SEEDS]
    code = _fill(
        "#include <stddef.h>\n\n"
        "/* Predicate: keep an occupied key iff it is not a multiple of 3. */\n"
        "static int keep_key_$IDX(long k) {\n"
        "    return k % 3 != 0;\n"
        "}\n\n"
        "long $FN(int seed) {\n"
        "    enum { CAP = $CAP };\n"
        "    long table[CAP];\n"
        "    for (size_t i = 0; i < (size_t)CAP; ++i) table[i] = -1;\n"
        + _KEYS_FILL +
        "    for (size_t i = 0; i < $Nu; ++i) {\n"
        "        long k = keys[i];\n"
        "        size_t slot = (size_t)(($MULTL * k) % CAP);\n"
        "        for (size_t step = 0; step < (size_t)CAP; ++step) {\n"
        "            if (table[slot] == -1 || table[slot] == k) { table[slot] = k; break; }\n"
        "            slot = (slot + 1u) % (size_t)CAP;\n"
        "        }\n"
        "    }\n"
        "    long total = 0;\n"
        "    for (size_t i = 0; i < $NLu; ++i) {\n"
        "        long k = i < $Nu ? keys[i] : (i == $Nu ? $MISS1L : $MISS2L);\n"
        "        size_t slot = (size_t)(($MULTL * k) % CAP);\n"
        "        for (size_t step = 0; step < (size_t)CAP; ++step) {\n"
        "            total += 1;\n"
        "            if (table[slot] == -1) break;\n"
        "            if (table[slot] == k) break;\n"
        "            slot = (slot + 1u) % (size_t)CAP;\n"
        "        }\n"
        "    }\n"
        "    /* Post-processing filter pass over the occupied slots. */\n"
        "    long filt = 0;\n"
        "    for (size_t s = 0; s < (size_t)CAP; ++s) {\n"
        "        if (table[s] != -1 && keep_key_$IDX(table[s])) filt += table[s];\n"
        "    }\n"
        "    return total + filt;\n"
        "}\n",
        p,
    )
    reasoning = (
        "f_%s builds the same capacity-%d open-addressing table (linear probing, h(k)=(%d*k) mod %d) "
        "with keys from a floored modular map in [0, %d) (SEI CERT INT30-C/INT32-C: no overflow), "
        "runs the lookup probe count, then adds a SECOND pass -- a filter stage -- that scans the "
        "occupied slots and sums the keys not divisible by 3 (helper keep_key). Per ISO C11 6.5.5 "
        "every probe/bucket index stays in [0, CAP) (SEI CERT ARR30-C), the probe total is bounded by "
        "(n+2)*CAP, and the filtered sum is bounded by CAP*mod, so the long result cannot overflow. "
        "Distinct seeds yield distinct key sets and thus distinct folded results, so the testbench "
        "discriminates against any constant-return stub." % (p["IDX"], cap, p["MULT"], cap, mod)
    )
    instruction = (
        "Implement long %s(int seed): build a capacity-%d open-addressing hash table from %d keys "
        "((seed mod %d)+i*%d+%d) mod %d (h(k)=(%d*k) mod %d), compute the total lookup probe count, "
        "then add the sum of occupied-slot keys that are not multiples of 3." %
        (fn, cap, n, mod, p["KMUL"], p["KADD"], mod, p["MULT"], cap)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- richer state: track per-key displacement (max + count) too.      #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, p):
    cap, n, mod = p["CAP"], p["N"], p["MOD"]

    exps = [_oracle_topic_05(seed, idx, 2) for seed in SEEDS]
    code = _fill(
        "#include <stddef.h>\n\n"
        "long $FN(int seed) {\n"
        "    enum { CAP = $CAP };\n"
        "    long table[CAP];\n"
        "    for (size_t i = 0; i < (size_t)CAP; ++i) table[i] = -1;\n"
        + _KEYS_FILL +
        "    /* Insert; track max displacement and how many keys displaced. */\n"
        "    long max_disp = 0;\n"
        "    long disp_count = 0;\n"
        "    for (size_t i = 0; i < $Nu; ++i) {\n"
        "        long k = keys[i];\n"
        "        size_t slot = (size_t)(($MULTL * k) % CAP);\n"
        "        long disp = 0;\n"
        "        for (size_t step = 0; step < (size_t)CAP; ++step) {\n"
        "            if (table[slot] == -1 || table[slot] == k) { table[slot] = k; break; }\n"
        "            disp += 1;\n"
        "            slot = (slot + 1u) % (size_t)CAP;\n"
        "        }\n"
        "        if (disp > max_disp) max_disp = disp;\n"
        "        if (disp > 0) disp_count += 1;\n"
        "    }\n"
        "    long total = 0;\n"
        "    for (size_t i = 0; i < $NLu; ++i) {\n"
        "        long k = i < $Nu ? keys[i] : (i == $Nu ? $MISS1L : $MISS2L);\n"
        "        size_t slot = (size_t)(($MULTL * k) % CAP);\n"
        "        for (size_t step = 0; step < (size_t)CAP; ++step) {\n"
        "            total += 1;\n"
        "            if (table[slot] == -1) break;\n"
        "            if (table[slot] == k) break;\n"
        "            slot = (slot + 1u) % (size_t)CAP;\n"
        "        }\n"
        "    }\n"
        "    return total + max_disp * 100L + disp_count;\n"
        "}\n",
        p,
    )
    reasoning = (
        "f_%s builds a capacity-%d open-addressing table (linear probing, h(k)=(%d*k) mod %d) but "
        "carries RICHER per-key state: each insertion records its probe DISPLACEMENT (steps past the "
        "home slot), from which the maximum displacement and the count of displaced keys are folded. "
        "Keys come from a floored modular map in [0, %d) (SEI CERT INT30-C/INT32-C: no overflow); per "
        "ISO C11 6.5.5 every index stays in [0, CAP) (SEI CERT ARR30-C). Both displacement and probe "
        "counts are bounded by CAP (< %d), so max_disp*100 (a fixed small multiply, max_disp <= CAP) "
        "and the additive fold all stay far inside a long -- no overflow. Distinct seeds yield distinct "
        "probe/displacement profiles, so the testbench discriminates against any constant-return stub." %
        (p["IDX"], cap, p["MULT"], cap, mod, cap)
    )
    instruction = (
        "Implement long %s(int seed): insert %d keys ((seed mod %d)+i*%d+%d) mod %d into a capacity-%d "
        "open-addressing table (h(k)=(%d*k) mod %d), tracking each key's probe displacement; return the "
        "total lookup probe count plus 100*(max displacement) plus the number of keys that were "
        "displaced." % (fn, n, mod, p["KMUL"], p["KADD"], mod, cap, p["MULT"], cap)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- separate chaining with malloc'd linked-list nodes (+ free walk). #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, p):
    cap, n, mod = p["CAP"], p["N"], p["MOD"]

    exps = [_oracle_topic_05(seed, idx, 3) for seed in SEEDS]
    code = _fill(
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct HNode_$IDX {\n"
        "    long key;\n"
        "    struct HNode_$IDX *next;\n"
        "};\n\n"
        "/* Search a chain for key; 1 if present. */\n"
        "static int chain_has_$IDX(const struct HNode_$IDX *head, long key) {\n"
        "    for (const struct HNode_$IDX *p = head; p != NULL; p = p->next) {\n"
        "        if (p->key == key) return 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
        "long $FN(int seed) {\n"
        "    enum { CAP = $CAP };\n"
        "    struct HNode_$IDX *buckets[CAP];\n"
        "    for (size_t i = 0; i < (size_t)CAP; ++i) buckets[i] = NULL;\n"
        + _KEYS_FILL +
        "    struct HNode_$IDX *nodes = malloc($Nu * sizeof *nodes);\n"
        "    if (nodes == NULL) return -1;\n"
        "    size_t node_count = 0;\n"
        "    /* Insert with separate chaining: prepend, skipping duplicates. */\n"
        "    for (size_t i = 0; i < $Nu; ++i) {\n"
        "        long k = keys[i];\n"
        "        size_t b = (size_t)(($MULTL * k) % CAP);\n"
        "        if (chain_has_$IDX(buckets[b], k)) continue;\n"
        "        struct HNode_$IDX *node = &nodes[node_count++];\n"
        "        node->key = k;\n"
        "        node->next = buckets[b];\n"
        "        buckets[b] = node;\n"
        "    }\n"
        "    /* One bucket pass: maximum chain length plus non-empty head sum. */\n"
        "    long max_len = 0;\n"
        "    long head_sum = 0;\n"
        "    for (size_t b = 0; b < (size_t)CAP; ++b) {\n"
        "        if (buckets[b] != NULL) head_sum += buckets[b]->key;\n"
        "        long len = 0;\n"
        "        for (struct HNode_$IDX *p = buckets[b]; p != NULL; p = p->next) len += 1;\n"
        "        if (len > max_len) max_len = len;\n"
        "    }\n"
        "    free(nodes);\n"
        "    return max_len * 1000L + head_sum;\n"
        "}\n",
        p,
    )
    reasoning = (
        "f_%s builds a capacity-%d hash table with SEPARATE CHAINING: each bucket is a singly-linked "
        "list whose nodes occupy one malloc'd slab, h(k)=(%d*k) mod %d selects the bucket, and insertion prepends a node "
        "while skipping keys already in the chain. Keys come from a floored modular map in [0, %d) "
        "(SEI CERT INT30-C/INT32-C: no overflow); per ISO C11 6.5.5 the bucket index is in [0, CAP) "
        "(SEI CERT ARR30-C). One bucket pass finds maximum chain length and sums the "
        "head key of every non-empty bucket. Chain length is bounded by n (< %d) and head_sum by "
        "CAP*mod, so max_len*1000 plus head_sum stays well inside a long. The single node slab is freed "
        "at the end per SEI CERT MEM31-C; allocation failure returns before any node exists. Distinct seeds yield distinct "
        "chain profiles, so the testbench discriminates against any constant-return stub." %
        (p["IDX"], cap, p["MULT"], cap, mod, n + 1)
    )
    instruction = (
        "Implement long %s(int seed): insert %d keys ((seed mod %d)+i*%d+%d) mod %d into a capacity-%d "
        "separate-chaining hash table (linked-list buckets, h(k)=(%d*k) mod %d, skip duplicates), then "
        "return 1000*(maximum chain length) plus the sum of the head key of each non-empty bucket." %
        (fn, n, mod, p["KMUL"], p["KADD"], mod, cap, p["MULT"], cap)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --- shared quadruplet assembly --------------------------------------------- #

def _pack(fn, exps, code, reasoning, instruction):
    if len(set(exps)) < 2:
        raise ValueError("topic 05 oracle inputs do not discriminate")
    asserts = "\n".join("    assert(%s(%d) == %dL);" % (fn, s, e)
                        for s, e in zip(SEEDS, exps))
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
        "topic": "Data Structures: Hash Tables (Open Addressing, Chaining)",
    }


def gen_topic_05_tests(idx, complexity=0):
    """Spec-derived hash seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_05(seed, idx, complexity),
            discriminates_because=f"hash-seed:{seed}",
        )
        for seed in SEEDS
    ]


family_topic_05.gen_tests = gen_topic_05_tests


def gen_topic_05_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for hash-table summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_05(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_05(seed, idx, complexity),
            sample_inputs=SEEDS,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=SEEDS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_05.gen_negatives = gen_topic_05_negatives
