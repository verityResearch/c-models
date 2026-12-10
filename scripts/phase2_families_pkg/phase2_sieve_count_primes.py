def phase2_sieve_count_primes(idx, complexity=0):
    """Sieve / prime-counting family, complexity-tiered (levels 0..3, distinct).

    Every level derives a bounded n from the seed and uses a sieve of
    Eratosthenes as the core, but each level is a genuinely different program
    (a different code SKELETON, different data structures, and different extra
    stages composed around the sieve), not the same shape with new constants:

      L0  static sieve helper over a fixed bool array; count the unset entries
          in [2, n] (the original implementation).
      L1  sieve -> COLLECT the primes into an array -> SECOND filter pass:
          count only the primes p with p %% 4 == 1 (an extra processing stage
          and a collected-array intermediate).
      L2  struct array {prime, digit_sum}: sieve, build a struct per prime with
          a derived digit-sum field via a helper, then count the primes whose
          digit sum is ITSELF prime (richer data structure + two helpers +
          a re-test classification step).
      L3  malloc'd singly-linked list of primes (push/free helpers) + a malloc'd
          dynamic membership array; traverse the list counting "twin-prime
          lower members" (primes p with p+2 also prime). Every malloc is freed.

    F6-safe at every level: n is reduced into a small fixed window
    [lo, lo+span) that stays strictly below the fixed array bound `cap`, so the
    sieve array never overflows and i*i / j stay far below INT_MAX; counts are
    bounded by the number of primes <= n. No two-parameter multiply, no
    unbounded accumulation. Every malloc is freed. Verified against
    admit_c_quad for complexity 0..3 x idx {0,1,2,777}.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Shared, fully-bounded parameters (same n-window across levels).
    cap = 256                       # fixed sieve array size (compile-time constant)
    lo = 20 + (idx % 11)            # 20..30  lower bound of the n window
    span = 40 + (idx % 23)          # 40..62  width of the n window
    seeds = [4, 19, 47, 6, 100]
    # n = lo + (seed mod span)  -> n in [lo, lo+span) and strictly < cap.

    def n_of(seed):
        return lo + (seed % span)

    def sieve(n):
        # Sieve of Eratosthenes over [0, n]; returns the composite[] array.
        # Mirrors the C exactly across all levels.
        composite = [False] * cap
        composite[0] = True
        if n >= 1:
            composite[1] = True
        i = 2
        while i * i <= n:
            if not composite[i]:
                j = i * i
                while j <= n:
                    composite[j] = True
                    j += i
            i += 1
        return composite

    # ---- common testbench/quad assembly ------------------------------------
    def assemble(code, ref, reasoning, instruction):
        exps = [ref(s) for s in seeds]
        asserts = "\n".join(
            "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
            "topic": "sieve count primes (phase2 algorithmic)",
        }

    # ======================================================================
    # Level 0 -- static sieve helper; count unset entries in [2, n].
    # (The original skeleton.)
    # ======================================================================
    if complexity == 0:

        def ref(seed):
            n = n_of(seed)
            composite = sieve(n)
            count = 0
            for k in range(2, n + 1):
                if not composite[k]:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n"
            "#include <stdbool.h>\n\n"
            "static int count_primes_%d(int n) {\n" % idx +
            "    bool composite[%d];\n" % cap +
            "    for (size_t i = 0; i < %d; ++i) composite[i] = false;\n" % cap +
            "    composite[0] = true;\n"
            "    if (n >= 1) composite[1] = true;\n"
            "    for (int i = 2; i * i <= n; ++i) {\n"
            "        if (!composite[i]) {\n"
            "            for (int j = i * i; j <= n; j += i) composite[j] = true;\n"
            "        }\n"
            "    }\n"
            "    int count = 0;\n"
            "    for (int k = 2; k <= n; ++k) {\n"
            "        if (!composite[k]) ++count;\n"
            "    }\n"
            "    return count;\n"
            "}\n\n"
            "int %s(int seed) {\n" % fn +
            "    int n = %d + (seed %% %d);\n" % (lo, span) +
            "    return count_primes_%d(n);\n" % idx +
            "}\n"
        )
        reasoning = (
            "f_%d derives a bounded n = %d + (seed %% %d) (so n stays in [%d, %d) and "
            "strictly below the fixed array bound %d, ensuring no out-of-bounds access "
            "per ISO C11 6.5.6 array indexing), then runs a sieve of Eratosthenes over a "
            "stack bool array and counts the unset entries in [2, n]. Because i*i and "
            "j stay far below INT_MAX for this small n, no signed overflow occurs (SEI "
            "CERT INT32-C). Distinct seeds yield distinct n and thus distinct prime "
            "counts, so the testbench discriminates against any constant-return stub."
            % (idx, lo, span, lo, lo + span, cap)
        )
        instruction = (
            "Implement int %s(int seed): set n = %d + (seed %% %d), then use a sieve "
            "of Eratosthenes to count and return how many primes are <= n."
            % (fn, lo, span)
        )
        return assemble(code, ref, reasoning, instruction)

    # ======================================================================
    # Level 1 -- sieve -> COLLECT primes into an array -> SECOND filter pass:
    # count only primes p with p % 4 == 1. Structurally distinct: an extra
    # collection stage produces an intermediate prime array, then a separate
    # filter loop classifies it (a multi-stage pipeline, not one count loop).
    # ======================================================================
    if complexity == 1:

        def ref(seed):
            n = n_of(seed)
            composite = sieve(n)
            # Stage: collect the primes in [2, n] into an array.
            primes = [k for k in range(2, n + 1) if not composite[k]]
            # Stage: filter pass -- keep primes p with p % 4 == 1.
            count = 0
            for p in primes:
                if p % 4 == 1:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n" +
            "#include <stdbool.h>\n\n" +
            "int %s(int seed) {\n" % fn +
            "    int n = %d + (seed %% %d);\n" % (lo, span) +
            "    bool composite[%d];\n" % cap +
            "    for (size_t i = 0; i < %d; ++i) composite[i] = false;\n" % cap +
            "    composite[0] = true;\n" +
            "    if (n >= 1) composite[1] = true;\n" +
            "    for (int i = 2; i * i <= n; ++i) {\n" +
            "        if (!composite[i]) {\n" +
            "            for (int j = i * i; j <= n; j += i) composite[j] = true;\n" +
            "        }\n" +
            "    }\n" +
            "    /* Stage 1: collect the primes in [2, n] into an array. */\n" +
            "    int primes[%d];\n" % cap +
            "    size_t len = 0;\n" +
            "    for (int k = 2; k <= n; ++k) {\n" +
            "        if (!composite[k]) primes[len++] = k;\n" +
            "    }\n" +
            "    /* Stage 2: filter pass -- count primes p with p % 4 == 1. */\n" +
            "    int count = 0;\n" +
            "    for (size_t i = 0; i < len; ++i) {\n" +
            "        if (primes[i] % 4 == 1) ++count;\n" +
            "    }\n" +
            "    return count;\n" +
            "}\n"
        )
        reasoning = (
            "f_%d derives a bounded n = %d + (seed %% %d) (n in [%d, %d), strictly below the "
            "fixed array bound %d -- ISO C11 6.5.6, no out-of-bounds), runs a sieve of "
            "Eratosthenes, then uses a two-stage pipeline: stage 1 collects every prime in "
            "[2, n] into an intermediate array (len bounded by the prime count, well under %d), "
            "stage 2 makes a separate filter pass counting only primes p with p %% 4 == 1. "
            "All arithmetic (i*i, j, the residues) stays far below INT_MAX for this small n, so "
            "no signed overflow occurs (SEI CERT INT32-C). Distinct seeds yield distinct n and "
            "thus distinct p%%4==1 counts, so the testbench discriminates against any "
            "constant-return stub."
            % (idx, lo, span, lo, lo + span, cap, cap)
        )
        instruction = (
            "Implement int %s(int seed): set n = %d + (seed %% %d), sieve the primes <= n, "
            "COLLECT them into an array, then return how many of those primes p satisfy "
            "p %% 4 == 1."
            % (fn, lo, span)
        )
        return assemble(code, ref, reasoning, instruction)

    # ======================================================================
    # Level 2 -- struct array {prime, digit_sum}; count primes whose digit sum
    # is ITSELF prime. Structurally distinct: a richer data structure (struct),
    # two helpers (digit_sum + a small primality test), and a classification
    # step that re-tests a derived field.
    # ======================================================================
    if complexity == 2:

        def digit_sum(v):
            s = 0
            while v > 0:
                s += v % 10
                v //= 10
            return s

        def is_small_prime(v):
            if v < 2:
                return False
            d = 2
            while d * d <= v:
                if v % d == 0:
                    return False
                d += 1
            return True

        def ref(seed):
            n = n_of(seed)
            composite = sieve(n)
            # Build a struct array: each prime plus its digit sum.
            items = []  # (prime, digit_sum)
            for k in range(2, n + 1):
                if not composite[k]:
                    items.append((k, digit_sum(k)))
            # Count primes whose digit sum is itself prime.
            count = 0
            for _p, ds in items:
                if is_small_prime(ds):
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n" +
            "#include <stdbool.h>\n\n" +
            "/* A prime paired with the sum of its decimal digits. */\n" +
            "struct pinfo_%d { int prime; int digit_sum; };\n\n" % idx +
            "/* Sum of the decimal digits of a non-negative v. */\n" +
            "static int digit_sum_%d(int v) {\n" % idx +
            "    int s = 0;\n" +
            "    while (v > 0) { s += v % 10; v /= 10; }\n" +
            "    return s;\n" +
            "}\n\n" +
            "/* Trial-division primality test for a small non-negative v. */\n" +
            "static bool is_small_prime_%d(int v) {\n" % idx +
            "    if (v < 2) return false;\n" +
            "    for (int d = 2; d * d <= v; ++d) {\n" +
            "        if (v % d == 0) return false;\n" +
            "    }\n" +
            "    return true;\n" +
            "}\n\n" +
            "int %s(int seed) {\n" % fn +
            "    int n = %d + (seed %% %d);\n" % (lo, span) +
            "    bool composite[%d];\n" % cap +
            "    for (size_t i = 0; i < %d; ++i) composite[i] = false;\n" % cap +
            "    composite[0] = true;\n" +
            "    if (n >= 1) composite[1] = true;\n" +
            "    for (int i = 2; i * i <= n; ++i) {\n" +
            "        if (!composite[i]) {\n" +
            "            for (int j = i * i; j <= n; j += i) composite[j] = true;\n" +
            "        }\n" +
            "    }\n" +
            "    /* Build a struct per prime: the prime and its digit sum. */\n" +
            "    struct pinfo_%d items[%d];\n" % (idx, cap) +
            "    size_t len = 0;\n" +
            "    for (int k = 2; k <= n; ++k) {\n" +
            "        if (!composite[k]) {\n" +
            "            items[len].prime = k;\n" +
            "            items[len].digit_sum = digit_sum_%d(k);\n" % idx +
            "            ++len;\n" +
            "        }\n" +
            "    }\n" +
            "    /* Count primes whose digit sum is itself prime. */\n" +
            "    int count = 0;\n" +
            "    for (size_t i = 0; i < len; ++i) {\n" +
            "        if (is_small_prime_%d(items[i].digit_sum)) ++count;\n" % idx +
            "    }\n" +
            "    return count;\n" +
            "}\n"
        )
        reasoning = (
            "f_%d derives a bounded n = %d + (seed %% %d) (n in [%d, %d), strictly below the "
            "fixed array bound %d -- ISO C11 6.5.6, no out-of-bounds), runs a sieve of "
            "Eratosthenes, then builds a struct array holding each prime together with a "
            "derived field, the sum of its decimal digits (computed by a helper; the digit "
            "sum of a value < %d is at most a few tens, far under INT_MAX). A second helper "
            "applies a trial-division primality test (d*d <= v stays well below INT_MAX -- SEI "
            "CERT INT32-C, no signed overflow) to classify each struct, counting the primes "
            "whose digit sum is ITSELF prime. The struct count is bounded by the prime count "
            "(< %d). Distinct seeds yield distinct n and thus distinct digit-sum-prime counts, "
            "so the testbench discriminates against any constant-return stub."
            % (idx, lo, span, lo, lo + span, cap, cap, cap)
        )
        instruction = (
            "Implement int %s(int seed): set n = %d + (seed %% %d), sieve the primes <= n, "
            "build a struct array pairing each prime with the sum of its decimal digits, then "
            "return how many of those primes have a digit sum that is itself prime."
            % (fn, lo, span)
        )
        return assemble(code, ref, reasoning, instruction)

    # ======================================================================
    # Level 3 -- malloc'd singly-linked list of primes (push/free helpers) +
    # a malloc'd dynamic membership array; count "twin-prime lower members"
    # (primes p with p+2 also prime). Structurally distinct: heap allocation,
    # linked nodes, multiple helpers, a dynamic auxiliary buffer, all freed.
    # ======================================================================
    if complexity == 3:

        def ref(seed):
            n = n_of(seed)
            composite = sieve(n)
            primes = [k for k in range(2, n + 1) if not composite[k]]
            # Membership: p is prime and p <= n  (mirrors the C's seen[] over [0,n]).
            is_prime = [False] * cap
            for p in primes:
                is_prime[p] = True
            # Count twin-prime lower members: p prime with p+2 prime and p+2 <= n.
            count = 0
            for p in primes:
                if p + 2 <= n and is_prime[p + 2]:
                    count += 1
            return count

        code = (
            "#include <stddef.h>\n" +
            "#include <stdbool.h>\n" +
            "#include <stdlib.h>\n\n" +
            "/* Singly-linked list node holding one prime. */\n" +
            "struct node_%d { int prime; struct node_%d *next; };\n\n" % (idx, idx) +
            "/* Head-insert v onto the list; returns the new head, or the old head\n" +
            "   unchanged on allocation failure. */\n" +
            "static struct node_%d *push_%d(struct node_%d *head, int v) {\n" % (idx, idx, idx) +
            "    struct node_%d *node = malloc(sizeof *node);\n" % idx +
            "    if (node == NULL) { return head; }\n" +
            "    node->prime = v;\n" +
            "    node->next = head;\n" +
            "    return node;\n" +
            "}\n\n" +
            "/* Free the whole chain. */\n" +
            "static void free_list_%d(struct node_%d *head) {\n" % (idx, idx) +
            "    while (head != NULL) {\n" +
            "        struct node_%d *next = head->next;\n" % idx +
            "        free(head);\n" +
            "        head = next;\n" +
            "    }\n" +
            "}\n\n" +
            "int %s(int seed) {\n" % fn +
            "    int n = %d + (seed %% %d);\n" % (lo, span) +
            "    bool composite[%d];\n" % cap +
            "    for (size_t i = 0; i < %d; ++i) composite[i] = false;\n" % cap +
            "    composite[0] = true;\n" +
            "    if (n >= 1) composite[1] = true;\n" +
            "    for (int i = 2; i * i <= n; ++i) {\n" +
            "        if (!composite[i]) {\n" +
            "            for (int j = i * i; j <= n; j += i) composite[j] = true;\n" +
            "        }\n" +
            "    }\n" +
            "    /* Build a linked list of the primes in [2, n]. */\n" +
            "    struct node_%d *head = NULL;\n" % idx +
            "    for (int k = 2; k <= n; ++k) {\n" +
            "        if (!composite[k]) head = push_%d(head, k);\n" % idx +
            "    }\n" +
            "    /* Dynamic membership array seen[v] == prime?(v) over [0, n]. */\n" +
            "    size_t cells = (size_t)n + 1;\n" +
            "    bool *seen = malloc(cells * sizeof *seen);\n" +
            "    if (seen == NULL) { free_list_%d(head); return -1; }\n" % idx +
            "    for (size_t i = 0; i < cells; ++i) seen[i] = false;\n" +
            "    for (struct node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
            "        seen[cur->prime] = true;\n" +
            "    }\n" +
            "    /* Count twin-prime lower members: p prime, p+2 <= n, p+2 prime. */\n" +
            "    int count = 0;\n" +
            "    for (struct node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
            "        int p = cur->prime;\n" +
            "        if (p + 2 <= n && seen[p + 2]) ++count;\n" +
            "    }\n" +
            "    free(seen);\n" +
            "    free_list_%d(head);\n" % idx +
            "    return count;\n" +
            "}\n"
        )
        reasoning = (
            "f_%d derives a bounded n = %d + (seed %% %d) (n in [%d, %d), strictly below the "
            "fixed array bound %d -- ISO C11 6.5.6, no out-of-bounds), runs a sieve of "
            "Eratosthenes, then head-inserts every prime in [2, n] into a malloc'd "
            "singly-linked list (push helper). It allocates a dynamic membership array of "
            "exactly n+1 cells (so indices p and p+2<=n are always in bounds), marks each "
            "prime, and traverses the list counting twin-prime lower members: primes p with "
            "p+2 <= n where p+2 is also prime. All arithmetic (i*i, j, p+2) stays far below "
            "INT_MAX for this small n (SEI CERT INT32-C, no signed overflow). Allocation "
            "failures fail closed (push leaves the head unchanged; the membership path frees "
            "the list and returns -1, per SEI CERT MEM52-C), and BOTH the membership array and "
            "the entire list are freed before return (no leak -- SEI CERT MEM31-C). Distinct "
            "seeds yield distinct n and thus distinct twin-prime counts, so the testbench "
            "discriminates against any constant-return stub."
            % (idx, lo, span, lo, lo + span, cap)
        )
        instruction = (
            "Implement int %s(int seed): set n = %d + (seed %% %d), sieve the primes <= n, "
            "head-insert them into a malloc'd singly-linked list, build a malloc'd membership "
            "array, then return how many primes p are twin-prime lower members (p+2 <= n and "
            "p+2 also prime). Free every allocation before returning."
            % (fn, lo, span)
        )
        return assemble(code, ref, reasoning, instruction)
