#!/usr/bin/env python3
"""Generate oracle-verified smart_contract specs for theme partition-catalan.

Reference sequences computed in Python; Solidity mirrors the same bounded DP.
The harness re-executes and is the oracle of record; claimed answers are only
a cross-check.
"""
import json
from pathlib import Path

OUT = Path("/home/user/cmqwen-families-new/coop-sc-author-r7/partition-catalan/specs.jsonl")

# ---- reference sequences --------------------------------------------------
def catalan(n):
    c = [0]*(n+1)
    c[0] = 1
    for i in range(1, n+1):
        s = 0
        for j in range(i):
            s += c[j]*c[i-1-j]
        c[i] = s
    return c[n]

def partitions(n):
    dp = [0]*(n+1)
    dp[0] = 1
    for k in range(1, n+1):
        for i in range(k, n+1):
            dp[i] += dp[i-k]
    return dp[n]

def partitions_max(n, m):
    # partitions of n into parts <= m
    dp = [0]*(n+1)
    dp[0] = 1
    for k in range(1, m+1):
        for i in range(k, n+1):
            dp[i] += dp[i-k]
    return dp[n]

def partitions_exactly_k(n, k):
    # number of partitions of n into exactly k positive parts
    if k == 0:
        return 1 if n == 0 else 0
    if k > n:
        return 0
    # p(n,k) = p(n-1,k-1) + p(n-k,k)
    dp = [[0]*(k+1) for _ in range(n+1)]
    dp[0][0] = 1
    for i in range(1, n+1):
        for j in range(1, k+1):
            dp[i][j] = dp[i-1][j-1] + (dp[i-j][j] if i-j >= 0 else 0)
    return dp[n][k]

def bell(n):
    if n == 0:
        return 1
    row = [1]
    for i in range(1, n+1):
        nxt = [row[-1]]
        for j in range(i):
            nxt.append(nxt[-1] + row[j])
        row = nxt
    return row[0]

# Bell triangle B(n) = first entry of row n (row n has n+1 entries), row0=[1]
def bell_tri(n):
    row = [1]
    for i in range(1, n+1):
        nxt = [row[-1]]
        for j in range(len(row)):
            nxt.append(nxt[-1] + row[j])
        row = nxt
    return row[0]

def stirling2(n, k):
    S = [[0]*(k+1) for _ in range(n+1)]
    S[0][0] = 1
    for i in range(1, n+1):
        for j in range(1, k+1):
            S[i][j] = j*S[i-1][j] + S[i-1][j-1]
    return S[n][k]

def bell_via_stirling(n):
    return sum(stirling2(n, k) for k in range(n+1))

# sanity
assert catalan(10) == 16796
assert partitions(50) == 204226
assert bell(10) == 115975
assert bell_via_stirling(10) == 115975
assert partitions_max(10, 3) == 14
assert partitions_exactly_k(10, 3) == 8

# ---- abi helpers ----------------------------------------------------------
def w(x):  # uint -> 32-byte word hex (no 0x)
    return format(x % (1 << 256), "064x")

def word32(value):
    return "0x" + w(value)

def boolword(b):
    return "0x" + w(1 if b else 0)

U64_MAX = (1 << 64) - 1
U128_MAX = (1 << 128) - 1

# ---- Solidity sources -----------------------------------------------------
SRC_CATALAN_DP = """pragma solidity 0.8.24;
contract CatalanDP {
    function catalan(uint256 n) external pure returns (uint256) {
        uint256[] memory c = new uint256[](n + 1);
        c[0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            uint256 s = 0;
            for (uint256 j = 0; j < i; j++) {
                s += c[j] * c[i - 1 - j];
            }
            c[i] = s;
        }
        return c[n];
    }
}"""

SRC_CATALAN_MUL = """pragma solidity 0.8.19;
contract CatalanMul {
    // C(n) = C(n-1) * 2 * (2n-1) / (n+1), exact integer each step
    function catalan(uint256 n) external pure returns (uint256) {
        uint256 c = 1;
        for (uint256 i = 1; i <= n; i++) {
            c = c * 2 * (2 * i - 1) / (i + 1);
        }
        return c;
    }
}"""

SRC_CATALAN_CAP = """pragma solidity 0.8.24;
contract CatalanCapped {
    error TooLarge(uint256 n);
    function catalan(uint256 n) external pure returns (uint256) {
        if (n > 20) revert TooLarge(n);
        uint256[] memory c = new uint256[](n + 1);
        c[0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            uint256 s = 0;
            for (uint256 j = 0; j < i; j++) s += c[j] * c[i - 1 - j];
            c[i] = s;
        }
        return c[n];
    }
}"""

SRC_PART = """pragma solidity 0.8.28;
contract Partitions {
    function p(uint256 n) external pure returns (uint256) {
        uint256[] memory dp = new uint256[](n + 1);
        dp[0] = 1;
        for (uint256 k = 1; k <= n; k++) {
            for (uint256 i = k; i <= n; i++) {
                dp[i] += dp[i - k];
            }
        }
        return dp[n];
    }
}"""

SRC_PART_MAX = """pragma solidity 0.8.19;
contract PartitionsMax {
    // partitions of n into parts <= m
    function p(uint256 n, uint256 m) external pure returns (uint256) {
        uint256[] memory dp = new uint256[](n + 1);
        dp[0] = 1;
        for (uint256 k = 1; k <= m; k++) {
            for (uint256 i = k; i <= n; i++) {
                dp[i] += dp[i - k];
            }
        }
        return dp[n];
    }
}"""

SRC_PART_K = """pragma solidity 0.8.24;
contract PartitionsK {
    // partitions of n into exactly k positive parts
    function p(uint256 n, uint256 k) external pure returns (uint256) {
        if (k == 0) return n == 0 ? 1 : 0;
        if (k > n) return 0;
        uint256[][] memory dp = new uint256[][](n + 1);
        for (uint256 i = 0; i <= n; i++) dp[i] = new uint256[](k + 1);
        dp[0][0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            for (uint256 j = 1; j <= k; j++) {
                uint256 v = dp[i - 1][j - 1];
                if (i >= j) v += dp[i - j][j];
                dp[i][j] = v;
            }
        }
        return dp[n][k];
    }
}"""

SRC_BELL = """pragma solidity 0.8.24;
contract Bell {
    function bell(uint256 n) external pure returns (uint256) {
        if (n == 0) return 1;
        uint256[] memory row = new uint256[](1);
        row[0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            uint256[] memory nxt = new uint256[](row.length + 1);
            nxt[0] = row[row.length - 1];
            for (uint256 j = 0; j < row.length; j++) {
                nxt[j + 1] = nxt[j] + row[j];
            }
            row = nxt;
        }
        return row[0];
    }
}"""

SRC_BELL_STIRLING = """pragma solidity 0.8.28;
contract BellStirling {
    // B(n) = sum_{k=0..n} S(n,k), Stirling 2nd kind
    function bell(uint256 n) external pure returns (uint256) {
        uint256[] memory prev = new uint256[](n + 1);
        prev[0] = 1; // S(0,0)=1
        for (uint256 i = 1; i <= n; i++) {
            uint256[] memory cur = new uint256[](n + 1);
            for (uint256 k = 1; k <= i; k++) {
                cur[k] = k * prev[k] + prev[k - 1];
            }
            prev = cur;
        }
        uint256 s = 0;
        for (uint256 k = 0; k <= n; k++) s += prev[k];
        return s;
    }
}"""

SRC_BELL_U64 = """pragma solidity 0.8.24;
contract BellU64 {
    // checked uint64 accumulation: reverts (overflow) once B(n) exceeds 2^64-1
    function bell(uint256 n) external pure returns (uint64) {
        if (n == 0) return 1;
        uint64[] memory row = new uint64[](1);
        row[0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            uint64[] memory nxt = new uint64[](row.length + 1);
            nxt[0] = row[row.length - 1];
            for (uint256 j = 0; j < row.length; j++) {
                nxt[j + 1] = nxt[j] + row[j];
            }
            row = nxt;
        }
        return row[0];
    }
}"""

SRC_SEQ = """pragma solidity 0.8.28;
contract SeqSelector {
    error BadKind();
    // which: 0=catalan, 1=partitions, 2=bell
    function value(uint8 which, uint256 n) external pure returns (uint256) {
        if (which == 0) return _cat(n);
        if (which == 1) return _part(n);
        if (which == 2) return _bell(n);
        revert BadKind();
    }
    function _cat(uint256 n) internal pure returns (uint256) {
        uint256 c = 1;
        for (uint256 i = 1; i <= n; i++) c = c * 2 * (2 * i - 1) / (i + 1);
        return c;
    }
    function _part(uint256 n) internal pure returns (uint256) {
        uint256[] memory dp = new uint256[](n + 1);
        dp[0] = 1;
        for (uint256 k = 1; k <= n; k++)
            for (uint256 i = k; i <= n; i++) dp[i] += dp[i - k];
        return dp[n];
    }
    function _bell(uint256 n) internal pure returns (uint256) {
        if (n == 0) return 1;
        uint256[] memory row = new uint256[](1);
        row[0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            uint256[] memory nxt = new uint256[](row.length + 1);
            nxt[0] = row[row.length - 1];
            for (uint256 j = 0; j < row.length; j++) nxt[j + 1] = nxt[j] + row[j];
            row = nxt;
        }
        return row[0];
    }
}"""

SRC_STORED = """pragma solidity 0.8.24;
contract StoredCatalan {
    uint256[] public table;
    constructor(uint256 n) {
        uint256[] memory c = new uint256[](n + 1);
        c[0] = 1;
        for (uint256 i = 1; i <= n; i++) {
            uint256 s = 0;
            for (uint256 j = 0; j < i; j++) s += c[j] * c[i - 1 - j];
            c[i] = s;
        }
        table = c;
    }
    function getAt(uint256 i) external view returns (uint256) { return table[i]; }
}"""

SRC_PART_BYTES32 = """pragma solidity 0.8.19;
contract PartitionsBytes32 {
    function p(uint256 n) external pure returns (bytes32) {
        uint256[] memory dp = new uint256[](n + 1);
        dp[0] = 1;
        for (uint256 k = 1; k <= n; k++)
            for (uint256 i = k; i <= n; i++) dp[i] += dp[i - k];
        return bytes32(dp[n]);
    }
}"""

SRC_IS_CATALAN = """pragma solidity 0.8.28;
contract IsCatalan {
    // true iff x equals C(k) for some k with C(k) <= x (bounded scan)
    function isCatalan(uint256 x) external pure returns (bool) {
        uint256 c = 1;
        if (x == 1) return true;
        for (uint256 i = 1; i <= 40; i++) {
            c = c * 2 * (2 * i - 1) / (i + 1);
            if (c == x) return true;
            if (c > x) return false;
        }
        return false;
    }
}"""

SRC_PART_REQUIRE = """pragma solidity 0.7.6;
contract PartitionsLimited {
    function p(uint256 n) external pure returns (uint256) {
        require(n <= 60, "n too large");
        uint256[] memory dp = new uint256[](n + 1);
        dp[0] = 1;
        for (uint256 k = 1; k <= n; k++) {
            for (uint256 i = k; i <= n; i++) {
                dp[i] += dp[i - k];
            }
        }
        return dp[n];
    }
}"""

SRC_CAT6 = """pragma solidity 0.6.12;
contract CatalanOld {
    function catalan(uint256 n) external pure returns (uint256) {
        uint256 c = 1;
        for (uint256 i = 1; i <= n; i++) {
            c = c * 2 * (2 * i - 1) / (i + 1);
        }
        return c;
    }
}"""

specs = []

def add(solc, runs, src, contract, sig, args_hex, qkind, claimed, split,
        reasoning, cargs="", setup=None, caller=None):
    call = {"sig": sig, "args_hex": args_hex}
    if caller is not None:
        call["caller"] = caller
    spec = {
        "solc_version": solc, "optimizer_runs": runs, "source": src,
        "contract": contract, "constructor_args_hex": cargs, "call": call,
        "question_kind": qkind, "claimed_answer": claimed, "split": split,
        "reasoning": reasoning,
    }
    if setup:
        spec["setup_calls"] = setup
    specs.append(spec)

# --- Catalan DP (train n) ---
for n in [0, 1, 2, 3, 5, 7, 9, 12, 15, 18]:
    add("0.8.24", 200, SRC_CATALAN_DP, "CatalanDP", "catalan(uint256)", "0x" + w(n),
        "return", word32(catalan(n)), "train",
        f"Catalan DP convolution C(i)=sum_j C(j)C(i-1-j). C({n})={catalan(n)}.")
# eval disjoint n
for n in [4, 11, 17]:
    add("0.8.24", 200, SRC_CATALAN_DP, "CatalanDP", "catalan(uint256)", "0x" + w(n),
        "return", word32(catalan(n)), "eval",
        f"Catalan DP convolution. C({n})={catalan(n)}.")

# --- Catalan multiplicative ---
for n in [6, 8, 10, 14, 20, 25]:
    add("0.8.19", None, SRC_CATALAN_MUL, "CatalanMul", "catalan(uint256)", "0x" + w(n),
        "return", word32(catalan(n)), "train",
        f"Multiplicative recurrence C(n)=C(n-1)*2*(2n-1)/(n+1), exact. C({n})={catalan(n)}.")
for n in [13, 22]:
    add("0.8.19", None, SRC_CATALAN_MUL, "CatalanMul", "catalan(uint256)", "0x" + w(n),
        "return", word32(catalan(n)), "eval",
        f"Multiplicative Catalan recurrence. C({n})={catalan(n)}.")

# --- solc 0.6.12 Catalan ---
for n in [7, 16]:
    add("0.6.12", 200, SRC_CAT6, "CatalanOld", "catalan(uint256)", "0x" + w(n),
        "return", word32(catalan(n)), "train",
        f"Legacy-solc multiplicative Catalan. C({n})={catalan(n)}.")

# --- Partitions coin-change ---
for n in [0, 4, 10, 20, 30, 40, 50]:
    add("0.8.28", 200, SRC_PART, "Partitions", "p(uint256)", "0x" + w(n),
        "return", word32(partitions(n)), "train",
        f"Unrestricted partition count via coin-change DP over parts 1..n. p({n})={partitions(n)}.")
for n in [25, 45]:
    add("0.8.28", 200, SRC_PART, "Partitions", "p(uint256)", "0x" + w(n),
        "return", word32(partitions(n)), "eval",
        f"Partition count coin-change DP. p({n})={partitions(n)}.")

# --- Partitions bytes32 ---
for n in [15, 35]:
    add("0.8.19", None, SRC_PART_BYTES32, "PartitionsBytes32", "p(uint256)", "0x" + w(n),
        "return", word32(partitions(n)), "train",
        f"Partition count returned as bytes32(p(n)). p({n})={partitions(n)}.")

# --- Partitions into parts <= m ---
for (n, m) in [(10, 3), (20, 5), (30, 7), (15, 4), (50, 10)]:
    val = partitions_max(n, m)
    add("0.8.19", 200, SRC_PART_MAX, "PartitionsMax", "p(uint256,uint256)",
        "0x" + w(n) + w(m), "return", word32(val), "train",
        f"Partitions of {n} into parts <= {m} via bounded coin-change over 1..{m}. = {val}.")
for (n, m) in [(25, 6), (40, 8)]:
    val = partitions_max(n, m)
    add("0.8.19", 200, SRC_PART_MAX, "PartitionsMax", "p(uint256,uint256)",
        "0x" + w(n) + w(m), "return", word32(val), "eval",
        f"Partitions of {n} into parts <= {m}. = {val}.")

# --- Partitions into exactly k parts ---
for (n, k) in [(10, 3), (12, 4), (20, 5), (8, 2), (15, 6)]:
    val = partitions_exactly_k(n, k)
    add("0.8.24", 200, SRC_PART_K, "PartitionsK", "p(uint256,uint256)",
        "0x" + w(n) + w(k), "return", word32(val), "train",
        f"Partitions of {n} into exactly {k} positive parts, DP p(i,j)=p(i-1,j-1)+p(i-j,j). = {val}.")
for (n, k) in [(18, 4), (14, 3)]:
    val = partitions_exactly_k(n, k)
    add("0.8.24", 200, SRC_PART_K, "PartitionsK", "p(uint256,uint256)",
        "0x" + w(n) + w(k), "return", word32(val), "eval",
        f"Partitions of {n} into exactly {k} parts. = {val}.")

# --- Bell triangle ---
for n in [0, 3, 6, 10, 15, 20]:
    add("0.8.24", 200, SRC_BELL, "Bell", "bell(uint256)", "0x" + w(n),
        "return", word32(bell(n)), "train",
        f"Bell number via Bell triangle. B({n})={bell(n)}.")
for n in [8, 18]:
    add("0.8.24", 200, SRC_BELL, "Bell", "bell(uint256)", "0x" + w(n),
        "return", word32(bell(n)), "eval",
        f"Bell number via Bell triangle. B({n})={bell(n)}.")

# --- Bell via Stirling ---
for n in [5, 11, 16, 22]:
    add("0.8.28", 200, SRC_BELL_STIRLING, "BellStirling", "bell(uint256)", "0x" + w(n),
        "return", word32(bell(n)), "train",
        f"Bell number as sum of Stirling2(n,k). B({n})={bell(n)}.")
for n in [13]:
    add("0.8.28", 200, SRC_BELL_STIRLING, "BellStirling", "bell(uint256)", "0x" + w(n),
        "return", word32(bell(n)), "eval",
        f"Bell as sum of Stirling second-kind numbers. B({n})={bell(n)}.")

# --- SeqSelector (uint8 which, uint256 n) ---
for (which, n, fn) in [(0, 12, catalan), (1, 35, partitions), (2, 12, bell)]:
    val = fn(n)
    add("0.8.28", 200, SRC_SEQ, "SeqSelector", "value(uint8,uint256)",
        "0x" + w(which) + w(n), "return", word32(val), "train",
        f"Selector which={which} n={n} -> {'catalan' if which==0 else 'partitions' if which==1 else 'bell'} = {val}.")
add("0.8.28", 200, SRC_SEQ, "SeqSelector", "value(uint8,uint256)",
    "0x" + w(2) + w(9), "return", word32(bell(9)), "eval",
    f"Selector which=2 n=9 -> bell = {bell(9)}.")

# --- StoredCatalan constructor-seeds table C(0..19); getAt(i) reads storage ---
for i in [2, 7, 11, 16, 19]:
    add("0.8.24", 200, SRC_STORED, "StoredCatalan", "getAt(uint256)", "0x" + w(i),
        "return", word32(catalan(i)), "train",
        f"Constructor fills table with C(0..19); getAt({i}) reads stored C({i})={catalan(i)}.",
        cargs="0x" + w(19))
for i in [5, 13]:
    add("0.8.24", 200, SRC_STORED, "StoredCatalan", "getAt(uint256)", "0x" + w(i),
        "return", word32(catalan(i)), "eval",
        f"getAt({i}) reads constructor-stored C({i})={catalan(i)}.",
        cargs="0x" + w(19))

# ---- REVERT specs (half revert / half succeed) ----
# CatalanCapped: n<=20 succeeds, n>20 reverts
for n in [5, 20]:
    add("0.8.24", 200, SRC_CATALAN_CAP, "CatalanCapped", "catalan(uint256)", "0x" + w(n),
        "revert", "succeeds", "train",
        f"Cap allows n<=20; n={n} within cap so the call succeeds.")
for n in [21, 30]:
    add("0.8.24", 200, SRC_CATALAN_CAP, "CatalanCapped", "catalan(uint256)", "0x" + w(n),
        "revert", "reverts", "train",
        f"Cap reverts with TooLarge when n>20; n={n} exceeds it.")
add("0.8.24", 200, SRC_CATALAN_CAP, "CatalanCapped", "catalan(uint256)", "0x" + w(0),
    "revert", "succeeds", "eval", "n=0 within cap, succeeds.")
add("0.8.24", 200, SRC_CATALAN_CAP, "CatalanCapped", "catalan(uint256)", "0x" + w(50),
    "revert", "reverts", "eval", "n=50 exceeds cap 20, reverts.")

# PartitionsLimited require(n<=60)
for n in [40, 60]:
    add("0.7.6", 200, SRC_PART_REQUIRE, "PartitionsLimited", "p(uint256)", "0x" + w(n),
        "revert", "succeeds", "train", f"require(n<=60); n={n} passes, succeeds.")
for n in [61, 100]:
    add("0.7.6", 200, SRC_PART_REQUIRE, "PartitionsLimited", "p(uint256)", "0x" + w(n),
        "revert", "reverts", "train", f"require(n<=60) fails for n={n}, reverts.")

# BellU64 overflow: succeeds iff B(n) <= 2^64-1
for n in [5, 10, 20, 25]:
    ok = bell(n + 1) <= U64_MAX
    add("0.8.24", 200, SRC_BELL_U64, "BellU64", "bell(uint256)", "0x" + w(n),
        "revert", "succeeds" if ok else "reverts", "train",
        f"uint64-checked Bell; B({n})={bell(n)} {'<=' if ok else '>'} 2^64-1 so {'no overflow' if ok else 'overflow revert'}.")
for n in [26, 30]:
    ok = bell(n + 1) <= U64_MAX
    add("0.8.24", 200, SRC_BELL_U64, "BellU64", "bell(uint256)", "0x" + w(n),
        "revert", "succeeds" if ok else "reverts", "train",
        f"uint64-checked Bell; B({n})={bell(n)} exceeds 2^64-1 -> overflow revert.")
for n in [24, 27]:
    ok = bell(n + 1) <= U64_MAX
    add("0.8.24", 200, SRC_BELL_U64, "BellU64", "bell(uint256)", "0x" + w(n),
        "revert", "succeeds" if ok else "reverts", "eval",
        f"uint64-checked Bell n={n}: B(n)={bell(n)}, {'fits' if ok else 'overflows'}.")

# SeqSelector bad kind reverts
add("0.8.28", 200, SRC_SEQ, "SeqSelector", "value(uint8,uint256)",
    "0x" + w(3) + w(5), "revert", "reverts", "train", "which=3 is invalid -> BadKind revert.")
add("0.8.28", 200, SRC_SEQ, "SeqSelector", "value(uint8,uint256)",
    "0x" + w(0) + w(5), "revert", "succeeds", "train", "which=0 valid -> catalan computed, succeeds.")

# ---- return-type bool: IsCatalan ----
for (x, exp) in [(14, True), (42, True), (100, False), (429, True), (430, False)]:
    add("0.8.28", 200, SRC_IS_CATALAN, "IsCatalan", "isCatalan(uint256)", "0x" + w(x),
        "return", boolword(exp), "train",
        f"Scan Catalan numbers; {x} {'is' if exp else 'is not'} a Catalan number.")
for (x, exp) in [(1, True), (16796, True), (16795, False)]:
    add("0.8.28", 200, SRC_IS_CATALAN, "IsCatalan", "isCatalan(uint256)", "0x" + w(x),
        "return", boolword(exp), "eval",
        f"{x} {'is' if exp else 'is not'} Catalan.")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("".join(json.dumps(s) + "\n" for s in specs))
tr = sum(1 for s in specs if s["split"] == "train")
ev = sum(1 for s in specs if s["split"] == "eval")
print(f"wrote {len(specs)} specs: train={tr} eval={ev} -> {OUT}")
