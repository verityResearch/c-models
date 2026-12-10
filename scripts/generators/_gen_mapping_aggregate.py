#!/usr/bin/env python3
"""Generate mapping-aggregate smart_contract specs with Python-computed answers.

Theme: constructor seeds a mapping over known keys; a view returns sum/count/max
(and friends) over those keys. Answers are computed here so predictions match the
pinned-EVM oracle, which remains the authority.
"""
import json
from pathlib import Path

OUT = Path("/home/user/cmqwen-families-new/coop-sc-author-r2/mapping-aggregate/specs.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

MASK = (1 << 256) - 1
VERSIONS = ["0.7.6", "0.8.19", "0.8.24", "0.8.28"]


def word_uint(v):
    return "0x" + format(v & MASK, "064x")


def word_int(v):
    return "0x" + format(v & MASK, "064x")


def word_bool(b):
    return "0x" + format(1 if b else 0, "064x")


def word_addr(a):
    return "0x" + format(int(a, 16) & MASK, "064x")


def arg(v):
    return format(v & MASK, "064x")


specs = []


def add(spec):
    specs.append(spec)


def pragma_for(ver):
    return "^0.8.0" if ver.startswith("0.8") else ("^0.7.0" if ver.startswith("0.7") else "^0.6.0")


# ----------------------------------------------------------------------------
# Template A: uint256 mapping, mode-selected aggregate (sum/count/max/min)
# ----------------------------------------------------------------------------
def tmpl_A(name, ver, pairs, mode, split, revert_q=False):
    sets = "".join(f"        _s({k},{v});\n" for k, v in pairs)
    src = f"""pragma solidity {pragma_for(ver)};

contract {name} {{
    mapping(uint256 => uint256) private bal;
    uint256[] private keys;

    constructor() {{
{sets}    }}

    function _s(uint256 k, uint256 v) private {{
        bal[k] = v;
        keys.push(k);
    }}

    function f{name}(uint256 mode) external view returns (uint256) {{
        uint256 n = keys.length;
        if (mode == 0) {{
            uint256 s = 0;
            for (uint256 i = 0; i < n; i++) s += bal[keys[i]];
            return s;
        }}
        if (mode == 1) return n;
        if (mode == 2) {{
            uint256 mx = 0;
            for (uint256 i = 0; i < n; i++) {{ uint256 x = bal[keys[i]]; if (x > mx) mx = x; }}
            return mx;
        }}
        if (mode == 3) {{
            uint256 mn = type(uint256).max;
            for (uint256 i = 0; i < n; i++) {{ uint256 x = bal[keys[i]]; if (x < mn) mn = x; }}
            return mn;
        }}
        revert("bad mode");
    }}
}}
"""
    vals = [v for _, v in pairs]
    if revert_q:
        ans = "succeeds" if mode in (0, 1, 2, 3) else "reverts"
        qk = "revert"
    else:
        r = sum(vals) if mode == 0 else len(pairs) if mode == 1 else max(vals) if mode == 2 else min(vals)
        ans = word_uint(r)
        qk = "return"
    sel = {0: "sum", 1: "count", 2: "max", 3: "min"}.get(mode, "invalid->revert")
    tail = "Invalid modes revert." if revert_q else str(
        sum(vals) if mode == 0 else len(pairs) if mode == 1 else max(vals) if mode == 2 else min(vals))
    reason = f"keys seeded with values {vals}; mode={mode} selects {sel}. {tail}"
    return {"solc_version": ver, "optimizer_runs": 200, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(mode)},
            "question_kind": qk, "claimed_answer": ans, "split": split, "reasoning": reason}


# ----------------------------------------------------------------------------
# Template B: count of keys whose value >= threshold (param is threshold)
# ----------------------------------------------------------------------------
def tmpl_B(name, ver, pairs, thr, split):
    sets = "".join(f"        _s({k},{v});\n" for k, v in pairs)
    src = f"""pragma solidity {pragma_for(ver)};

contract {name} {{
    mapping(uint256 => uint256) private score;
    uint256[] private ids;

    constructor() {{
{sets}    }}

    function _s(uint256 k, uint256 v) private {{
        score[k] = v;
        ids.push(k);
    }}

    function f{name}(uint256 threshold) external view returns (uint256) {{
        uint256 c = 0;
        for (uint256 i = 0; i < ids.length; i++) {{
            if (score[ids[i]] >= threshold) c++;
        }}
        return c;
    }}
}}
"""
    r = sum(1 for _, v in pairs if v >= thr)
    reason = f"values {[v for _,v in pairs]}; count with value >= {thr}. {r}"
    return {"solc_version": ver, "optimizer_runs": None, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(thr)},
            "question_kind": "return", "claimed_answer": word_uint(r), "split": split, "reasoning": reason}


# ----------------------------------------------------------------------------
# Template C: address mapping -> sum/count/max ; returns uint128
# ----------------------------------------------------------------------------
def tmpl_C(name, ver, addr_pairs, mode, split):
    sets = "".join(f"        _s({a},{v});\n" for a, v in addr_pairs)
    src = f"""pragma solidity {pragma_for(ver)};

contract {name} {{
    mapping(address => uint256) private bal;
    address[] private holders;

    constructor() {{
{sets}    }}

    function _s(address a, uint256 v) private {{
        bal[a] = v;
        holders.push(a);
    }}

    function f{name}(uint256 mode) external view returns (uint128) {{
        if (mode == 0) {{
            uint256 s = 0;
            for (uint256 i = 0; i < holders.length; i++) s += bal[holders[i]];
            return uint128(s);
        }}
        if (mode == 1) return uint128(holders.length);
        uint256 mx = 0;
        for (uint256 i = 0; i < holders.length; i++) {{ uint256 x = bal[holders[i]]; if (x > mx) mx = x; }}
        return uint128(mx);
    }}
}}
"""
    vals = [v for _, v in addr_pairs]
    r = sum(vals) if mode == 0 else len(addr_pairs) if mode == 1 else max(vals)
    sel = {0: "sum", 1: "count"}.get(mode, "max")
    reason = f"holder balances {vals}; mode={mode} -> {sel} cast to uint128. {r}"
    return {"solc_version": ver, "optimizer_runs": 200, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(mode)},
            "question_kind": "return", "claimed_answer": word_uint(r), "split": split, "reasoning": reason}


# ----------------------------------------------------------------------------
# Template D: int256 mapping, signed sum (0) / max (1) / min (2)
# ----------------------------------------------------------------------------
def tmpl_D(name, ver, pairs, mode, split):
    sets = "".join(f"        _s({k},{v});\n" for k, v in pairs)
    src = f"""pragma solidity ^0.8.0;

contract {name} {{
    mapping(uint256 => int256) private t;
    uint256[] private keys;

    constructor() {{
{sets}    }}

    function _s(uint256 k, int256 v) private {{
        t[k] = v;
        keys.push(k);
    }}

    function f{name}(uint256 mode) external view returns (int256) {{
        uint256 n = keys.length;
        if (mode == 0) {{
            int256 s = 0;
            for (uint256 i = 0; i < n; i++) s += t[keys[i]];
            return s;
        }}
        if (mode == 1) {{
            int256 mx = type(int256).min;
            for (uint256 i = 0; i < n; i++) {{ int256 x = t[keys[i]]; if (x > mx) mx = x; }}
            return mx;
        }}
        int256 mn = type(int256).max;
        for (uint256 i = 0; i < n; i++) {{ int256 x = t[keys[i]]; if (x < mn) mn = x; }}
        return mn;
    }}
}}
"""
    vals = [v for _, v in pairs]
    r = sum(vals) if mode == 0 else max(vals) if mode == 1 else min(vals)
    sel = {0: "sum", 1: "max"}.get(mode, "min")
    reason = f"signed values {vals}; mode={mode} -> {sel}. {r}"
    return {"solc_version": ver, "optimizer_runs": 200, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(mode)},
            "question_kind": "return", "claimed_answer": word_int(r), "split": split, "reasoning": reason}


# ----------------------------------------------------------------------------
# Template E: sum exceeds threshold -> bool
# ----------------------------------------------------------------------------
def tmpl_E(name, ver, pairs, thr, split):
    sets = "".join(f"        _s({k},{v});\n" for k, v in pairs)
    src = f"""pragma solidity {pragma_for(ver)};

contract {name} {{
    mapping(uint256 => uint256) private bal;
    uint256[] private keys;

    constructor() {{
{sets}    }}

    function _s(uint256 k, uint256 v) private {{
        bal[k] = v;
        keys.push(k);
    }}

    function f{name}(uint256 threshold) external view returns (bool) {{
        uint256 s = 0;
        for (uint256 i = 0; i < keys.length; i++) s += bal[keys[i]];
        return s > threshold;
    }}
}}
"""
    total = sum(v for _, v in pairs)
    r = total > thr
    reason = f"sum of values = {total}; compare > {thr}. {'true' if r else 'false'}"
    return {"solc_version": ver, "optimizer_runs": None, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(thr)},
            "question_kind": "return", "claimed_answer": word_bool(r), "split": split, "reasoning": reason}


# ----------------------------------------------------------------------------
# Template F: argmax -> returns address of holder with max balance
# ----------------------------------------------------------------------------
def tmpl_F(name, ver, addr_pairs, split):
    sets = "".join(f"        _s({a},{v});\n" for a, v in addr_pairs)
    src = f"""pragma solidity {pragma_for(ver)};

contract {name} {{
    mapping(address => uint256) private bal;
    address[] private holders;

    constructor() {{
{sets}    }}

    function _s(address a, uint256 v) private {{
        bal[a] = v;
        holders.push(a);
    }}

    function f{name}(uint256) external view returns (address) {{
        address best = address(0);
        uint256 mx = 0;
        for (uint256 i = 0; i < holders.length; i++) {{
            uint256 x = bal[holders[i]];
            if (x > mx) {{ mx = x; best = holders[i]; }}
        }}
        return best;
    }}
}}
"""
    best = "0x0000000000000000000000000000000000000000"
    mx = 0
    for a, v in addr_pairs:
        if v > mx:
            mx = v
            best = a
    reason = f"balances {[v for _,v in addr_pairs]}; first holder reaching strict max {mx} is {best}. {best}"
    return {"solc_version": ver, "optimizer_runs": 200, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(0)},
            "question_kind": "return", "claimed_answer": word_addr(best), "split": split, "reasoning": reason}


# ----------------------------------------------------------------------------
# Template G: integer average (mode 0) / range (1); invalid mode reverts
# ----------------------------------------------------------------------------
def tmpl_G(name, ver, pairs, split, revert_q=False, bad=False):
    sets = "".join(f"        _s({k},{v});\n" for k, v in pairs)
    src = f"""pragma solidity {pragma_for(ver)};

contract {name} {{
    mapping(uint256 => uint256) private bal;
    uint256[] private keys;

    constructor() {{
{sets}    }}

    function _s(uint256 k, uint256 v) private {{
        bal[k] = v;
        keys.push(k);
    }}

    function f{name}(uint256 mode) external view returns (uint256) {{
        uint256 n = keys.length;
        uint256 s = 0;
        uint256 mx = 0;
        uint256 mn = type(uint256).max;
        for (uint256 i = 0; i < n; i++) {{
            uint256 x = bal[keys[i]];
            s += x;
            if (x > mx) mx = x;
            if (x < mn) mn = x;
        }}
        if (mode == 0) return s / n;
        if (mode == 1) return mx - mn;
        revert("bad mode");
    }}
}}
"""
    vals = [v for _, v in pairs]
    if revert_q:
        callmode = 9 if bad else 0
        ans = "reverts" if bad else "succeeds"
        qk = "revert"
        reason = f"values {vals}; mode={callmode} -> {'invalid mode reverts' if bad else 'integer average'}."
    else:
        callmode = 0
        r = sum(vals) // len(vals)
        ans = word_uint(r)
        qk = "return"
        reason = f"values {vals}; mode=0 -> integer average floor(sum/n). {r}"
    return {"solc_version": ver, "optimizer_runs": 200, "source": src, "contract": name,
            "constructor_args_hex": "", "call": {"sig": f"f{name}(uint256)", "args_hex": "0x" + arg(callmode)},
            "question_kind": qk, "claimed_answer": ans, "split": split, "reasoning": reason}


# ============================ build the corpus ==============================
ADDRS = [
    "0x1111111111111111111111111111111111111111",
    "0x2222222222222222222222222222222222222222",
    "0x3333333333333333333333333333333333333333",
    "0x4444444444444444444444444444444444444444",
    "0x5555555555555555555555555555555555555555",
    "0x6666666666666666666666666666666666666666",
]

A_sets = [
    [(3, 100), (7, 50), (9, 250)],
    [(1, 10), (2, 20), (4, 40), (8, 80)],
    [(5, 5), (6, 7), (11, 3), (13, 9), (17, 1)],
    [(100, 1000), (200, 1), (300, 999)],
    [(42, 7), (43, 7), (44, 7)],
    [(2, 300), (4, 150), (6, 600), (8, 75)],
]
vi = 0
ci = 0
for pairs in A_sets:
    for mode in (0, 1, 2, 3):
        add(tmpl_A(f"AggA{ci}", VERSIONS[vi % len(VERSIONS)], pairs, mode, "train"))
        vi += 1
        ci += 1

B_sets = [
    ([(1, 10), (2, 50), (3, 90), (4, 30)], 40),
    ([(1, 5), (2, 5), (3, 5)], 5),
    ([(10, 100), (20, 200), (30, 50), (40, 400)], 150),
    ([(7, 3), (8, 9), (9, 12), (10, 1)], 10),
]
for i, (pairs, thr) in enumerate(B_sets):
    add(tmpl_B(f"CountB{i}", VERSIONS[i % len(VERSIONS)], pairs, thr, "train"))

C_sets = [
    ([(ADDRS[0], 100), (ADDRS[1], 250), (ADDRS[2], 50)], 0),
    ([(ADDRS[0], 100), (ADDRS[1], 250), (ADDRS[2], 50)], 1),
    ([(ADDRS[0], 100), (ADDRS[1], 250), (ADDRS[2], 50)], 2),
    ([(ADDRS[3], 7), (ADDRS[4], 999), (ADDRS[0], 12)], 2),
]
for i, (ap, mode) in enumerate(C_sets):
    add(tmpl_C(f"HoldC{i}", VERSIONS[(i + 2) % len(VERSIONS)], ap, mode, "train"))

D_sets = [
    ([(1, 10), (2, -5), (3, 7)], 0),
    ([(1, -10), (2, -5), (3, -7)], 1),
    ([(1, -10), (2, -5), (3, -7)], 2),
    ([(1, 100), (2, -200), (3, 50)], 0),
]
for i, (pairs, mode) in enumerate(D_sets):
    add(tmpl_D(f"SignD{i}", "0.8.24", pairs, mode, "train"))

E_sets = [
    ([(1, 10), (2, 20), (3, 30)], 50),
    ([(1, 10), (2, 20), (3, 30)], 60),
    ([(1, 5), (2, 5)], 9),
]
for i, (pairs, thr) in enumerate(E_sets):
    add(tmpl_E(f"BoolE{i}", VERSIONS[(i + 1) % len(VERSIONS)], pairs, thr, "train"))

F_sets = [
    [(ADDRS[0], 100), (ADDRS[1], 300), (ADDRS[2], 200)],
    [(ADDRS[3], 5), (ADDRS[4], 5), (ADDRS[0], 4)],
    [(ADDRS[1], 10), (ADDRS[2], 40), (ADDRS[3], 40)],
]
for i, ap in enumerate(F_sets):
    add(tmpl_F(f"RichF{i}", VERSIONS[(i + 3) % len(VERSIONS)], ap, "train"))

add(tmpl_G("StatG0", "0.8.19", [(1, 10), (2, 20), (3, 33)], "train"))
add(tmpl_G("StatG1", "0.8.28", [(1, 7), (2, 7), (3, 7), (4, 7)], "train"))

add(tmpl_A("RevA0", "0.8.24", [(1, 10), (2, 20)], 7, "train", revert_q=True))
add(tmpl_A("RevA1", "0.8.24", [(1, 10), (2, 20)], 2, "train", revert_q=True))
add(tmpl_A("RevA2", "0.7.6", [(3, 1), (4, 2), (5, 3)], 9, "train", revert_q=True))
add(tmpl_A("RevA3", "0.7.6", [(3, 1), (4, 2), (5, 3)], 0, "train", revert_q=True))
add(tmpl_G("RevG0", "0.8.19", [(1, 10), (2, 20)], "train", revert_q=True, bad=True))
add(tmpl_G("RevG1", "0.8.19", [(1, 10), (2, 20)], "train", revert_q=True, bad=False))

# ============================ EVAL (disjoint) ===============================
add(tmpl_A("EvA0", "0.8.28", [(21, 11), (22, 22), (23, 333)], 0, "eval"))
add(tmpl_A("EvA1", "0.8.19", [(21, 11), (22, 22), (23, 333)], 2, "eval"))
add(tmpl_A("EvA2", "0.7.6", [(31, 9), (32, 8), (33, 7), (34, 6)], 1, "eval"))
add(tmpl_A("EvA3", "0.8.24", [(31, 9), (32, 8), (33, 7), (34, 6)], 3, "eval"))
add(tmpl_B("EvB0", "0.8.19", [(50, 500), (51, 5), (52, 55)], 50, "eval"))
add(tmpl_B("EvB1", "0.7.6", [(60, 1), (61, 2), (62, 3), (63, 4)], 3, "eval"))
add(tmpl_C("EvC0", "0.8.28", [(ADDRS[5], 70), (ADDRS[0], 30), (ADDRS[2], 70)], 0, "eval"))
add(tmpl_D("EvD0", "0.8.24", [(90, -1), (91, -2), (92, 50)], 0, "eval"))
add(tmpl_E("EvE0", "0.8.19", [(70, 15), (71, 15), (72, 15)], 44, "eval"))
add(tmpl_F("EvF0", "0.8.28", [(ADDRS[5], 88), (ADDRS[0], 12), (ADDRS[1], 90)], "eval"))
add(tmpl_G("EvG0", "0.8.24", [(80, 21), (81, 22), (82, 23)], "eval"))
add(tmpl_A("EvRev0", "0.8.28", [(99, 1), (98, 2)], 6, "eval", revert_q=True))

with OUT.open("w") as f:
    for s in specs:
        f.write(json.dumps(s) + "\n")
print(f"wrote {len(specs)} specs to {OUT}")
