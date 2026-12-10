#!/usr/bin/env python3
"""Generate boollogic specs.jsonl with correct ABI encoding + predicted answers."""
import json, os

OUT = "/home/user/cmqwen-families-new/coop-sc-author-r1/boollogic/specs.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def w(n):            # uint256 word
    return "%064x" % (n & (2**256 - 1))
def args(*xs):
    return "0x" + "".join(w(x) for x in xs)
def boolret(b):
    return "0x" + w(1 if b else 0)
def uintret(n):
    return "0x" + w(n)
def addrret(a):      # a is int
    return "0x" + w(a)

specs = []

def add(ver, src, contract, sig, a_hex, qk, ans, split, reasoning, cargs=""):
    specs.append({
        "solc_version": ver, "optimizer_runs": 200,
        "source": src, "contract": contract,
        "constructor_args_hex": cargs,
        "call": {"sig": sig, "args_hex": a_hex},
        "question_kind": qk, "claimed_answer": ans,
        "split": split, "reasoning": reasoning,
    })

def P(name, body_ret, ver="0.8.24"):
    return (f"// SPDX-License-Identifier: MIT\npragma solidity ^{ver.rsplit('.',1)[0]}.0;\n"
            f"contract {name} {{\n{body_ret}\n}}\n")

# 1 less-than
add("0.8.24", P("Lt","    function f(uint256 x) external pure returns (bool) { return x < 100; }"),
    "Lt","f(uint256)",args(42),"return",boolret(42<100),"train","x=42, 42<100 holds, so true.")
# 2 less-than false
add("0.8.19", P("Lt2","    function f(uint256 x) external pure returns (bool) { return x < 100; }","0.8.19"),
    "Lt2","f(uint256)",args(100),"return",boolret(100<100),"train","x=100, 100<100 is false.")
# 3 <=
add("0.8.24", P("Le","    function f(uint256 x) external pure returns (bool) { return x <= 50; }"),
    "Le","f(uint256)",args(50),"return",boolret(50<=50),"train","x=50, 50<=50 true.")
# 4 ==
add("0.7.6", "// SPDX-License-Identifier: MIT\npragma solidity ^0.7.0;\ncontract Eq { function f(uint256 x) external pure returns (bool) { return x == 42; } }\n",
    "Eq","f(uint256)",args(7),"return",boolret(7==42),"train","x=7, 7==42 false.")
# 5 !=
add("0.8.28", P("Ne","    function f(uint256 x) external pure returns (bool) { return x != 7; }","0.8.28"),
    "Ne","f(uint256)",args(7),"return",boolret(7!=7),"train","x=7, 7!=7 false.")
# 6 >
add("0.8.24", P("Gt","    function f(uint256 x) external pure returns (bool) { return x > 1000; }"),
    "Gt","f(uint256)",args(2000),"return",boolret(2000>1000),"train","x=2000, 2000>1000 true.")
# 7 >=
add("0.6.12", "// SPDX-License-Identifier: MIT\npragma solidity ^0.6.0;\ncontract Ge { function f(uint256 x) external pure returns (bool) { return x >= 256; } }\n",
    "Ge","f(uint256)",args(255),"return",boolret(255>=256),"train","x=255, 255>=256 false.")
# 8 &&
add("0.8.24", P("And","    function f(uint256 x) external pure returns (bool) { return x > 10 && x < 20; }"),
    "And","f(uint256)",args(15),"return",boolret(15>10 and 15<20),"train","x=15: 15>10 and 15<20 both true -> true.")
# 9 && false
add("0.8.24", P("And2","    function f(uint256 x) external pure returns (bool) { return x > 10 && x < 20; }"),
    "And2","f(uint256)",args(25),"return",boolret(25>10 and 25<20),"train","x=25: 25>10 true but 25<20 false -> false.")
# 10 ||
add("0.8.19", P("Or","    function f(uint256 x) external pure returns (bool) { return x < 5 || x > 95; }","0.8.19"),
    "Or","f(uint256)",args(99),"return",boolret(99<5 or 99>95),"train","x=99: 99<5 false, 99>95 true -> true.")
# 11 || false
add("0.8.19", P("Or2","    function f(uint256 x) external pure returns (bool) { return x < 5 || x > 95; }","0.8.19"),
    "Or2","f(uint256)",args(50),"return",boolret(50<5 or 50>95),"train","x=50: neither 50<5 nor 50>95 -> false.")
# 12 !
add("0.8.24", P("Not","    function f(uint256 x) external pure returns (bool) { return !(x == 0); }"),
    "Not","f(uint256)",args(0),"return",boolret(not(0==0)),"train","x=0: x==0 true, negated -> false.")
# 13 ternary -> uint
add("0.8.24", P("TernU","    function f(uint256 x) external pure returns (uint256) { return x > 50 ? 1 : 0; }"),
    "TernU","f(uint256)",args(80),"return",uintret(1 if 80>50 else 0),"train","x=80>50 so ternary yields 1.")
# 14 ternary passthrough
add("0.8.24", P("TernX","    function f(uint256 x) external pure returns (uint256) { return x >= 18 ? x : 0; }"),
    "TernX","f(uint256)",args(17),"return",uintret(17 if 17>=18 else 0),"train","x=17, 17>=18 false, returns 0.")
# 15 max(a,b)
add("0.8.24", P("Max","    function f(uint256 a, uint256 b) external pure returns (uint256) { return a > b ? a : b; }"),
    "Max","f(uint256,uint256)",args(7,19),"return",uintret(max(7,19)),"train","max(7,19)=19 via a>b?a:b.")
# 16 min(a,b)
add("0.8.24", P("Min","    function f(uint256 a, uint256 b) external pure returns (uint256) { return a < b ? a : b; }"),
    "Min","f(uint256,uint256)",args(7,19),"return",uintret(min(7,19)),"train","min(7,19)=7 via a<b?a:b.")
# 17 between inclusive
add("0.8.24", P("Between","    function f(uint256 x, uint256 lo, uint256 hi) external pure returns (bool) { return lo <= x && x <= hi; }"),
    "Between","f(uint256,uint256,uint256)",args(5,1,10),"return",boolret(1<=5 and 5<=10),"train","x=5 in [1,10] inclusive -> true.")
# 18 int signbit
add("0.8.24", P("Sign","    function f(int256 x) external pure returns (bool) { return x < 0; }"),
    "Sign","f(int256)",args(-3),"return",boolret(-3<0),"train","x=-3 (two's complement) <0 -> true.")
# 19 int signbit positive
add("0.8.24", P("Sign2","    function f(int256 x) external pure returns (bool) { return x < 0; }"),
    "Sign2","f(int256)",args(5),"return",boolret(5<0),"train","x=5 >=0 so x<0 false.")
# 20 bool xor via !=
add("0.8.24", P("Xor","    function f(uint256 a, uint256 b) external pure returns (bool) { return (a > 0) != (b > 0); }"),
    "Xor","f(uint256,uint256)",args(3,0),"return",boolret((3>0)!=(0>0)),"train","(3>0)=true,(0>0)=false; true!=false -> true.")
# 21 de morgan: !(a && b)
add("0.8.24", P("Nand","    function f(uint256 x) external pure returns (bool) { return !(x > 5 && x < 50); }"),
    "Nand","f(uint256)",args(30),"return",boolret(not(30>5 and 30<50)),"train","30>5 and 30<50 both true; negation -> false.")
# 22 count conditions -> uint8
add("0.8.24", P("Count","    function f(uint256 x) external pure returns (uint8) {\n        uint8 c = 0;\n        if (x > 0) c++;\n        if (x % 2 == 0) c++;\n        if (x < 100) c++;\n        return c; }"),
    "Count","f(uint256)",args(10),"return",uintret(sum([10>0,10%2==0,10<100])),"train","x=10: >0 yes, even yes, <100 yes -> 3.")
# 23 triple and encoded as uint
add("0.8.24", P("All3","    function f(uint256 a, uint256 b, uint256 c) external pure returns (bool) { return a < b && b < c; }"),
    "All3","f(uint256,uint256,uint256)",args(1,2,3),"return",boolret(1<2 and 2<3),"train","1<2 and 2<3 -> true.")
# 24 equal uint check mid
add("0.8.24", P("EqT","    function f(uint256 x) external pure returns (uint256) { return x == 1000 ? 777 : 111; }"),
    "EqT","f(uint256)",args(1000),"return",uintret(777 if 1000==1000 else 111),"train","x==1000 so returns 777.")
# 25 clamp chain
add("0.8.24", P("Clamp","    function f(uint256 x) external pure returns (uint256) { return x < 10 ? 10 : (x > 90 ? 90 : x); }"),
    "Clamp","f(uint256)",args(5),"return",uintret(10 if 5<10 else (90 if 5>90 else 5)),"train","x=5<10 so clamped to 10.")
# 26 clamp mid
add("0.8.24", P("Clamp2","    function f(uint256 x) external pure returns (uint256) { return x < 10 ? 10 : (x > 90 ? 90 : x); }"),
    "Clamp2","f(uint256)",args(55),"return",uintret(10 if 55<10 else (90 if 55>90 else 55)),"train","x=55 between 10 and 90, returns 55.")
# 27 address equality via constructor
add("0.8.24", "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract AddrEq {\n    address public owner;\n    constructor(address o) { owner = o; }\n    function f(address a) external view returns (bool) { return a == owner; }\n}\n",
    "AddrEq","f(address)",args(0xBEEF),"return",boolret(True),"train","owner set to 0x..BEEF; a==owner -> true.",cargs=args(0xBEEF))
# 28 address inequality
add("0.8.24", "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract AddrEq2 {\n    address public owner;\n    constructor(address o) { owner = o; }\n    function f(address a) external view returns (bool) { return a != owner; }\n}\n",
    "AddrEq2","f(address)",args(0xBEEF),"return",boolret(True),"train","owner=0x..CAFE, a=0x..BEEF differs, so a!=owner true.",cargs=args(0xCAFE))
# 29 nested or/and
add("0.8.24", P("Mix","    function f(uint256 x) external pure returns (bool) { return (x > 100 && x < 200) || x == 0; }"),
    "Mix","f(uint256)",args(0),"return",boolret((0>100 and 0<200) or 0==0),"train","first clause false, x==0 true -> true.")
# 30 ge threshold uint8
add("0.8.24", P("Grade","    function f(uint256 x) external pure returns (uint8) { return x >= 90 ? 1 : (x >= 50 ? 2 : 3); }"),
    "Grade","f(uint256)",args(75),"return",uintret(1 if 75>=90 else (2 if 75>=50 else 3)),"train","75<90 but >=50 -> 2.")
# 31 bytes32 pick
add("0.8.24", P("B32","    function f(uint256 x) external pure returns (bytes32) { return x > 0 ? bytes32(uint256(1)) : bytes32(uint256(0)); }"),
    "B32","f(uint256)",args(9),"return","0x"+w(1),"train","x=9>0 so returns bytes32(1).")
# 32 seeded state read compare
add("0.8.24", "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract Thresh {\n    uint256 public t;\n    constructor(uint256 v) { t = v; }\n    function f(uint256 x) external view returns (bool) { return x >= t; }\n}\n",
    "Thresh","f(uint256)",args(100),"return",boolret(100>=42),"train","t=42 from constructor; 100>=42 -> true.",cargs=args(42))

# ---- revert specs (train): mix revert/succeed ----
# 33 require success
add("0.8.24", P("Req","    function f(uint256 x) external pure returns (bool) { require(x < 10, \"too big\"); return true; }"),
    "Req","f(uint256)",args(3),"revert","succeeds","train","x=3<10 require passes -> succeeds.")
# 34 require revert
add("0.8.24", P("Req2","    function f(uint256 x) external pure returns (bool) { require(x < 10, \"too big\"); return true; }"),
    "Req2","f(uint256)",args(50),"revert","reverts","train","x=50 not <10 require fails -> reverts.")
# 35 && require revert
add("0.8.24", P("Req3","    function f(uint256 x) external pure returns (bool) { require(x > 0 && x < 100); return true; }"),
    "Req3","f(uint256)",args(0),"revert","reverts","train","x=0: x>0 false so require fails -> reverts.")
# 36 custom error revert (0.8.x)
add("0.8.24", "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract Err {\n    error Bad();\n    function f(uint256 x) external pure returns (bool) { if (x == 0) revert Bad(); return x > 1; }\n}\n",
    "Err","f(uint256)",args(0),"revert","reverts","train","x==0 triggers revert Bad() -> reverts.")
# 37 custom error succeed
add("0.8.24", "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract Err2 {\n    error Bad();\n    function f(uint256 x) external pure returns (bool) { if (x == 0) revert Bad(); return x > 1; }\n}\n",
    "Err2","f(uint256)",args(5),"revert","succeeds","train","x=5 nonzero, no revert -> succeeds.")
# 38 assert bool succeed
add("0.8.24", P("Asrt","    function f(uint256 x) external pure returns (bool) { assert(x == x); return x <= 5; }"),
    "Asrt","f(uint256)",args(2),"revert","succeeds","train","assert(x==x) always holds -> succeeds.")

# ---- EVAL (~20%, disjoint contracts & inputs) ----
# E1 lt eval
add("0.8.28", P("EvLt","    function f(uint256 x) external pure returns (bool) { return x < 7; }","0.8.28"),
    "EvLt","f(uint256)",args(3),"return",boolret(3<7),"eval","x=3<7 -> true.")
# E2 or/and mix eval
add("0.8.19", P("EvMix","    function f(uint256 a, uint256 b) external pure returns (bool) { return a == b || a > b; }","0.8.19"),
    "EvMix","f(uint256,uint256)",args(9,4),"return",boolret(9==4 or 9>4),"eval","9==4 false, 9>4 true -> true.")
# E3 ternary eval
add("0.8.24", P("EvTern","    function f(uint256 x) external pure returns (uint256) { return x != 0 ? 1000 : 2000; }"),
    "EvTern","f(uint256)",args(0),"return",uintret(1000 if 0!=0 else 2000),"eval","x=0 so x!=0 false -> 2000.")
# E4 int compare eval
add("0.8.24", P("EvInt","    function f(int256 a, int256 b) external pure returns (bool) { return a <= b; }"),
    "EvInt","f(int256,int256)",args(-5,-2),"return",boolret(-5<=-2),"eval","-5<=-2 -> true.")
# E5 not eval
add("0.8.24", P("EvNot","    function f(uint256 x) external pure returns (bool) { return !(x >= 1000); }"),
    "EvNot","f(uint256)",args(1000),"return",boolret(not(1000>=1000)),"eval","1000>=1000 true, negated -> false.")
# E6 require revert eval
add("0.8.24", P("EvReq","    function f(uint256 x) external pure returns (bool) { require(x != 13, \"unlucky\"); return true; }"),
    "EvReq","f(uint256)",args(13),"revert","reverts","eval","x==13 so x!=13 false, require fails -> reverts.")
# E7 require succeed eval
add("0.8.24", P("EvReq2","    function f(uint256 x) external pure returns (bool) { require(x != 13, \"unlucky\"); return true; }"),
    "EvReq2","f(uint256)",args(12),"revert","succeeds","eval","x=12 !=13 -> require passes -> succeeds.")
# E8 seeded compare eval
add("0.8.24", "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract EvSeed {\n    uint256 public lim;\n    constructor(uint256 v) { lim = v; }\n    function f(uint256 x) external view returns (bool) { return x < lim; }\n}\n",
    "EvSeed","f(uint256)",args(500),"return",boolret(500<1000),"eval","lim=1000; 500<1000 -> true.",cargs=args(1000))

with open(OUT,"w") as fh:
    for s in specs:
        fh.write(json.dumps(s)+"\n")
print(f"wrote {len(specs)} specs to {OUT}")
