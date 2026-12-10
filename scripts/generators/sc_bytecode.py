#!/usr/bin/env python3
"""Smart-contract ABI-less bytecode generators (track smart_contract_native, family 4b).

Families: abi-selectors, abi-arg-types, calldata-for-effect, signature-check.
Synthetic contracts only (parametrised Solidity templates, compiled with the pinned solc of
scripts/verifiers/evm_oracle.py, executed on offline py-evm).  The prompt shows runtime bytecode
only (hex windows); source and ABI are withheld.  Every answer is decided by the oracle:
selectors/keccak vs the solc ABI, arg types/payability from a taint-tracking concrete trace
cross-checked against the ABI, calldata by running it on py-evm, signature verdicts by keccak
membership.  Defensive/offline: no network, no RPC, no real-chain addresses.

Run with the sc-oracle venv (needs py-evm):
  PYTHONPATH=/home/user/sc-oracle/evm-venv/lib/python3.12/site-packages:/usr/lib/python3/dist-packages \
  /home/user/sc-oracle/evm-venv/bin/python scripts/generators/sc_bytecode.py --seed 20261010 --outdir ~/cmqwen-families-new
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verifiers"))
import evm_oracle as eo  # noqa: E402

FAMILIES = ("abi-selectors", "abi-arg-types", "calldata-for-effect", "signature-check")
VERSIONS = ("0.6.12", "0.7.6", "0.8.24")
OPTS = (None, 200)
CORPUS = "sc-bytecode-v1"
HEX_BUDGET = 2400      # prompt hex characters
THINK_BUDGET = 1900    # think characters (<= ~800 Qwen tokens for hex-heavy text)

# canonical ABI type -> class shown in answers (uint256/bytes32 are indistinguishable in bytecode)
TCLASS = {"uint256": "word", "bytes32": "word", "uint8": "uint8", "uint32": "uint32", "uint64": "uint64",
          "uint128": "uint128", "address": "address", "bool": "bool"}
TYPE_W = [("uint256", 4), ("bytes32", 1), ("uint8", 2), ("uint32", 1), ("uint64", 1), ("uint128", 2),
          ("address", 3), ("bool", 2)]
MASK_CLASS = {(1 << 160) - 1: "address", 0xFF: "uint8", (1 << 32) - 1: "uint32", (1 << 64) - 1: "uint64",
              (1 << 128) - 1: "uint128"}
VERBS = ["set", "put", "store", "update", "write", "record", "bump", "load", "peek", "read", "calc", "mix",
         "fold", "pack", "stamp", "claim", "pay", "fund", "check", "guard", "apply", "mark", "swap", "tune"]
NOUNS = ["Limit", "Rate", "Total", "Count", "Level", "Score", "Bound", "Fee", "Offset", "Index", "Mask", "Epoch",
         "Quota", "Seed", "Weight", "Ratio", "Cap", "Step", "Round", "Slot", "Tick", "Nonce", "Margin", "Share"]
REASONS = ["bad value", "too small", "denied", "not allowed", "locked", "invalid", "forbidden", "stale", "paused"]


# ------------------------------------------------------------------ contract templates
def conv(t: str, x: str) -> str:
    if t == "address":
        return f"uint256(uint160({x}))"
    if t == "bool":
        return f"({x} ? 1 : 0)"
    return f"uint256({x})"


def pick_type(rng, allowed=None) -> str:
    pool = [(t, w) for t, w in TYPE_W if not allowed or t in allowed]
    return rng.choices([t for t, _ in pool], [w for _, w in pool])[0]


def make_fn(rng, kind: str, name: str, nslots: int) -> dict:
    s = rng.randrange(nslots)
    f = {"kind": kind, "name": name, "slot": s, "K": rng.randrange(3, 900)}
    if kind == "set":
        t = pick_type(rng)
        f.update(args=[t], mut="nonpayable", src=f"function {name}({t} a) external {{ s{s} = {conv(t, 'a')}; }}")
    elif kind == "setadd":
        f.update(args=["uint256"], mut="nonpayable",
                 src=f"function {name}(uint256 a) external {{ s{s} = a + {f['K']}; }}")
    elif kind == "get":
        f.update(args=[], mut="view", src=f"function {name}() external view returns (uint256) {{ return s{s}; }}")
    elif kind == "getarg":
        t = pick_type(rng)
        f.update(args=[t], mut="view",
                 src=f"function {name}({t} a) external view returns (uint256) {{ return s{s} + {conv(t, 'a')}; }}")
    elif kind.startswith("calc") and kind != "calc2":
        op = kind[4:]
        expr = {"add": f"a + {f['K']}", "xor": f"a ^ {f['K']}", "mul": f"a * {rng.choice([2, 3, 5, 7])}"}[op]
        if op == "mul":
            f["K"] = int(expr.split("*")[1])
        f.update(args=["uint256"], mut="pure",
                 src=f"function {name}(uint256 a) external pure returns (uint256) {{ return {expr}; }}")
    elif kind == "calc2":
        t1, t2 = pick_type(rng, {"uint256", "uint128", "uint64", "uint32"}), pick_type(rng, {"uint256", "uint128", "uint64", "uint32"})
        f["K"] = rng.choice([2, 3, 5, 10])
        f.update(args=[t1, t2], mut="pure", src=f"function {name}({t1} a, {t2} b) external pure returns (uint256) "
                 f"{{ return {conv(t1, 'a')} + {conv(t2, 'b')} * {f['K']}; }}")
    elif kind == "flag":
        f.update(args=["bool"], mut="pure", src=f"function {name}(bool a) external pure returns (bool) {{ return !a; }}")
    elif kind == "dep":
        f.update(args=[], mut="payable", src=f"function {name}() external payable {{ s{s} += msg.value; }}")
    elif kind == "chk":
        r = rng.choice(REASONS)
        f.update(args=["uint256"], mut="nonpayable", reason=r,
                 src=f'function {name}(uint256 a) external {{ require(a != {f["K"]}, "{r}"); s{s} = a; }}')
    elif kind == "mapset":
        f.update(args=["address", "uint256"], mut="nonpayable", src=f"function {name}(address a, uint256 v) external {{ m[a] = v; }}")
    else:
        raise ValueError(kind)
    return f


KINDS = ["set", "setadd", "get", "getarg", "calcadd", "calcxor", "calcmul", "calc2", "flag", "dep", "chk", "mapset"]
KIND_W = [5, 2, 2, 3, 2, 1, 1, 3, 1, 2, 2, 1]


def gen_contract(rng, must: list[str] | None = None, nfn: int | None = None) -> dict:
    nfn = nfn or rng.randint(2, 9)
    nslots = rng.randint(2, 5)
    kinds = list(must or [])
    while len(kinds) < nfn:
        kinds.append(rng.choices(KINDS, KIND_W)[0])
    rng.shuffle(kinds)
    used, fns = set(), []
    for k in kinds:
        while True:
            nm = rng.choice(VERBS) + rng.choice(NOUNS)
            if nm not in used:
                used.add(nm)
                break
        fns.append(make_fn(rng, k, nm, nslots))
    ver, opt = rng.choice(VERSIONS), rng.choice(OPTS)
    hasmap = any(f["kind"] == "mapset" for f in fns)
    body = "".join(f"    uint256 s{i};\n" for i in range(nslots))
    if hasmap:
        body += "    mapping(address => uint256) m;\n"
    body += "".join("    " + f["src"] + "\n" for f in fns)
    src = f"// SPDX-License-Identifier: MIT\npragma solidity >=0.6.0 <0.9.0;\ncontract C{rng.randrange(10**6)} {{\n{body}}}\n"
    return {"fns": fns, "src": src, "version": ver, "opt": opt, "nslots": nslots}


def sig_of(f: dict) -> str:
    return f["name"] + "(" + ",".join(f["args"]) + ")"


def canonical(c: dict) -> str:
    shape = sorted((f["kind"], tuple(f["args"]), f["mut"]) for f in c["fns"])
    return json.dumps([c["version"], c["opt"], shape])


_cache: dict = {}


def build(c: dict):
    """Compile + oracle cross-check. Returns (compiled, analysis, window_end) or (None, reason)."""
    key = (c["src"], c["version"], c["opt"])
    if key not in _cache:
        try:
            comp = list(eo.compile(c["src"], c["version"], c["opt"]).values())[0]
        except eo.OracleError as exc:
            return None, f"compile: {exc}"[:80]
        _cache[key] = comp
    comp = _cache[key]
    a = eo.analyse(comp.runtime)
    ref = eo.abi_signatures(comp.abi)
    want = {"0x" + eo.selector(sig_of(f)).hex() for f in c["fns"]}
    if set(ref) != want:
        return None, "abi_vs_template"
    if set(a["functions"]) != set(ref):
        return None, "selector_table_vs_abi"
    for sel, fn in a["functions"].items():
        if fn["writes_state"] == (ref[sel]["mutability"] in ("view", "pure")):
            return None, "mutability_vs_abi"
    ins = eo.disassemble(comp.runtime)
    cmp_idx = [i for i, x in enumerate(ins) if x[1] == "JUMPI" and any(y[1] == "PUSH4" for y in ins[max(0, i - 6):i])]
    if not cmp_idx:
        return None, "no_dispatcher"
    k = max(cmp_idx)
    while k < len(ins) and ins[k][1] not in ("REVERT", "JUMP", "STOP", "RETURN", "INVALID"):
        k += 1
    if k >= len(ins):
        return None, "dispatcher_end"
    E = ins[k][0] + 1
    if len(comp.runtime) < E or any(a["functions"][s]["target"] is None or a["functions"][s]["target"] < E for s in a["functions"]):
        return None, "layout"
    scan = scan_dispatcher(ins, E)
    if {s for s, _, _ in scan["selectors"]} != {int(s, 16) for s in ref}:
        return None, "window_scan_vs_abi"
    return (comp, a, E, ref, ins), ""


def scan_dispatcher(ins, E):
    """Read compare sites in the dispatcher window: returns selectors [(sel, cmp_pc, tag)] and pivots."""
    sels, pivots = [], []
    win = [x for x in ins if x[0] < E]
    for i, (pc, n, v) in enumerate(win):
        if n != "PUSH4":
            continue
        nxt = [x[1] for x in win[i + 1:i + 3]]
        tag = next((x[2] for x in win[i + 1:i + 7] if x[1].startswith("PUSH") and x[1] != "PUSH4"), None)
        if "EQ" in nxt:
            sels.append((v, pc, tag))
        elif "GT" in nxt or "LT" in nxt:
            pivots.append((v, pc, tag, "GT" if "GT" in nxt else "LT"))
    return {"selectors": sels, "pivots": pivots}


# ------------------------------------------------------------------ concrete tracer with taint
M256 = (1 << 256) - 1


def _signed(x):
    return x - (1 << 256) if x >> 255 else x


def trace_call(runtime: bytes, calldata: bytes, value: int = 0, max_steps: int = 30000) -> dict:
    """Concrete interpreter with taint on calldata words (arg i) and CALLDATASIZE ('S').
    Returns dict(success, ret, revert, steps[(pc,op)], events, storage)."""
    ins = eo.disassemble(runtime)
    pcidx = {pc: i for i, (pc, _, _) in enumerate(ins)}
    jd = {pc for pc, n, _ in ins if n == "JUMPDEST"}
    st: list = []
    mem = bytearray()
    store: dict = {}
    steps, ev = [], []
    first = set()

    def memx(n):
        if n > len(mem):
            if n > 1 << 16:
                raise RuntimeError("mem")
            mem.extend(b"\0" * (n - len(mem)))

    def push(v, t=frozenset(), iz=0):
        st.append((v & M256, t, iz))

    def pop():
        return st.pop()

    i, ok, ret, rev = 0, True, b"", b""
    try:
        while True:
            if len(steps) >= max_steps:
                raise RuntimeError("steps")
            pc, n, imm = ins[i]
            steps.append((pc, n))
            sidx = len(steps) - 1
            i += 1
            if n.startswith("PUSH"):
                push(imm)
            elif n.startswith("DUP"):
                st.append(st[-int(n[3:])])
            elif n.startswith("SWAP"):
                d = int(n[4:])
                st[-1], st[-1 - d] = st[-1 - d], st[-1]
            elif n == "POP":
                pop()
            elif n == "JUMPDEST":
                pass
            elif n in ("ADD", "MUL", "SUB", "DIV", "MOD", "EXP", "LT", "GT", "SLT", "SGT", "EQ", "AND", "OR", "XOR",
                       "SHL", "SHR", "SAR", "BYTE", "SIGNEXTEND"):
                (a, ta, _), (b, tb, _) = pop(), pop()
                t = ta | tb
                if n == "ADD": r = a + b
                elif n == "MUL": r = a * b
                elif n == "SUB": r = a - b
                elif n == "DIV": r = a // b if b else 0
                elif n == "MOD": r = a % b if b else 0
                elif n == "EXP": r = pow(a, b, 1 << 256)
                elif n == "LT": r = int(a < b)
                elif n == "GT": r = int(a > b)
                elif n == "SLT": r = int(_signed(a) < _signed(b))
                elif n == "SGT": r = int(_signed(a) > _signed(b))
                elif n == "EQ": r = int(a == b)
                elif n == "AND": r = a & b
                elif n == "OR": r = a | b
                elif n == "XOR": r = a ^ b
                elif n == "SHL": r = b << a if a < 256 else 0
                elif n == "SHR": r = b >> a if a < 256 else 0
                elif n == "SAR": r = (_signed(b) >> min(a, 255)) & M256
                elif n == "BYTE": r = (b >> (8 * (31 - a))) & 0xFF if a < 32 else 0
                else:
                    r = b if a >= 31 else (b | (M256 << (8 * (a + 1)))) & M256 if (b >> (8 * a + 7)) & 1 else b & ((1 << (8 * (a + 1))) - 1)
                ints_a = {x for x in ta if isinstance(x, int)}
                ints_b = {x for x in tb if isinstance(x, int)}
                if n == "AND" and (bool(ints_a) != bool(ints_b)) and not (ta and tb):
                    c = b if ints_a else a
                    for x in (ints_a or ints_b):
                        ev.append((sidx, pc, "mask", x, c))
                if n in ("ADD", "SUB", "XOR", "MUL") and (bool(ints_a) != bool(ints_b)) and not (ta and tb):
                    c = b if ints_a else a
                    for x in (ints_a or ints_b):
                        ev.append((sidx, pc, "arith", x, (n, c)))
                if n == "EQ" and (bool(ints_a) != bool(ints_b)) and not (ta and tb):
                    c = b if ints_a else a
                    for x in (ints_a or ints_b):
                        ev.append((sidx, pc, "eq", x, c))
                if n in ("LT", "SLT", "GT", "SGT") and ("S" in ta) != ("S" in tb) and not (ints_a or ints_b):
                    ev.append((sidx, pc, "sizecmp", None, b if "S" in ta else a))
                push(r, t)
            elif n == "ISZERO":
                a, ta, iz = pop()
                niz = iz + 1 if ta else 0
                if niz == 2:
                    for x in ta:
                        if isinstance(x, int):
                            ev.append((sidx, pc, "bool", x, 1))
                push(int(a == 0), ta, niz)
            elif n == "NOT":
                a, ta, _ = pop(); push(~a, ta)
            elif n == "SHA3":
                o, _, _ = pop(); ln, _, _ = pop(); memx(o + ln)
                push(int.from_bytes(eo.keccak(bytes(mem[o:o + ln])), "big"))
            elif n == "CALLVALUE":
                push(value); ev.append((sidx, pc, "callvalue", None, None))
            elif n == "CALLER":
                push(0xCA11)
            elif n in ("ADDRESS", "ORIGIN"):
                push(0xC0DE)
            elif n == "CALLDATASIZE":
                push(len(calldata), frozenset({"S"}))
            elif n == "CALLDATALOAD":
                o, _, _ = pop()
                w = calldata[o:o + 32].ljust(32, b"\0") if o < len(calldata) else b"\0" * 32
                t = frozenset()
                if o >= 4 and (o - 4) % 32 == 0 and (o - 4) // 32 < 8:
                    t = frozenset({(o - 4) // 32})
                    ev.append((sidx, pc, "load", (o - 4) // 32, o))
                push(int.from_bytes(w, "big"), t)
            elif n == "CALLDATACOPY":
                d, _, _ = pop(); o, _, _ = pop(); ln, _, _ = pop(); memx(d + ln)
                mem[d:d + ln] = calldata[o:o + ln].ljust(ln, b"\0")
            elif n == "CODESIZE":
                push(len(runtime))
            elif n == "RETURNDATASIZE":
                push(0)
            elif n == "MLOAD":
                o, _, _ = pop(); memx(o + 32); push(int.from_bytes(mem[o:o + 32], "big"))
            elif n == "MSTORE":
                o, _, _ = pop(); v, _, _ = pop(); memx(o + 32); mem[o:o + 32] = v.to_bytes(32, "big")
            elif n == "MSTORE8":
                o, _, _ = pop(); v, _, _ = pop(); memx(o + 1); mem[o] = v & 0xFF
            elif n == "SLOAD":
                k, _, _ = pop(); push(store.get(k, 0))
            elif n == "SSTORE":
                k, _, _ = pop(); v, tv, _ = pop(); store[k] = v
                ev.append((sidx, pc, "sstore", k, v))
            elif n == "JUMP":
                d, _, _ = pop()
                if d not in jd:
                    raise RuntimeError("badjump")
                i = pcidx[d]
            elif n == "JUMPI":
                d, _, _ = pop(); c, _, _ = pop()
                if c:
                    if d not in jd:
                        raise RuntimeError("badjump")
                    i = pcidx[d]
            elif n in ("PC",):
                push(pc)
            elif n == "MSIZE":
                push(len(mem))
            elif n == "GAS":
                push(10**6)
            elif n.startswith("LOG"):
                k = int(n[3:]); o, _, _ = pop(); ln, _, _ = pop(); [pop() for _ in range(k)]
            elif n == "RETURN":
                o, _, _ = pop(); ln, _, _ = pop(); memx(o + ln); ret = bytes(mem[o:o + ln]); break
            elif n == "STOP":
                break
            elif n == "REVERT":
                o, _, _ = pop(); ln, _, _ = pop(); memx(o + ln); rev = bytes(mem[o:o + ln]); ok = False; break
            else:
                ok = False  # INVALID / unsupported op: treated as failure
                rev = b""
                break
            if i >= len(ins):
                break
    except (IndexError, RuntimeError) as exc:
        return {"success": False, "ret": b"", "revert": b"", "steps": steps, "events": ev, "storage": store, "error": str(exc)}
    return {"success": ok, "ret": ret, "revert": rev, "steps": steps, "events": ev, "storage": store, "error": ""}


def word(x: int) -> bytes:
    return (x % (1 << 256)).to_bytes(32, "big")


def encode_args(types: list[str], vals: list[int]) -> bytes:
    return b"".join(word(v) for v in vals)


def sample_val(rng, t: str) -> int:
    return {"uint256": lambda: rng.randrange(10, 5000), "bytes32": lambda: rng.randrange(1, 5000),
            "uint8": lambda: rng.randrange(1, 200), "uint32": lambda: rng.randrange(1, 90000),
            "uint64": lambda: rng.randrange(1, 90000), "uint128": lambda: rng.randrange(1, 90000),
            "address": lambda: rng.randrange(1, 0x10000), "bool": lambda: 1}[t]()


# ------------------------------------------------------------------ formatting helpers
def hx(pc):
    return f"0x{pc:04x}"


def segments(runtime: bytes, ins, pcs: set[int], E: int) -> list[tuple[int, bytes]]:
    lens = {pc: (1 + int(n[4:]) if n.startswith("PUSH") and n != "PUSH0" else 1) for pc, n, _ in ins}
    rngs = sorted((pc, pc + lens[pc]) for pc in pcs if pc >= E and pc in lens)
    out = []
    for a, b in rngs:
        if out and a - out[-1][1] <= 8:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, runtime[a:b]) for a, b in out]


def render_prompt(runtime: bytes, E: int, segs, question: str) -> tuple[str, int]:
    parts = [f"@{hx(0)}: {runtime[:E].hex()}"] + [f"@{hx(a)}: {b.hex()}" for a, b in segs]
    hexchars = sum(len(p.split(': ')[1]) for p in parts)
    text = ("Runtime EVM bytecode of an unknown contract (source and ABI withheld). Hex segments are given at their "
            "byte offsets; bytes between segments are omitted but jump targets keep their original offsets. "
            "The first segment is the dispatcher prefix.\n" + "\n".join(parts) + "\n" + question)
    return text, hexchars


def fmt_ins(ins_list) -> str:
    return " ".join(n + (f" 0x{v:x}" if v is not None else "") for _, n, v in ins_list)


def decode_facts(tr: dict, E: int, entry_step: int):
    """Per-arg class, arity, payability from the trace after dispatcher exit."""
    evs = [e for e in tr["events"] if e[0] >= entry_step]
    loads = {}
    for s, pc, k, a, b in evs:
        if k == "load":
            loads.setdefault(a, (s, pc))
    classes = {}
    for s, pc, k, a, b in evs:
        if k == "mask" and a not in classes and b in MASK_CLASS:
            classes[a] = (MASK_CLASS[b], s, pc, b)
        elif k == "bool" and a not in classes:
            classes[a] = ("bool", s, pc, 1)
    size = next(((s, pc, b) for s, pc, k, a, b in evs if k == "sizecmp"), None)
    # CALLVALUE guard: any CALLVALUE on the whole path (incl. preamble) directly followed by ISZERO
    guard = None
    for s, pc, k, a, b in tr["events"]:
        if k == "callvalue":
            nxt = [x[1] for x in tr["steps"][s + 1:s + 4]]
            if "ISZERO" in nxt:
                guard = (s, pc)
                break
    return loads, classes, size, guard


# ------------------------------------------------------------------ row assembly
def finalize(family, prompt, think, final, label, c, comp, extra, split):
    target = f"<think>\n{think}\n</think>\nAnswer: {final}"
    pid = hashlib.sha256((family + "\0" + prompt).encode()).hexdigest()[:32]
    train = split == "train"
    return {"id": pid, "prompt": prompt, "answer": final, "family": family, "domain": "smart_contract",
            "trainer_domain": "smart_contract", "corpus_version": CORPUS if train else CORPUS + "-eval",
            "split_group": split, "partition": "train" if train else "dev", "quality": "verified",
            "review_status": "approved", "permitted_use": "training" if train else "evaluation",
            "label_basis": "evm-oracle", "label": label, "think": think, "target": target,
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            "contract_id": hashlib.sha256(c["src"].encode()).hexdigest()[:16],
            "canonical_sha256": hashlib.sha256(canonical(c).encode()).hexdigest()[:16],
            "runtime_sha256": comp.receipt["runtime_sha256"],
            "oracle": {"solc_version": c["version"], "optimizer_runs": c["opt"], "solc_sha256": comp.receipt["solc_sha256"],
                       "creation_hex": comp.creation.hex(), "runtime_hex": comp.runtime.hex(), **extra}}


def disp_think(win_ins, scan, E) -> list[str]:
    lines = []
    pre = [x for x in win_ins[:12]]
    sel_extract = next((f"{hx(pc)}" for pc, n, v in win_ins if n == "SHR" or n == "DIV"), None)
    lines.append(f"Preamble: {fmt_ins(pre[:9])}. The selector is the top 4 bytes of calldata word 0 "
                 f"(CALLDATALOAD 0, then shift by 0xe0" + (f" at {sel_extract}" if sel_extract else "") + ").")
    if scan["pivots"]:
        lines.append(f"{len(scan['pivots'])} PUSH4 compare(s) use GT/LT, not EQ: binary-search pivots "
                     + ", ".join(f"{hx(pc)} {op} 0x{v:08x}" for v, pc, tag, op in scan["pivots"]) + " (routing only, not functions).")
    for v, pc, tag in scan["selectors"]:
        lines.append(f"{hx(pc)}: PUSH4 0x{v:08x} EQ, JUMPI to {hx(tag) if tag is not None else '?'} -> selector 0x{v:08x}")
    return lines


# ------------------------------------------------------------------ family builders
def row_selectors(rng, c, built, split):
    comp, a, E, ref, ins = built
    scan = scan_dispatcher(ins, E)
    win_ins = [x for x in ins if x[0] < E]
    sels = sorted(v for v, _, _ in scan["selectors"])
    lines = disp_think(win_ins, scan, E)
    lines.append(f"Dispatcher exits at {hx(E)}; {len(sels)} EQ compares found. Ascending: " + ", ".join(f"0x{s:08x}" for s in sels) + ".")
    think = "\n".join(lines)
    prompt, hc = render_prompt(comp.runtime, E, [], "Question: list every 4-byte function selector this contract's dispatcher routes, in ascending order, as 0x-prefixed hex separated by commas.")
    final = ",".join(f"0x{s:08x}" for s in sels)
    return finalize("abi-selectors", prompt, think, final, f"n{len(sels)}", c, comp, {}, split), hc, think


def run_target(comp, c, f, rng, calldata, value=0):
    tr = trace_call(comp.runtime, calldata, value)
    ev = eo.EVM(comp.receipt["evm_version"])
    addr, res = ev.deploy(comp.creation)
    if not res.success:
        return None, None
    r = ev.call(addr, calldata, value=value)
    return tr, r


def row_argtypes(rng, c, built, split):
    comp, a, E, ref, ins = built
    cands = [f for f in c["fns"] if f["args"]] if rng.random() > 0.12 else list(c["fns"])
    if not cands:
        return None, "no_arg_fn"
    f = rng.choice(cands)
    sel = eo.selector(sig_of(f))
    vals = [sample_val(rng, t) for t in f["args"]]
    cd = sel + encode_args(f["args"], vals)
    tr, r = run_target(comp, c, f, rng, cd)
    if tr is None or tr["success"] != r.success or tr["ret"] != r.returndata:
        return None, "interp_vs_pyevm"
    if not r.success:
        return None, "probe_reverted"
    entry = next((k for k, (pc, _) in enumerate(tr["steps"]) if pc >= E), None)
    if entry is None:
        return None, "no_entry"
    loads, classes, size, guard = decode_facts(tr, E, entry)
    got = [classes[i][0] if i in classes else "word" for i in range(len(f["args"]))]
    want = [TCLASS[t] for t in f["args"]]
    if got != want or sorted(loads) != list(range(len(f["args"]))):
        return None, "argtypes_vs_abi"
    payable = f["mut"] == "payable"
    if payable == bool(guard):
        return None, "payable_vs_trace"
    if f["args"] and (size is None or size[2] != 32 * len(f["args"])):
        return None, "arity_vs_trace"
    last = max([entry] + [v[0] for v in loads.values()] + [x[1] for x in classes.values()])
    end = min(len(tr["steps"]) - 1, max(last + 12, entry + 24))
    pcs = {pc for pc, _ in tr["steps"][entry:end + 1]}
    segs = segments(comp.runtime, ins, pcs, E)
    scan = scan_dispatcher(ins, E)
    cmp_site = next(((v, pc, tag) for v, pc, tag in scan["selectors"] if v == int.from_bytes(sel, "big")), None)
    if not cmp_site or cmp_site[2] != tr["steps"][entry][0]:
        return None, "entry_tag_mismatch"
    q = (f"Question: for the function with selector 0x{sel.hex()}, give its argument types in order (a 256-bit argument that is "
         "never masked or validated is reported as `word`; otherwise use uint8, uint32, uint64, uint128, address or bool) "
         "and whether it accepts ether. Format: `(type,type) payable` or `(type) nonpayable`.")
    prompt, hc = render_prompt(comp.runtime, E, segs, q)
    lines = [f"Dispatcher: {hx(cmp_site[1])}: PUSH4 0x{sel.hex()} EQ, JUMPI to {hx(cmp_site[2])}; the JUMPDEST at {hx(cmp_site[2])} starts the function."]
    if guard:
        lines.append(f"Ether: CALLVALUE at {hx(guard[1])} is followed by ISZERO and a JUMPI that skips the revert only when no ether is sent -> not payable.")
    else:
        lines.append(f"Ether: no CALLVALUE / ISZERO guard is executed on the path from the dispatcher into {hx(cmp_site[2])} -> payable.")
    if f["args"]:
        lines.append(f"Size check at {hx(size[1])}: CALLDATASIZE-4 is compared with 0x{size[2]:x} = {len(f['args'])} word(s) -> arity {len(f['args'])}.")
    else:
        lines.append("No calldata size bound and no CALLDATALOAD of an argument word on this path -> no arguments.")
    for i in range(len(f["args"])):
        ls, lpc, off = loads[i][0], loads[i][1], 4 + 32 * i
        if i in classes:
            cls, s, pc, m = classes[i]
            if cls == "bool":
                lines.append(f"Arg {i}: CALLDATALOAD of offset 0x{off:x} at {hx(lpc)}; the value goes through ISZERO twice at {hx(pc)} (normalise to 0/1) -> bool.")
            else:
                lines.append(f"Arg {i}: CALLDATALOAD of offset 0x{off:x} at {hx(lpc)}; AND with mask 0x{m:x} ({m.bit_length()} low bits) at {hx(pc)} -> {cls}.")
        else:
            lines.append(f"Arg {i}: CALLDATALOAD of offset 0x{off:x} at {hx(lpc)}; no AND mask or ISZERO ISZERO is applied to it -> word.")
    final = "(" + ",".join(got) + ") " + ("payable" if payable else "nonpayable")
    lines.append(f"Result: {final}.")
    think = "\n".join(lines)
    return (finalize("abi-arg-types", prompt, think, final, f"arity{len(got)}", c, comp, {"selector": "0x" + sel.hex()}, split), hc, think), ""


def row_effect(rng, c, built, split, want_effect):
    comp, a, E, ref, ins = built
    pool = {"storage": ["set", "setadd", "chk"], "return": ["calcadd", "calcxor", "calcmul", "calc2", "flag", "getarg"],
            "revert": ["chk"]}[want_effect]
    cands = [f for f in c["fns"] if f["kind"] in pool]
    if not cands:
        return None, "no_target_kind"
    f = rng.choice(cands)
    sel = eo.selector(sig_of(f))
    k, K = f["kind"], f["K"]
    fixed_note = ""
    # solve (reference arithmetic comes from the template; execution + trace constants confirm it)
    if want_effect == "storage":
        if k == "set":
            t = f["args"][0]
            v = sample_val(rng, t)
            vals, V = [v], v
        elif k == "setadd":
            arg = rng.randrange(1, 4000)
            vals, V = [arg], arg + K
        else:
            arg = rng.randrange(1, 4000)
            if arg == K:
                arg += 1
            vals, V = [arg], arg
        cdw = f"{'a'}"
        stated = f"storage slot {f['slot']} holds the value {V} (it starts at 0)"
    elif want_effect == "return":
        if k in ("calcadd",):
            arg = rng.randrange(1, 4000); vals, V = [arg], arg + K
        elif k == "calcxor":
            arg = rng.randrange(1, 4000); vals, V = [arg], arg ^ K
        elif k == "calcmul":
            arg = rng.randrange(1, 4000); vals, V = [arg], arg * K
        elif k == "calc2":
            b = rng.randrange(1, 40); a_ = rng.randrange(1, 4000)
            vals, V = [a_, b], a_ + b * K
            fixed_note = f" with the second argument equal to {b}"
        elif k == "flag":
            arg = rng.choice([0, 1]); vals, V = [arg], 1 - arg
        else:  # getarg, slot fresh
            arg = sample_val(rng, f["args"][0]); vals, V = [arg], arg
        stated = f"the call succeeds and returns the single 32-byte word {V}{fixed_note}"
    else:
        arg = K
        vals, V = [arg], arg
        stated = f'the call reverts with the error string "{f["reason"]}"'
    cd = sel + encode_args(f["args"], vals)
    tr, r = run_target(comp, c, f, rng, cd)
    if tr is None or tr["success"] != r.success or tr["ret"] != r.returndata or tr["revert"] != r.revert_data:
        return None, "interp_vs_pyevm"
    # decide the effect on py-evm
    if want_effect == "storage":
        diff = list(r.storage_diff.values())
        if not (r.success and diff and diff[0].get(f["slot"], (0, None))[1] == V and len(diff[0]) == 1):
            return None, "effect_unverified"
    elif want_effect == "return":
        if not (r.success and int.from_bytes(r.returndata, "big") == V and len(r.returndata) == 32):
            return None, "effect_unverified"
    else:
        txt = f["reason"].encode()
        if r.success or r.error != "Revert" or r.revert_data[:4].hex() != "08c379a0" or txt not in r.revert_data:
            return None, "effect_unverified"
    entry = next((i for i, (pc, _) in enumerate(tr["steps"]) if pc >= E), None)
    if entry is None:
        return None, "no_entry"
    loads, classes, size, guard = decode_facts(tr, E, entry)
    scan = scan_dispatcher(ins, E)
    cmp_site = next(((v, pc, tag) for v, pc, tag in scan["selectors"] if v == int.from_bytes(sel, "big")), None)
    if not cmp_site or cmp_site[2] != tr["steps"][entry][0]:
        return None, "entry_tag_mismatch"
    pcs = {pc for pc, _ in tr["steps"][entry:]}
    segs = segments(comp.runtime, ins, pcs, E)
    # trace facts that must support the stated arithmetic
    arith = {(op, cst) for s, pc, kd, x, (op, cst) in [e for e in tr["events"] if e[2] == "arith"] if s >= entry}
    eqs = {e[4] for e in tr["events"] if e[2] == "eq" and e[0] >= entry}
    ssl = [(e[3], e[4], e[1]) for e in tr["events"] if e[2] == "sstore"]
    if k in ("setadd", "calcadd") and ("ADD", K) not in arith and ("SUB", K) not in arith:
        return None, "const_not_in_trace"
    if k == "calcxor" and ("XOR", K) not in arith:
        return None, "const_not_in_trace"
    if k in ("calcmul", "calc2") and ("MUL", K) not in arith:
        return None, "const_not_in_trace"
    if k == "chk" and K not in eqs:
        return None, "const_not_in_trace"
    if want_effect == "storage" and not any(s == f["slot"] and v == V for s, v, _ in ssl):
        return None, "sstore_not_in_trace"
    q = (f"Question: write the calldata (0x-prefixed hex, a 4-byte selector followed by 32-byte ABI words, no ether attached) so that, "
         f"on a freshly deployed copy of this contract, {stated}.")
    prompt, hc = render_prompt(comp.runtime, E, segs, q)
    lines = [f"Route: the shown body begins at JUMPDEST {hx(cmp_site[2])}, which the dispatcher reaches at {hx(cmp_site[1])}: PUSH4 0x{sel.hex()} EQ, JUMPI -> selector 0x{sel.hex()}."]
    nargs = len(f["args"])
    if guard:
        lines.append(f"CALLVALUE guard at {hx(guard[1])}: no ether is needed (and none is allowed).")
    if size:
        lines.append(f"CALLDATASIZE-4 is compared with 0x{size[2]:x}, so {nargs} word(s) of arguments follow the selector.")
    for i in range(nargs):
        cls = classes[i][0] if i in classes else "word"
        lines.append(f"Arg {i} (calldata offset 0x{4 + 32 * i:x}): {cls}" + (f", masked by 0x{classes[i][3]:x}" if i in classes and cls != "bool" else ""))
    def pcof(op, cst):
        return next(hx(e[1]) for e in tr["events"] if e[2] == "arith" and e[4] == (op, cst) and e[0] >= entry)
    if want_effect == "storage":
        sp = next(p for s, v, p in ssl if s == f["slot"] and v == V)
        if k == "set":
            lines.append(f"SSTORE at {hx(sp)} writes slot {f['slot']} with the argument itself (after the mask), so argument 0 = {V}.")
        elif k == "setadd":
            lines.append(f"The stored value is argument + 0x{K:x} ({K}) (ADD at {pcof('ADD', K) if ('ADD', K) in arith else '?'}), SSTORE at {hx(sp)} to slot {f['slot']}. Need {V} = arg + {K} -> arg = {V - K}.")
        else:
            lines.append(f"The argument is compared with 0x{K:x} ({K}) and the call reverts when equal; otherwise SSTORE at {hx(sp)} writes it to slot {f['slot']}. Pick arg = {V} (not {K}).")
    elif want_effect == "return":
        if k == "calcadd":
            lines.append(f"The result is argument + {K} (ADD at {pcof('ADD', K)}), returned via MSTORE/RETURN of one word. Need {V} = arg + {K} -> arg = {vals[0]}.")
        elif k == "calcxor":
            lines.append(f"The result is argument XOR {K} (XOR at {pcof('XOR', K)}). XOR is its own inverse: arg = {V} ^ {K} = {vals[0]}.")
        elif k == "calcmul":
            lines.append(f"The result is argument * {K} (MUL at {pcof('MUL', K)}). arg = {V} / {K} = {vals[0]}.")
        elif k == "calc2":
            lines.append(f"The result is arg0 + arg1 * {K} (MUL by {K} at {pcof('MUL', K)}, then ADD). With arg1 = {vals[1]}: arg0 = {V} - {vals[1]}*{K} = {vals[0]}.")
        elif k == "flag":
            lines.append(f"The argument is normalised to 0/1 and the result is ISZERO of it (logical not). Need {V} -> arg = {vals[0]}.")
        else:
            lines.append(f"The result is storage slot {f['slot']} (still 0 on a fresh contract) plus the argument. Need {V} -> arg = {vals[0]}.")
    else:
        lines.append(f"The argument is compared (EQ) with 0x{K:x} ({K}); when equal the code builds Error(string) data: the revert string pushed in the body spells \"{f['reason']}\". arg = {K}.")
    cdhex = "0x" + cd.hex()
    lines.append(f"Encode: selector 0x{sel.hex()} then " + " ".join(f"word({v}) = {word(v).hex()[-16:] if v < 2**64 else word(v).hex()}" for v in vals) + " (left-padded to 32 bytes).")
    lines.append(f"Calldata = {cdhex}.")
    think = "\n".join(lines)
    return (finalize("calldata-for-effect", prompt, think, cdhex, want_effect, c, comp,
                     {"selector": "0x" + sel.hex(), "effect": want_effect, "expect": V, "slot": f["slot"], "reason": f.get("reason")}, split), hc, think), ""


ALT_TYPES = ["uint256", "uint8", "uint32", "uint64", "uint128", "address", "bool", "bytes32"]


def row_sigcheck(rng, c, built, split, want_yes):
    comp, a, E, ref, ins = built
    scan = scan_dispatcher(ins, E)
    table = sorted(v for v, _, _ in scan["selectors"])
    f = rng.choice(c["fns"])
    if want_yes:
        cand, how = sig_of(f), "exact"
    else:
        mode = rng.choice(["type", "name", "arity", "foreign"])
        args = list(f["args"])
        if mode == "type" and args:
            j = rng.randrange(len(args))
            args[j] = rng.choice([t for t in ALT_TYPES if t != args[j]])
            cand = f["name"] + "(" + ",".join(args) + ")"
        elif mode == "name":
            cand = rng.choice(VERBS) + rng.choice(NOUNS) + "(" + ",".join(args) + ")"
        elif mode == "arity":
            args = args + [rng.choice(ALT_TYPES)] if rng.random() < 0.6 or not args else args[:-1]
            cand = f["name"] + "(" + ",".join(args) + ")"
        else:
            cand = rng.choice(VERBS) + rng.choice(NOUNS) + "(" + ",".join(rng.choice(ALT_TYPES) for _ in range(rng.randint(0, 2))) + ")"
        how = mode
    csel = int.from_bytes(eo.selector(cand), "big")
    member = csel in set(table)
    if member != want_yes:
        return None, "membership_vs_label"
    ref_member = ("0x%08x" % csel) in ref  # compiler ABI, independent of the dispatcher scan
    if ref_member != member:
        return None, "abi_vs_scan"
    q = (f"Question: is `{cand}` the canonical signature of a function this contract dispatches? It is correct only if the first "
         "four bytes of keccak256 of the signature string appear among the selectors compared in the dispatcher. Answer yes or no.")
    prompt, hc = render_prompt(comp.runtime, E, [], q)
    win_ins = [x for x in ins if x[0] < E]
    lines = disp_think(win_ins, scan, E)[1:]
    lines.append(f"Table (ascending): " + ", ".join(f"0x{s:08x}" for s in table) + ".")
    lines.append(f"keccak256(\"{cand}\")[:4] = 0x{csel:08x}.")
    if member:
        pc = next(pc for v, pc, _ in scan["selectors"] if v == csel)
        lines.append(f"0x{csel:08x} is compared at {hx(pc)} (PUSH4 EQ JUMPI) -> present -> yes.")
    else:
        lines.append(f"0x{csel:08x} is not among the {len(table)} compared selectors -> no function has this signature -> no.")
    think = "\n".join(lines)
    final = "yes" if member else "no"
    return (finalize("signature-check", prompt, think, final, final, c, comp, {"candidate": cand, "negative_kind": how if not member else None}, split), hc, think), ""


# ------------------------------------------------------------------ driver
def generate_family(family: str, seed: int, n_train: int, n_eval: int, stats: dict):
    rng = random.Random(f"{seed}|{family}")
    split_plan = ["eval"] * n_eval + ["train"] * n_train
    seen_canon, seen_hash, seen_src = set(), set(), set()
    out = {"train": [], "eval": []}
    labels_cycle = {"calldata-for-effect": ["storage", "return", "revert"], "signature-check": [True, False]}
    musts = {"storage": ["set"], "return": ["calcadd"], "revert": ["chk"]}
    drops: dict = {}
    for split in split_plan:
        for attempt in range(400):
            idx = len(out["train"]) + len(out["eval"])
            lab = None
            if family in labels_cycle:
                cyc = labels_cycle[family]
                lab = cyc[idx % len(cyc)] if split == "train" else cyc[len(out["eval"]) % len(cyc)]
            must = None
            if family == "calldata-for-effect":
                must = [rng.choice({"storage": ["set", "setadd", "chk"], "return": ["calcadd", "calcxor", "calcmul", "calc2", "flag", "getarg"], "revert": ["chk"]}[lab])]
            c = gen_contract(rng, must=must)
            cf, src_h = canonical(c), c["src"]
            if cf in seen_canon or src_h in seen_src:
                drops["dup_canonical"] = drops.get("dup_canonical", 0) + 1
                continue
            built, why = build(c)
            if built is None:
                drops[why] = drops.get(why, 0) + 1
                continue
            h = hashlib.sha256(built[0].runtime).hexdigest()
            if h in seen_hash:
                drops["dup_bytecode"] = drops.get("dup_bytecode", 0) + 1
                continue
            if family == "abi-selectors":
                res, why = row_selectors(rng, c, built, split), ""
            elif family == "abi-arg-types":
                res, why = row_argtypes(rng, c, built, split)
            elif family == "calldata-for-effect":
                res, why = row_effect(rng, c, built, split, lab)
            else:
                res, why = row_sigcheck(rng, c, built, split, lab)
            if res is None:
                drops[why] = drops.get(why, 0) + 1
                continue
            row, hc, think = res
            if hc > HEX_BUDGET or len(think) > THINK_BUDGET:
                drops["over_budget"] = drops.get("over_budget", 0) + 1
                continue
            seen_canon.add(cf); seen_hash.add(h); seen_src.add(src_h)
            out[split].append(row)
            break
        else:
            raise RuntimeError(f"{family}: could not fill {split}")
    stats[family] = drops
    return out


def audit(family, rows, seed, drops):
    def L(xs):
        xs = sorted(xs)
        return {"min": xs[0], "median": xs[len(xs) // 2], "p95": xs[int(len(xs) * .95)], "max": xs[-1]} if xs else {}
    a = {"family": family, "generator": "scripts/generators/sc_bytecode.py", "seed": seed, "corpus_version": CORPUS,
         "rows": {s: len(r) for s, r in rows.items()}, "dropped_candidates": drops, "limitations_note": "see report"}
    for s, rs in rows.items():
        a[f"{s}_prompt_chars"] = L([len(r["prompt"]) for r in rs])
        a[f"{s}_think_chars"] = L([len(r["think"]) for r in rs])
        a[f"{s}_prompt_hex_chars"] = L([sum(len(p.split(': ')[1]) for p in r["prompt"].split("\n") if p.startswith("@0x")) for r in rs])
        labs: dict = {}
        forms: dict = {}
        for r in rs:
            labs[r["label"]] = labs.get(r["label"], 0) + 1
            forms.setdefault(r["label"], set()).add(r["canonical_sha256"])
        a[f"{s}_labels"] = labs
        a[f"{s}_canonical_forms_per_label"] = {k: len(v) for k, v in forms.items()}
        a[f"{s}_solc"] = {v: sum(1 for r in rs if r["oracle"]["solc_version"] == v) for v in VERSIONS}
        a[f"{s}_optimizer"] = {str(o): sum(1 for r in rs if r["oracle"]["optimizer_runs"] == o) for o in OPTS}
    tr, ev = rows["train"], rows["eval"]
    a["disjoint"] = {k: not ({r[k] for r in tr} & {r[k] for r in ev}) for k in ("contract_id", "canonical_sha256", "runtime_sha256")}
    return a


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--outdir", default=str(Path.home() / "cmqwen-families-new"))
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--eval", type=int, default=60)
    args = ap.parse_args(argv)
    for fam in args.families:
        stats: dict = {}
        rows = generate_family(fam, args.seed, args.train, args.eval, stats)
        d = Path(args.outdir).expanduser() / f"sc-bytecode-v1-{fam}"
        d.mkdir(parents=True, exist_ok=True)
        for s in ("train", "eval"):
            with open(d / f"{s}.jsonl", "w") as fh:
                for r in rows[s]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (d / "audit.json").write_text(json.dumps(audit(fam, rows, args.seed, stats[fam]), indent=1, sort_keys=True) + "\n")
        sums = "".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n" for n in ("train.jsonl", "eval.jsonl", "audit.json"))
        (d / "SHA256SUMS").write_text(sums)
        print(f"{fam}: train={len(rows['train'])} eval={len(rows['eval'])} -> {d} drops={stats[fam]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
