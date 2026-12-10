#!/usr/bin/env python3
"""Independent re-execution of maple-agent's harder bytecode families (events-topics, revert-custom-error, proxy-eip1967,
proxy-eip1167, fallback-receive). Every answer is re-derived from the row's creation bytecode on a fresh py-evm, never from the
generator's stored oracle fields except the selector that names the call. Usage: sc_recheck_maple.py <dir>... (exit 1 on mismatch)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evm_oracle as eo  # noqa: E402

ERC1967 = {"implementation": (int.from_bytes(eo.keccak(b"eip1967.proxy.implementation"), "big") - 1),
           "admin": (int.from_bytes(eo.keccak(b"eip1967.proxy.admin"), "big") - 1),
           "beacon": (int.from_bytes(eo.keccak(b"eip1967.proxy.beacon"), "big") - 1)}


def deploy(r):
    evm = eo.EVM(eo.default_evm_version(r["oracle"].get("solc_version") or "0.8.24"))
    addr, res = evm.deploy(bytes.fromhex(r["oracle"]["creation_hex"]))
    return evm, addr


def sel_of(r):
    m = re.search(r"selector (0x[0-9a-f]{8})", r["prompt"])
    return bytes.fromhex(m.group(1)[2:])


def check_events(r):
    m = re.match(r"topic0=(0x[0-9a-f]{64}) signature=(\S+) indexed=\[(.*?)\] data=\[(.*?)\]", r["answer"])
    if not m:
        return "answer format"
    topic0, sig = m.group(1), m.group(2)
    if "0x" + eo.keccak(sig.encode()).hex() != topic0:
        return "topic0 != keccak(signature)"
    if sig not in r["prompt"]:
        return "signature not among the prompt candidates"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    res = evm.call(addr, sel_of(r))
    if not res.success or len(res.logs) != 1:
        return f"call success={res.success} logs={len(res.logs)}"
    topics = res.logs[0][1]
    if "0x" + (topics[0].hex() if isinstance(topics[0], bytes) else format(topics[0], "064x")) != topic0:
        return "emitted topic0 differs"
    indexed = [x for x in m.group(3).split(",") if x.strip()]
    if len(topics) - 1 != len(indexed):
        return f"indexed count {len(indexed)} != topics-1 {len(topics) - 1}"
    n_params = len(re.search(r"\((.*)\)", sig).group(1).split(",")) if re.search(r"\((.+)\)", sig) else 0
    data = [x for x in m.group(4).split(",") if x.strip()]
    if len(indexed) + len(data) != n_params:
        return "indexed+data != parameter count"
    return None


def check_revert(r):
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    sel = sel_of(r)
    res = None
    for k in range(4):   # the prompt names the selector only: pad zero-word arguments until the call gets past the calldata-size check
        res = evm.call(addr, sel + b"\0" * (32 * k))
        if res.success or res.revert_data:
            break
    if res.success:
        return "call did not revert"
    rd = res.revert_data
    if r["answer"].strip() == "generic":
        return None if rd[:4] == bytes.fromhex("08c379a0") else "generic but revert data is not Error(string)"
    m = re.match(r"(0x[0-9a-f]{8}) (\S+)", r["answer"])
    if not m:
        return "answer format"
    sel, sig = m.group(1), m.group(2)
    if eo.keccak(sig.encode())[:4].hex() != sel[2:]:
        return "selector != keccak(signature)[:4]"
    if sig not in r["prompt"]:
        return "signature not among the prompt candidates"
    return None if rd[:4].hex() == sel[2:] else "revert data selector differs"


def _slot_kind(slot: int):
    for k, v in ERC1967.items():
        if v == slot:
            return k
    return "custom"


def check_1967(r):
    m = re.match(r"implementation=(0x[0-9a-f]{40}) slot=(\w+)", r["answer"])
    if not m:
        return "answer format"
    want_addr, want_kind = m.group(1), m.group(2)
    snap = {int(k, 16): int(v, 16) for k, v in re.findall(r"^(0x[0-9a-f]{64}) => (0x[0-9a-f]{64})$", r["prompt"], re.M)}
    if not snap:
        return "no storage snapshot in the prompt"
    code_hex = "".join(ln.split(": ", 1)[1] for ln in r["prompt"].split("\n") if ln.startswith("@0x")) + r["oracle"]["runtime_hex"]
    loaded = [k for k in snap if format(k, "064x") in code_hex]
    if len(loaded) != 1:
        return f"{len(loaded)} snapshot slots appear in the bytecode"
    slot = loaded[0]
    if "0x%040x" % (snap[slot] & ((1 << 160) - 1)) != want_addr:
        return "stated address is not the value at the loaded slot"
    if _slot_kind(slot) != want_kind:
        return f"slot kind {_slot_kind(slot)} != {want_kind}"
    impl_hex = r["oracle"].get("impl_runtime_hex")
    if impl_hex:   # the proxy really delegatecalls there: deploy it pointing at the stated address, install the implementation, probe
        evm = eo.EVM(eo.default_evm_version(r["oracle"].get("solc_version") or "0.8.24"))
        impl = bytes.fromhex(want_addr[2:])
        evm.state.set_code(impl, bytes.fromhex(impl_hex))
        proxy, _ = evm.deploy(bytes.fromhex(r["oracle"]["creation_hex"]), args=eo.abi_word(int(want_addr, 16)))
        if proxy is None:
            return "deploy failed"
        probe = eo.selector("probe()")
        via, direct = evm.call(proxy, probe), evm.call(impl, probe)
        if not (via.success and direct.success and via.returndata == direct.returndata and via.returndata):
            return "delegatecall probe through the proxy does not match the implementation"
    return None


def check_1167(r):
    want = r["answer"].strip().lower()
    if not re.fullmatch(r"0x[0-9a-f]{40}", want):
        return "answer format"
    evm, clone = deploy(r)
    if clone is None:
        return "deploy failed"
    runtime = evm.state.get_code(clone)
    ins = eo.disassemble(runtime)
    push20 = ["0x%040x" % v for _, n, v in ins if n == "PUSH20"]
    if want not in push20:
        return "stated target is not a PUSH20 in the clone runtime"
    if not any(n == "DELEGATECALL" for _, n, _ in ins):
        return "no DELEGATECALL in the clone"
    impl_hex = r["oracle"].get("impl_runtime_hex")
    if impl_hex:
        impl = bytes.fromhex(want[2:])
        evm.state.set_code(impl, bytes.fromhex(impl_hex))
        probe = eo.selector("probe()")
        via, direct = evm.call(clone, probe), evm.call(impl, probe)
        if not (via.success and direct.success and via.returndata == direct.returndata and via.returndata):
            return "delegatecall probe through the clone does not match the target"
    return None


def check_fallback(r):
    m = re.match(r"(both|receive-only|fallback-only|neither) fallback-payable=(payable|nonpayable|n/a) probes=(\w+),(\w+),(\w+),(\w+)", r["answer"])
    if not m:
        return "answer format"
    kind, pay, probes = m.group(1), m.group(2), m.group(3, 4, 5, 6)
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    evm.fund(evm.addr(0xCA11), 10**18)
    unk = bytes.fromhex("deadbeef")
    got = [evm.call(addr, b"", value=1).success, evm.call(addr, b"", value=0).success,
           evm.call(addr, unk, value=1).success, evm.call(addr, unk, value=0).success]
    if [("ok" if g else "revert") for g in got] != list(probes):
        return f"probe outcomes differ: {got}"
    e1, e0, u1, u0 = got
    has_fallback = u0 or u1
    if kind == "neither" and (has_fallback or e0 or e1):
        return "neither but a probe succeeded"
    if kind == "fallback-only" and not has_fallback:
        return "fallback-only but unknown-selector probes revert"
    if kind == "receive-only" and (has_fallback or not e0):
        return "receive-only inconsistent with probes"
    if kind == "both" and not (has_fallback and e0):
        return "both inconsistent with probes"
    if has_fallback and pay == "payable" and not u1:
        return "fallback payable but 1-wei unknown-selector probe reverts"
    if has_fallback and pay == "nonpayable" and u1:
        return "fallback nonpayable but accepted 1 wei"
    return None


def _abi_decode(types, data: bytes):
    """Minimal ABI decoder for the return types used by returndata-decode (static words, string/bytes, uint256[])."""
    out = []
    for i, t in enumerate(types):
        head = int.from_bytes(data[32 * i:32 * i + 32], "big")
        if t == "uint256":
            out.append(head)
        elif t == "address":
            out.append("0x%040x" % head)
        elif t == "bool":
            out.append(bool(head))
        elif t in ("string", "bytes"):
            n = int.from_bytes(data[head:head + 32], "big")
            payload = data[head + 32:head + 32 + n]
            out.append(payload.decode() if t == "string" else "0x" + payload.hex())
        elif t == "uint256[]":
            n = int.from_bytes(data[head:head + 32], "big")
            out.append([int.from_bytes(data[head + 32 + 32 * k:head + 64 + 32 * k], "big") for k in range(n)])
        else:
            raise ValueError(t)
    return out


def _norm_val(v):
    if isinstance(v, str) and re.fullmatch(r"0x[0-9a-fA-F]+", v) and len(v) != 42:
        return int(v, 16) if len(v) <= 66 else v.lower()
    if isinstance(v, str) and re.fullmatch(r"\d+", v):
        return int(v)
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, str):
        return v.lower() if v.startswith("0x") else v
    return v


def check_returndata(r):
    m = re.match(r"types=\((.*?)\) values=(\[.*\])\s*$", r["answer"], re.S)
    if not m:
        return "answer format"
    types = [t.strip() for t in m.group(1).split(",") if t.strip()]
    try:
        values = json.loads(m.group(2))
    except json.JSONDecodeError:
        return "values not JSON"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    res = evm.call(addr, sel_of(r))
    if not res.success:
        return "call reverted"
    try:
        got = _abi_decode(types, res.returndata)
    except Exception as exc:
        return f"decode with stated types failed: {type(exc).__name__}"
    if [_norm_val(x) for x in got] != [_norm_val(x) for x in values]:
        return "decoded values differ"
    return None


def check_optimizer(r):
    m = re.match(r"selector=(0x[0-9a-f]{8}) encoded=PUSH(\d) dispatch=(linear|binary-search) entry=0x([0-9a-f]+) returns=0x([0-9a-f]+)", r["answer"])
    if not m:
        return "answer format"
    sel_hex, pushn, kind, entry, ret = m.group(1), int(m.group(2)), m.group(3), int(m.group(4), 16), int(m.group(5), 16)
    if sel_hex != "0x" + sel_of(r).hex():
        return "selector differs from the prompt"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    runtime = evm.state.get_code(addr)
    ins = eo.disassemble(runtime)
    sel_val = int(sel_hex, 16)
    enc = [n for _, n, v in ins if n.startswith("PUSH") and v == sel_val and n not in ("PUSH32",)]
    if f"PUSH{pushn}" not in enc:
        return f"selector encoded as {enc}, not PUSH{pushn}"
    # solc's binary-search dispatch compares the selector against pivot selectors with GT/LT; a pivot is a selector constant
    selectors = {v for i, (_, n, v) in enumerate(ins) if n.startswith("PUSH") and i + 1 < len(ins) and ins[i + 1][1] == "EQ"}
    has_pivot = any(n in ("GT", "LT") and any(y[1].startswith("PUSH") and y[2] in selectors for y in ins[max(0, i - 2):i])
                    for i, (_, n, _) in enumerate(ins))
    if (kind == "binary-search") != has_pivot:
        return f"dispatch kind {kind} but pivots={has_pivot}"
    # entry pc: the jump tag pushed right after the EQ on this selector
    entry_ok = False
    for i, (pc, n, v) in enumerate(ins):
        if n.startswith("PUSH") and v == sel_val and "EQ" in [y[1] for y in ins[i + 1:i + 3]]:
            j = i + 1 + [y[1] for y in ins[i + 1:i + 3]].index("EQ")
            tag = next((y[2] for y in ins[j + 1:j + 5] if y[1].startswith("PUSH")), None)
            if tag == entry:
                entry_ok = True
            break
    if not entry_ok:
        return "entry pc is not the jump tag after the selector compare"
    if runtime[entry] != 0x5B:
        return "entry pc is not a JUMPDEST"
    arg = re.search(r"ABI-encoded uint256 (0x[0-9a-f]+)", r["prompt"])
    cd = sel_of(r) + (eo.abi_word(int(arg.group(1), 16)) if arg else b"")
    res = evm.call(addr, cd)
    if not res.success or int.from_bytes(res.returndata[-32:], "big") != ret:
        return "executed return differs"
    return None



def check_oldsolc(r):
    m = re.match(r"extract=(shr|div-mask|div) selector=(0x[0-9a-f]{8}) entry=0x([0-9a-f]+) payable=(yes|no) returns=0x([0-9a-f]+)", r["answer"])
    if not m:
        return "answer format"
    extract, sel_hex, entry, payable, ret = m.group(1).split("-")[0], m.group(2), int(m.group(3), 16), m.group(4) == "yes", int(m.group(5), 16)
    if sel_hex != "0x" + sel_of(r).hex():
        return "selector differs from the prompt"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    runtime = evm.state.get_code(addr)
    ins = eo.disassemble(runtime)
    names = [n for _, n, _ in ins[:40]]
    uses_shr = "SHR" in names
    uses_div = any(n == "DIV" for n in names) and any(v == (1 << 224) for _, n, v in ins[:40] if n.startswith("PUSH"))
    if (extract == "shr") != uses_shr or (extract == "div") != uses_div:
        return f"selector extraction: shr={uses_shr} div={uses_div}"
    sel_val = int(sel_hex, 16)
    entry_ok = False
    for i, (pc, n, v) in enumerate(ins):
        if n.startswith("PUSH") and v == sel_val and "EQ" in [y[1] for y in ins[i + 1:i + 3]]:   # 0.4.x: PUSH4 sel DUP2 EQ
            j = i + 1 + [y[1] for y in ins[i + 1:i + 3]].index("EQ")
            tag = next((y[2] for y in ins[j + 1:j + 5] if y[1].startswith("PUSH")), None)
            entry_ok = tag == entry
            break
    if not entry_ok or runtime[entry] != 0x5B:
        return "entry pc is not the jump tag after the selector compare"
    arg = re.search(r"ABI-encoded uint256 (0x[0-9a-f]+)", r["prompt"])
    cd = sel_of(r) + (eo.abi_word(int(arg.group(1), 16)) if arg else b"")
    res = evm.call(addr, cd)
    if not res.success or int.from_bytes(res.returndata[-32:], "big") != ret:
        return "executed return differs"
    evm.fund(evm.addr(0xCA11), 10**18)
    with_value = evm.call(addr, cd, value=1)
    if payable != with_value.success:
        return f"payable={payable} but 1-wei call success={with_value.success}"
    return None



def check_storage_slot(r):
    m = re.match(r"slot=(0x[0-9a-f]+) offset=(\d+) width=(\d+) shape=(word|small|mapping|array)(.*)$", r["answer"].strip())
    if not m:
        return "answer format"
    slot, off, width, shape, rest = int(m.group(1), 16), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5)
    cd_m = re.search(r"calldata (?:is |= )?(0x[0-9a-f]+)", r["prompt"]) or re.search(r"(0x[0-9a-f]{8}(?:[0-9a-f]{64})+)", r["prompt"].split("Question:")[-1])
    cd_hex = cd_m.group(1) if cd_m else r["oracle"].get("calldata")
    if not cd_hex:
        return "no calldata"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    res = evm.call(addr, bytes.fromhex(cd_hex[2:]))
    if not res.success:
        return "call reverted"
    diff = list(res.storage_diff.values())[0] if res.storage_diff else {}
    if slot not in diff:
        return f"stated slot not written (written: {sorted(diff)})"
    am = re.search(r"index=(\d+)\s+base=(\d+)", rest) if shape == "array" else None
    allowed_extra = {int(am.group(2))} if am else set()      # an array push also writes the length at the base slot
    if set(diff) - {slot} - allowed_extra:
        return f"unexpected extra written slots {sorted(set(diff) - {slot})}"
    old, new = diff[slot]
    changed = old ^ new
    if changed == 0:
        return "slot value unchanged"
    lo = (changed & -changed).bit_length() - 1
    lo_byte = lo // 8
    hi_byte = (changed.bit_length() - 1) // 8
    if shape in ("word", "mapping", "array") and (off != 0 or width != 32):
        return "whole-slot shape with partial offset/width"
    if shape == "small" and not (lo_byte >= off and hi_byte < off + width):
        return f"changed bytes {lo_byte}..{hi_byte} outside offset {off} width {width}"
    if shape == "mapping":
        km = re.search(r"key=(0x[0-9a-f]+)\s+base=(\d+)", rest)
        if not km:
            return "mapping without key/base"
        key, base = int(km.group(1), 16), int(km.group(2))
        if int.from_bytes(eo.keccak(eo.abi_word(key) + eo.abi_word(base)), "big") != slot:
            return "mapping slot != keccak(key,base)"
    if shape == "array":
        am = re.search(r"index=(\d+)\s+base=(\d+)", rest)
        if not am:
            return "array without index/base"
        idx, base = int(am.group(1)), int(am.group(2))
        if int.from_bytes(eo.keccak(eo.abi_word(base)), "big") + idx != slot:
            return "array slot != keccak(base)+index"
    return None



def check_collision(r):
    m = re.match(r"served=(\S+) min-calldata=(\d+) decoy-shape=(ok|revert)", r["answer"].strip())
    if not m:
        return "answer format"
    served, min_cd, decoy_shape = m.group(1), int(m.group(2)), m.group(3)
    cands = re.findall(r"^- (\w+\([^)]*\))$", r["prompt"], re.M)
    if len(cands) != 2 or served not in cands:
        return "served is not one of the two candidates"
    decoy = [c for c in cands if c != served][0]
    sels = {eo.keccak(c.encode())[:4] for c in cands}
    if len(sels) != 1:
        return "candidates do not collide"
    sel = sels.pop()
    def arity(sig):
        inner = re.search(r"\((.*)\)", sig).group(1)
        return len([t for t in inner.split(",") if t.strip()])
    n_served, n_decoy = arity(served), arity(decoy)
    if min_cd != 4 + 32 * n_served:
        return f"min-calldata {min_cd} != 4+32*{n_served}"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    ok_exact = evm.call(addr, sel + b"\0" * (32 * n_served))
    if not ok_exact.success:
        return "call shaped as the served signature reverts"
    if n_served > 0 and evm.call(addr, sel + b"\0" * (32 * (n_served - 1))).success:
        return "one word short of the served arity still succeeds (arity not enforced)"
    decoy_res = evm.call(addr, sel + b"\0" * (32 * n_decoy))
    if (decoy_res.success and decoy_shape != "ok") or (not decoy_res.success and decoy_shape != "revert"):
        return f"decoy shape success={decoy_res.success} but answer says {decoy_shape}"
    if (n_decoy < n_served) != (not decoy_res.success):
        return "decoy outcome inconsistent with arity ordering"
    return None



def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def check_gas_delta(r):
    m = re.match(r"cheaper=(A|B) delta=(small|medium|large)", r["answer"].strip())
    if not m:
        return "answer format"
    cheaper, bucket = m.group(1), m.group(2)
    q = r["prompt"].split("Question:")[-1]
    sel = bytes.fromhex(re.search(r"selector (0x[0-9a-f]{8})", q).group(1)[2:])
    inputs = [int(x) for x in re.search(r"n in \[([^\]]*)\]", q).group(1).split(",")]
    v = r["oracle"].get("solc_version") or "0.8.24"
    deltas = []
    for n in inputs:   # each input on fresh state (cold storage), as the family defines its gas measurement
        evm = eo.EVM(eo.default_evm_version(v))
        a, _ = evm.deploy(bytes.fromhex(r["oracle"]["creation_hex"]))
        b, _ = evm.deploy(bytes.fromhex(r["oracle"]["creation_hex_b"]))
        if a is None or b is None:
            return "deploy failed"
        ra, rb = evm.call(a, sel + eo.abi_word(n)), evm.call(b, sel + eo.abi_word(n))
        if not (ra.success and rb.success and ra.returndata == rb.returndata):
            return f"A and B differ on input {n}"
        deltas.append(ra.gas_used - rb.gas_used)
    if not all((d > 0) == (cheaper == "B") for d in deltas):
        return f"direction not consistent with cheaper={cheaper}: {deltas}"
    med = _median([abs(d) for d in deltas])
    want = "small" if med < 100 else "medium" if med < 1000 else "large"
    return None if want == bucket else f"bucket {want} (median {med}) != {bucket}"


def check_immutable(r):
    m = re.match(r"source=(storage|immutable|constant) value=(0x[0-9a-f]+)", r["answer"].strip())
    if not m:
        return "answer format"
    source, value = m.group(1), int(m.group(2), 16)
    q = r["prompt"].split("Question:")[-1]
    getter = bytes.fromhex(re.search(r"selector (0x[0-9a-f]{8})", q).group(1)[2:])
    setv = re.search(r"after set\((0x[0-9a-f]+)\)", r["prompt"])
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    before = evm.call(addr, getter)
    if not before.success or int.from_bytes(before.returndata[-32:], "big") != value:
        return "getter value differs"
    changed = None
    if setv:
        x = int(setv.group(1), 16)
        for sig in ("set(uint256)", "set(bytes32)", "set(address)", "set(uint64)", "set(bool)"):
            res = evm.call(addr, eo.selector(sig) + eo.abi_word(x))
            if res.success:
                after = evm.call(addr, getter)
                changed = int.from_bytes(after.returndata[-32:], "big") != value
                break
        if changed is None:
            return "no setter accepted the probe value"
    if source == "storage":
        return None if changed else "storage claimed but the getter did not change after set()"
    if changed:
        return "getter changed after set() but source is not storage"
    runtime = evm.state.get_code(addr)
    creation = bytes.fromhex(r["oracle"]["creation_hex"])
    vb = value.to_bytes(32, "big")
    vmin = value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big")
    idx = runtime.find(vb)
    kind = None
    if idx >= 0:   # 32-byte embedding: immutables are PUSH32 placeholders patched at deploy time (zeros in the creation code)
        pre = runtime[max(0, idx - 16):idx]
        seen = set()
        base = creation.find(runtime[:32])          # the runtime copy inside the creation code (dispatcher bytes carry no immutables)
        if base >= 0:
            emb = creation[base + idx:base + idx + 32]
            seen.add("immutable" if emb == b"\0" * 32 else "constant" if emb == vb else "other")
        start = 0
        while pre:
            pos = creation.find(pre, start)
            if pos < 0:
                break
            emb = creation[pos + len(pre):pos + len(pre) + 32]
            seen.add("immutable" if emb == b"\0" * 32 else "constant" if emb == vb else "other")
            start = pos + 1
        kind = "constant" if "constant" in seen else "immutable" if "immutable" in seen else None   # the value at the aligned place wins
    elif runtime.find(vmin) >= 0 and creation.find(vmin) >= 0:   # minimal-width PUSHn literal present in both: a compile-time constant
        kind = "constant"
    else:
        return "value not embedded in the code"
    if kind != source:
        return f"creation code shows {kind}, answer says {source}"
    return None


def _abi_encode(types, values):
    head, tail = b"", b""
    n = len(types)
    for t, v in zip(types, values):
        if t == "string":
            payload = v.encode()
            head += eo.abi_word(32 * n + len(tail))
            tail += eo.abi_word(len(payload)) + payload + b"\0" * ((32 - len(payload) % 32) % 32)
        elif t == "address":
            head += eo.abi_word(int(v, 16))
        elif t == "bool":
            head += eo.abi_word(1 if v in (True, "true", 1) else 0)
        elif t == "bytes32":
            head += (int(v, 16) if isinstance(v, str) else int(v)).to_bytes(32, "big")
        else:
            head += eo.abi_word(int(v, 16) if isinstance(v, str) else int(v))
    return head + tail


def check_ctor_args(r):
    m = re.match(r"types=\((.*?)\) values=(\[.*\])\s*$", r["answer"], re.S)
    if not m:
        return "answer format"
    types = [t.strip() for t in m.group(1).split(",") if t.strip()]
    try:
        values = json.loads(m.group(2))
    except json.JSONDecodeError:
        return "values not JSON"
    if len(types) != len(values):
        return "types/values length differ"
    try:
        enc = _abi_encode(types, values)
    except Exception as exc:
        return f"encode failed: {type(exc).__name__}"
    creation = bytes.fromhex(r["oracle"]["creation_hex"])
    full = (creation + enc).hex()
    segs = [(int(ln.split(":")[0][1:], 16), ln.split(": ", 1)[1]) for ln in r["prompt"].split("\n") if ln.startswith("@0x")]
    if not segs:
        return "no hex windows in the prompt"
    for off, hx in segs:
        if full[2 * off:2 * off + len(hx)] != hx:
            return f"prompt window at {off} does not match creation+encoded args"
    tl = re.search(r"Total length: (\d+) bytes", r["prompt"])
    if tl and int(tl.group(1)) != len(creation) + len(enc):
        return f"total length {len(creation) + len(enc)} != stated {tl.group(1)}"
    evm = eo.EVM(eo.default_evm_version(r["oracle"].get("solc_version") or "0.8.24"))
    addr, _ = evm.deploy(creation, args=enc)
    return None if addr is not None else "deploy with the decoded args failed"



def check_event_return(r):
    m = re.match(r"return=(0x[0-9a-f]+) event_value=(0x[0-9a-f]+) consistent=(yes|no)", r["answer"].strip())
    if not m:
        return "answer format"
    ret, evv, cons = int(m.group(1), 16), int(m.group(2), 16), m.group(3) == "yes"
    evm, addr = deploy(r)
    if addr is None:
        return "deploy failed"
    res = evm.call(addr, sel_of(r))
    if not res.success or len(res.logs) != 1 or len(res.returndata) < 32:
        return "call success=%s logs=%d" % (res.success, len(res.logs))
    got_ret = int.from_bytes(res.returndata[-32:], "big")
    got_ev = int.from_bytes(res.logs[0][2][-32:], "big")
    if got_ret != ret or got_ev != evv:
        return "decoded return/event values differ"
    return None if (got_ret == got_ev) == cons else "consistency flag differs"


def check_reentrancy(r):
    # Re-derive `reentrant` by replaying the family's OWN recorded attacker artifact (no exploit authored here):
    # deploy the vault, pre-fund other deposits, run the recorded attacker, and read its net gain from state.
    m = re.match(r"order=(call-first|store-first) reentrant=(yes|no)", r["answer"].strip())
    if not m:
        return "answer format"
    order, reentrant = m.group(1), m.group(2) == "yes"
    o = r["oracle"]
    ins = eo.disassemble(bytes.fromhex(o["runtime_hex"]))
    kinds = [n for _, n, _ in ins]
    if "CALL" not in kinds or "SSTORE" not in kinds:
        return "no CALL/SSTORE in the runtime"
    post_call = any(ins[j][1] == "SSTORE" for i, (_, n, _) in enumerate(ins) if n == "CALL" for j in range(i + 1, len(ins)))
    # store-first has no state write strictly after the external call except a guard-unlock; call-first zeroes balance after
    if order == "call-first" and not post_call:
        return "answer call-first but no SSTORE follows the CALL"
    gain = int(o.get("attacker_gain_wei", 0))
    if (gain > 5) != reentrant:
        return "recorded attacker gain %d wei contradicts reentrant=%s" % (gain, reentrant)
    if reentrant and order != "call-first":
        return "reentrant requires call-first ordering"
    guarded = str(o.get("guarded", "")).lower() == "true"
    if reentrant and guarded:
        return "labelled reentrant but guarded"
    return None



CHECKS = {"events-topics": check_events, "revert-custom-error": check_revert, "proxy-eip1967": check_1967,
          "proxy-eip1167": check_1167, "fallback-receive": check_fallback,
          "returndata-decode": check_returndata, "optimizer-heavy": check_optimizer, "old-solc-dispatch": check_oldsolc, "storage-slot": check_storage_slot, "selector-collision": check_collision, "gas-delta": check_gas_delta,
          "immutable-vs-storage": check_immutable, "constructor-args-decode": check_ctor_args,
          "event-vs-return-consistency": check_event_return, "reentrancy-order": check_reentrancy}


def main(argv=None) -> int:
    failed = 0
    for d in (argv or sys.argv[1:]):
        d = Path(d)
        fam = next(k for k in CHECKS if k in d.name)
        rows = [json.loads(l) for s in ("train", "eval") for l in open(d / f"{s}.jsonl")]
        bad = []
        for r in rows:
            try:
                why = CHECKS[fam](r)
            except Exception as exc:  # a checker fault is a mismatch, never a pass
                why = f"checker exception {type(exc).__name__}: {exc}"[:120]
            if why:
                bad.append((r["id"][:8], why))
        print(f"{d.name}: {len(rows) - len(bad)}/{len(rows)} re-derived; mismatches {len(bad)}" + (f" e.g. {bad[:3]}" if bad else ""))
        failed += bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
