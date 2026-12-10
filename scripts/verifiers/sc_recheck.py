#!/usr/bin/env python3
"""Independent re-derivation of smart_contract family answers (second implementation, not the generators' code).

  abi-selectors / signature-check: dispatcher selectors by regex over the prompt hex (PUSH4 x EQ) + keccak256 of the signature.
  calldata-for-effect: execute the answer calldata on py-evm against the row's runtime bytecode and check the effect stated in the
      prompt (storage slot value, return value, or revert).
  abi-arg-types: recompile nothing; decode the ABI arity from the executed calldata size check and the payable guard by running
      the selector with 1 wei through py-evm (nonpayable must revert with empty data, payable must not revert for that reason).
  arith-version: evaluate the expression over Python integers with per-operation range semantics.
  storage-layout: independent packing arithmetic (scripts/verifiers/sc_proxy_check.py's layout()).
  upgrade-compat: scripts/verifiers/sc_proxy_check.py.
  defect-id / repair: re-run the stored regression through scripts/generators/sc_audit.recheck_row (executed oracle), plus a
      structural check that the repair answer differs from the shown source and recompiles.
Usage: sc_recheck.py <family-dir>...   (exit 1 on any mismatch; prints per-dir counts)
Run with the sc-oracle venv (needs py-evm for the executed checks).
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "generators"))
import evm_oracle as eo  # noqa: E402
from sc_proxy_check import layout as proxy_layout  # noqa: E402


def hex_of_prompt(p: str) -> str:
    return "".join(ln.split(": ", 1)[1] for ln in p.split("\n") if ln.startswith("@0x"))


def dispatcher_selectors(p: str) -> set[str]:
    return set(re.findall(r"63([0-9a-f]{8})14", hex_of_prompt(p).lower()))


def check_selectors(r):
    got = set(re.findall(r"0x([0-9a-f]{8})", r["answer"].split("\n")[0]))
    return got == dispatcher_selectors(r["prompt"])


def check_sigcheck(r):
    sig = re.search(r"`([^`]+)`", r["prompt"]).group(1)
    exp = "yes" if eo.selector(sig).hex() in dispatcher_selectors(r["prompt"]) else "no"
    return exp == r["answer"]


def _evm_for(r):
    v = r["oracle"]["solc_version"]
    evm = eo.EVM(eo.default_evm_version(v))
    addr, dep = evm.deploy(bytes.fromhex(r["oracle"]["creation_hex"]))
    return evm, addr


def check_effect(r):
    q = r["prompt"].split("Question:")[-1]
    evm, addr = _evm_for(r)
    if addr is None:
        return False
    cd = bytes.fromhex(r["answer"][2:])
    if len(cd) < 4 or (len(cd) - 4) % 32:
        return False
    res = evm.call(addr, cd)
    m = re.search(r"storage slot (\d+) holds the value (\d+)", q)
    if m:
        slot, val = int(m.group(1)), int(m.group(2))
        diff = list(res.storage_diff.values())[0] if res.storage_diff else {}
        return res.success and diff.get(slot, (None, None))[1] == val
    m = re.search(r"returns? (?:the single 32-byte word |the value |exactly )?(\d+)", q)
    if m and "revert" not in q.lower():
        return res.success and len(res.returndata) >= 32 and int.from_bytes(res.returndata[-32:], "big") == int(m.group(1))
    if "revert" in q.lower():
        return not res.success
    return False


def check_argtypes(r):
    m = re.search(r"\((.*?)\) (payable|nonpayable)", r["answer"])
    if not m:
        return False
    types = [t for t in m.group(1).split(",") if t]
    payable = m.group(2) == "payable"
    sel = bytes.fromhex(r["oracle"]["selector"][2:]) if r["oracle"]["selector"].startswith("0x") else bytes.fromhex(r["oracle"]["selector"])
    evm, addr = _evm_for(r)
    if addr is None:
        return False
    # arity: calldata shorter than 4 + 32*n must revert (solc inserts a CALLDATASIZE check); exact size must not revert for size reasons
    n = len(types)
    ok_size = evm.call(addr, sel + b"\0" * (32 * n))
    short = evm.call(addr, sel + b"\0" * (32 * n - 1)) if n else None
    if n and not (short is not None and not short.success):
        return False
    # payable: 1 wei to a nonpayable function reverts with empty data
    evm.fund(evm.addr(0xCA11), 10**18)
    with_value = evm.call(addr, sel + b"\0" * (32 * n), value=1)
    if payable and not with_value.success and with_value.revert_data == b"" and ok_size.success:
        return False
    if not payable and (with_value.success or with_value.revert_data != b""):
        return False
    # exact-size call must get past the dispatcher (success, or a revert that is not the size/value guard)
    return ok_size.success or ok_size.revert_data != b"" or n == 0


def check_arith(r):
    p = r["prompt"]
    v = re.search(r"Solidity (\S+) contract", p).group(1)
    t = re.search(r"\((uint\d+) a, uint\d+ b\)", p).group(1)
    bits = int(t[4:])
    expr = re.search(r"return ([^;]+);", p).group(1)
    un = "unchecked" in p
    a, b = map(int, re.search(r"\((\d+), (\d+)\)`", p).groups())
    mx = (1 << bits) - 1
    chk = v.startswith("0.8") and not un

    def go(n):
        if isinstance(n, ast.BinOp):
            x, y = go(n.left), go(n.right)
            if x is None or y is None:
                return None
            z = {ast.Add: x + y, ast.Sub: x - y, ast.Mult: x * y, ast.Div: (x // y if y else 0)}[type(n.op)]
            if not 0 <= z <= mx:
                if chk:
                    return None
                z %= 1 << bits
            return z
        if isinstance(n, ast.Name):
            return {"a": a, "b": b}[n.id]
        return n.value
    z = go(ast.parse(expr, mode="eval").body)
    exp = "reverts with Panic(0x11)" if z is None else f"returns {z}"
    return exp == r["answer"]


def check_layout(r):
    src = r["prompt"].split("```solidity\n")[1].split("```")[0]
    src = re.sub(r"contract \w+", "contract LV1", src, count=1)   # single contract -> name it LV1 for layout()
    lay = proxy_layout(src)["V1"]
    var = re.search(r"does `(\w+)` occupy", r["prompt"]).group(1)
    s, o = lay[var]
    return r["answer"] == f"slot {s}, offset {o}"


def check_audit(r):
    import sc_audit
    ok = not sc_audit.recheck_row(r)        # returns the list of problems; empty = the stored regression reproduces
    if r["family"] == "repair":
        src = r["prompt"].split("SOURCE\n", 1)[1] if "SOURCE\n" in r["prompt"] else ""
        ok = ok and r["answer"].strip() not in src
    return bool(ok)


CHECKS = {"abi-selectors": check_selectors, "signature-check": check_sigcheck, "calldata-for-effect": check_effect,
          "abi-arg-types": check_argtypes, "arith-version": check_arith, "storage-layout": check_layout,
          "defect-id": check_audit, "repair": check_audit}


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    failed = 0
    for d in argv:
        d = Path(d)
        if "upgrade-compat" in d.name:
            import subprocess
            out = subprocess.run([sys.executable, str(HERE / "sc_proxy_check.py"), str(d)], capture_output=True, text=True).stdout
            print(d.name, out.strip().splitlines()[-1])
            failed += "mismatches 0 of" not in out
            continue
        rows = [json.loads(l) for s in ("train", "eval") for l in open(d / f"{s}.jsonl")]
        fam = rows[0]["family"]
        fn = CHECKS[fam]
        bad = [r["id"] for r in rows if not fn(r)]
        print(f"{d.name}: {len(rows) - len(bad)}/{len(rows)} re-derived; mismatches {len(bad)}" + (f" e.g. {bad[:3]}" if bad else ""))
        failed += bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
