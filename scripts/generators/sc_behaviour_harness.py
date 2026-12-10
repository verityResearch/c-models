#!/usr/bin/env python3
"""Smart-contract BEHAVIOUR harness (D-20261002-135): label = the evm_oracle receipt of ONE question call, never the agent's claim.

An agent authors a contract, a call sequence and ONE asked observable (outcome / returndata / events / storage) plus a
source-grounded THINK (a walk of guards and effects with concrete values). This harness compiles with the sha-pinned solc,
runs setup calls then the question call on the offline py-evm, and renders the ANSWER from the receipt:
  outcome    : `succeeds` | `reverts: <reason>`      reason = Error("msg") | Panic(0xNN) | CustomError(arg, ...) | empty revert
  returndata : 0x-hex returndata | `reverts: <reason>`
  events     : ordered `Name(arg=value, ...)` list (decoded from the ABI) | `no events` | `reverts: <reason>`
  storage    : `slot N: old -> new` lines of the contract (sorted) | `no storage change` | `reverts: <reason>`
Verification beyond the final answer (thin-gold lesson: the verifier is the ceiling):
  (a) the agent's claimed_answer must equal the rendered answer; (b) the decision (`outcome`, `reason_token`) must match the
  receipt and the think must contain the reason token (revert rows) ; (c) think shape: >=3 lines, >=2 with a concrete value and
  `->`/`=`; events asks name every emitted event in order; storage asks mention every new slot value; (d) KNOCK-OUT probe for
  reverts: `knockout_source` (the claimed failing check removed) is recompiled and the same sequence must NOT revert with the same
  revert data; (e) tools/verifiers/sc_behaviour_recheck.py re-executes the stored specs at filing.

    ~/sc-oracle/evm-venv/bin/python scripts/generators/sc_behaviour_harness.py --specs specs.jsonl --family <slug> --outdir <dir>
Spec per line: {"solc_version","optimizer_runs","source","contract","constructor_args_hex","setup_calls":[...],
  "call":{"sig","args_hex","caller","value"}, "ask":"outcome|returndata|events|storage", "claimed_answer",
  "decision":{"outcome":"succeeds|reverts","reason_token":"..."}, "think_lines":[...], "knockout_source": optional (reverts), "split"}"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "verifiers"))
import evm_oracle as O  # noqa: E402

DEPLOYER = bytes.fromhex("00" * 19 + "01")
ERROR_SEL = bytes.fromhex("08c379a0")
PANIC_SEL = bytes.fromhex("4e487b71")
ASKS = ("outcome", "returndata", "events", "storage")
_CONCRETE = re.compile(r"(0x[0-9a-fA-F]+|\d)")


def norm_hex(x) -> str:
    s = (x or "").strip()
    return s[2:].lower() if s[:2].lower() == "0x" else s.lower()


def _word(data: bytes, i: int) -> bytes:
    return data[32 * i:32 * i + 32]


def _fmt(typ: str, w: bytes) -> str:
    n = int.from_bytes(w, "big")
    if typ.startswith("uint"):
        return str(n)
    if typ.startswith("int"):
        return str(int.from_bytes(w, "big", signed=True))
    if typ == "address":
        return "0x" + w[12:].hex()
    if typ == "bool":
        return "true" if n else "false"
    return "0x" + w.hex()


def _static(typ: str) -> bool:
    return typ.startswith(("uint", "int", "address", "bool", "bytes32"))


def _sig(item) -> str:
    return f"{item['name']}({','.join(i['type'] for i in item.get('inputs', []))})"


def _selector(sig: str) -> bytes:
    return O.keccak(sig.encode())[:4]


def render_reason(abi, rd: bytes) -> str:
    if not rd:
        return "empty revert"
    sel, body = rd[:4], rd[4:]
    if sel == ERROR_SEL and len(body) >= 64:
        off = int.from_bytes(body[:32], "big")
        ln = int.from_bytes(body[off:off + 32], "big")
        return 'Error("%s")' % body[off + 32: off + 32 + ln].decode("utf-8", "replace")
    if sel == PANIC_SEL and len(body) >= 32:
        return "Panic(0x%02x)" % int.from_bytes(body[:32], "big")
    for it in abi:
        if it.get("type") == "error" and _selector(_sig(it)) == sel:
            args = []
            for i, inp in enumerate(it.get("inputs", [])):
                args.append(_fmt(inp["type"], _word(body, i)) if _static(inp["type"]) else "...")
            return f"{it['name']}({', '.join(args)})"
    return "unknown revert 0x" + rd.hex()


def render_events(abi, logs) -> str:
    if not logs:
        return "no events"
    by_topic = {int.from_bytes(O.keccak(_sig(it).encode()), "big"): it for it in abi if it.get("type") == "event"}
    out = []
    for _addr, topics, data in logs:
        it = by_topic.get(topics[0]) if topics else None
        if it is None:
            out.append("<anonymous event 0x%s>" % (data.hex() or "empty"))
            continue
        ti, di, parts = 1, 0, []
        for inp in it.get("inputs", []):
            if inp.get("indexed"):
                w = topics[ti].to_bytes(32, "big") if isinstance(topics[ti], int) else bytes(topics[ti])
                ti += 1
                parts.append(f"{inp['name']}={_fmt(inp['type'], w) if _static(inp['type']) else '0x' + w.hex()}")
            else:
                parts.append(f"{inp['name']}={_fmt(inp['type'], _word(data, di)) if _static(inp['type']) else '...'}")
                di += 1
        out.append(f"{it['name']}({', '.join(parts)})")
    return "; ".join(out)


def render_storage(diff, addr) -> str:
    key = "0x" + addr.hex()
    slots = diff.get(key, {})
    if not slots:
        return "no storage change"
    return "; ".join(f"slot {s}: {o} -> {n}" for s, (o, n) in sorted(slots.items()))


def run_sequence(spec, source=None):
    ver = spec["solc_version"]
    comp = O.compile(source or spec["source"], ver, optimizer_runs=spec.get("optimizer_runs"), contract=spec.get("contract"))
    name = spec.get("contract") or next(iter(comp))
    c = comp[name]
    evm = O.EVM()
    cargs = bytes.fromhex(norm_hex(spec.get("constructor_args_hex", "")))
    addr, _ = evm.deploy(c.creation, deployer=DEPLOYER, args=cargs)
    if addr is None:
        raise O.OracleError("constructor reverted")
    for _who in {int(x.get("caller", 0xca11)) for x in [*(spec.get("setup_calls") or []), spec["call"]] if int(x.get("value", 0))}:
        evm.fund(bytes.fromhex("%040x" % _who), 10**18)
    for i, sc in enumerate(spec.get("setup_calls", []) or []):
        caller = bytes.fromhex("%040x" % int(sc.get("caller", 0xca11)))
        sr = evm.call(addr, O.selector(sc["sig"]) + bytes.fromhex(norm_hex(sc.get("args_hex", ""))),
                      value=int(sc.get("value", 0)), caller=caller)
        if not sr.success:
            raise O.OracleError(f"setup call {i} reverted")
    call = spec["call"]
    mcaller = bytes.fromhex("%040x" % int(call.get("caller", 0xca11)))
    res = evm.call(addr, O.selector(call["sig"]) + bytes.fromhex(norm_hex(call.get("args_hex", ""))),
                   value=int(call.get("value", 0)), caller=mcaller)
    return c, addr, res


def render_answer(ask, c, addr, res) -> str:
    if not res.success:
        reason = render_reason(c.abi, res.revert_data)
        return "reverts: " + reason
    if ask == "outcome":
        return "succeeds"
    if ask == "returndata":
        return "0x" + res.returndata.hex()
    if ask == "events":
        return render_events(c.abi, res.logs)
    return render_storage(res.storage_diff, addr)


def check_think(spec, answer, res, c, addr):
    lines = [l for l in (spec.get("think_lines") or []) if str(l).strip()]
    if len(lines) < 3:
        return "think has fewer than 3 lines"
    concrete = [l for l in lines if _CONCRETE.search(l) and ("->" in l or "=" in l)]
    if len(concrete) < 2:
        return "think has fewer than 2 concrete-value lines with -> or ="
    dec = spec.get("decision") or {}
    want = "succeeds" if res.success else "reverts"
    if dec.get("outcome") != want:
        return f"decision outcome {dec.get('outcome')!r} != receipt {want!r}"
    text = "\n".join(lines)
    if not res.success:
        tok = dec.get("reason_token") or ""
        if not tok or tok not in answer:
            return f"reason_token {tok!r} not in rendered reason {answer!r}"
        if tok not in text:
            return "think never names the reason token"
    elif spec["ask"] == "events":
        pos = 0
        for ev in [e.split("(")[0] for e in answer.split("; ")] if answer != "no events" else []:
            j = text.find(ev, pos)
            if j < 0:
                return f"think does not name emitted event {ev} in order"
            pos = j + len(ev)
    elif spec["ask"] == "storage" and answer != "no storage change":
        for _s, (_o, n) in res.storage_diff.get("0x" + addr.hex(), {}).items():
            if str(n) not in text and hex(n) not in text.lower():
                return f"think never states new storage value {n}"
    return None


def knockout_probe(spec, res):
    ks = spec.get("knockout_source")
    if res.success:
        return {"applicable": False}
    if not ks or ks.strip() == spec["source"].strip():
        return {"applicable": True, "ok": False, "why": "no distinct knockout_source"}
    try:
        _c, _a, kres = run_sequence(spec, ks)
    except Exception as e:  # knockout must at least compile and set up
        return {"applicable": True, "ok": False, "why": f"knockout failed to run: {type(e).__name__}: {str(e)[:120]}"}
    ok = kres.success or kres.revert_data != res.revert_data
    return {"applicable": True, "ok": ok, "knockout_success": kres.success,
            "knockout_revert_data": "0x" + kres.revert_data.hex()}


def build_prompt(spec):
    call = spec["call"]
    cargs = norm_hex(spec.get("constructor_args_hex", ""))
    ctor = f"\nConstructor args (abi-encoded): 0x{cargs}" if cargs else ""
    setup = ""
    scs = spec.get("setup_calls", []) or []
    if scs:
        setup = "\nFirst these setup calls run in order (each succeeds):\n" + "\n".join(
            f"  - {s['sig']} args 0x{norm_hex(s.get('args_hex',''))} from 0x{int(s.get('caller',0xca11)):040x}"
            + (f" value {int(s['value'])}" if int(s.get("value", 0)) else "") for s in scs)
    val = f" with value {int(call['value'])} wei" if int(call.get("value", 0)) else ""
    q = {"outcome": "Does the call succeed or revert? If it reverts, give the exact reason (Error(\"msg\"), Panic(0xNN) or the custom error with its arguments). Answer `succeeds` or `reverts: <reason>`.",
         "returndata": "Give the exact returndata (0x-hex); if it reverts, answer `reverts: <reason>`.",
         "events": "List the events the call emits, in order, as `Name(arg=value, ...)` separated by `; ` (`no events` if none); if it reverts, answer `reverts: <reason>`.",
         "storage": "Give the storage slots of the contract that change, as `slot N: old -> new` separated by `; ` (`no storage change` if none); if it reverts, answer `reverts: <reason>`."}[spec["ask"]]
    return (f"A contract is deployed with the pinned solc {spec['solc_version']} (optimizer_runs={spec.get('optimizer_runs')}).{ctor}{setup}\n"
            f"Then this call is made from 0x{int(call.get('caller', 0xca11)):040x}{val}: {call['sig']} with abi-encoded args 0x{norm_hex(call.get('args_hex', ''))}.\n"
            f"{q}\nSOURCE\n{spec['source']}")


_SOL_KW = {"contract", "function", "external", "public", "internal", "private", "view", "pure", "returns", "return", "if", "else", "for", "while",
           "require", "revert", "assert", "emit", "event", "error", "modifier", "mapping", "address", "uint256", "uint", "int256", "bool", "bytes32",
           "memory", "storage", "calldata", "msg", "sender", "value", "payable", "constructor", "pragma", "solidity", "library", "is", "new",
           "true", "false", "indexed", "struct", "unchecked", "virtual", "override", "immutable", "constant", "this", "delete"}


def canonical_form(source: str) -> str:
    """Structure fingerprint: comments/strings/numbers/identifiers stripped (keywords kept), so renamed or renumbered twins collide."""
    t = re.sub(r"/\*.*?\*/", " ", source, flags=re.S)
    t = re.sub(r"//[^\n]*", " ", t)
    t = re.sub(r'"(?:\\.|[^"\\])*"', '""', t)
    t = re.sub(r"\b0x[0-9a-fA-F]+\b|\b\d+\b", "N", t)
    t = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: m.group(0) if m.group(0) in _SOL_KW or m.group(0) == "N" else "id", t)
    return hashlib.sha256(re.sub(r"\s+", " ", t).strip().encode()).hexdigest()[:16]


def process(spec):
    """-> (row dict | None, drop reason | None). Pure function of the spec (used by the recheck too)."""
    if spec.get("ask") not in ASKS:
        return None, f"bad ask {spec.get('ask')!r}"
    c, addr, res = run_sequence(spec)
    if res.error == "timeout":
        return None, "call timed out"
    answer = render_answer(spec["ask"], c, addr, res)
    claimed = (spec.get("claimed_answer") or "").strip()
    if claimed != answer:
        return None, f"prediction {claimed!r} != executed {answer!r}"
    why = check_think(spec, answer, res, c, addr)
    if why:
        return None, why
    probe = knockout_probe(spec, res)
    if probe.get("applicable") and not probe.get("ok"):
        return None, f"knock-out probe failed: {probe.get('why') or probe}"
    think = "\n".join(l.strip() for l in spec["think_lines"] if str(l).strip()) + f"\nAnswer: {answer}"
    receipt = {"solc_version": spec["solc_version"], "solc_sha256": c.receipt.get("solc_sha256"),
               "optimizer_runs": spec.get("optimizer_runs"), "evm_version": c.receipt.get("evm_version"),
               "runtime_sha256": c.receipt.get("runtime_sha256"), "source_sha256": c.receipt.get("source_sha256"),
               "call_sig": spec["call"]["sig"], "ask": spec["ask"], "success": res.success,
               "revert_data": "0x" + res.revert_data.hex(), "returndata": "0x" + res.returndata.hex(),
               "n_logs": len(res.logs), "storage_changes": sum(len(v) for v in res.storage_diff.values()),
               "label_basis": "evm-oracle-behaviour", "knockout": probe}
    return {"prompt": build_prompt(spec), "answer": answer, "think": think, "receipt": receipt,
            "outcome": "succeeds" if res.success else "reverts",
            "reason": None if res.success else answer[len("reverts: "):]}, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--form-cap", type=int, default=6, help="max rows per canonical form")
    a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "eval": []}
    dropped, seen, forms = [], set(), {}
    (a.outdir / "specs_kept.jsonl").write_text("")
    for n, line in enumerate(a.specs.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            spec = json.loads(line)
            row, why = process(spec)
        except Exception as e:
            dropped.append({"line": n, "reason": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        if why:
            dropped.append({"line": n, "reason": why})
            continue
        r = row["receipt"]
        canon = r["runtime_sha256"] + "|" + hashlib.sha256(json.dumps(
            [spec["call"], spec.get("setup_calls"), spec.get("constructor_args_hex"), spec["ask"]], sort_keys=True).encode()).hexdigest()
        if canon in seen:
            dropped.append({"line": n, "reason": "duplicate contract+sequence+ask"})
            continue
        seen.add(canon)
        form = canonical_form(spec["source"])
        forms[form] = forms.get(form, 0) + 1
        if forms[form] > a.form_cap:
            dropped.append({"line": n, "reason": f"canonical form {form} already has {a.form_cap} rows"})
            continue
        row["canonical_form"] = form
        split = "eval" if spec.get("split") == "eval" else "train"
        row.update({"id": hashlib.sha256((canon + "|" + row["answer"]).encode()).hexdigest()[:32], "family": a.family,
                    "domain": "smart_contract", "trainer_domain": "smart_contract", "split": split,
                    "target": f"<think>\n{row['think']}\n</think>\nAnswer: {row['answer']}",
                    "label_basis": "evm-oracle-behaviour", "contract_id": r["runtime_sha256"][:16],
                    "canonical_sha256": r["source_sha256"][:16], "runtime_sha256": r["runtime_sha256"]})
        rows[split].append(row)
        (a.outdir / "specs_kept.jsonl").open("a").write(json.dumps({"id": row["id"], "spec": spec}, sort_keys=True) + "\n")
    for split in ("train", "eval"):
        (a.outdir / f"{split}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[split]))
    (a.outdir / "dropped.jsonl").write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in dropped))
    sums = subprocess.run(["sha256sum", "train.jsonl", "eval.jsonl"], cwd=a.outdir, capture_output=True, text=True)
    (a.outdir / "SHA256SUMS").write_text(sums.stdout)
    print(json.dumps({"family": a.family, "train": len(rows["train"]), "eval": len(rows["eval"]), "dropped": len(dropped)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
