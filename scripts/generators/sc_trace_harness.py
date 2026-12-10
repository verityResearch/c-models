#!/usr/bin/env python3
"""Smart-contract TRACE-authoring harness (D-20261002-133): the gold think is the oracle's EXECUTION TRACE, not a summary.

An agent authors a contract with a NON-view traced entrypoint that emits `event Step(string note, int256 value)` at each
iteration / per-call state it wants in the trace, and returns the answer value. This harness compiles with the sha-pinned
solc, runs (setup calls then) the traced call on the offline py-evm, and:
  * the ANSWER is the returndata of the traced call (agent's `claimed_answer` is only a cross-check; mismatch -> drop);
  * the THINK is built from the decoded `Step` logs in emission order (faithful, execution-derived), budgeted to <=6500 chars
    by eliding the MIDDLE of long step lists (never the ends), ending with the result in decimal and 32-byte hex.
A row with no Step events is dropped (a trace is required). The decoded trace is stored on the row so an independent
re-execution can confirm the intermediate states, not just the final answer.

    python3 scripts/generators/sc_trace_harness.py --specs specs.jsonl --family <slug> --outdir <dir>
Run with ~/sc-oracle/evm-venv/bin/python. Spec per line:
  {"solc_version","optimizer_runs","source","contract","constructor_args_hex","setup_calls":[...],
   "call":{"sig":"run(uint256)","args_hex","caller"}, "claimed_answer","split"}"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "verifiers"))
import evm_oracle as O  # noqa: E402

DEPLOYER = bytes.fromhex("00" * 19 + "01")
CALLER = bytes.fromhex("00" * 18 + "ca11")
STEP_TOPIC = int.from_bytes(O.keccak(b"Step(string,int256)"), "big")  # py-evm log topics are ints
MAX_CHARS = 6500
KEEP_ENDS = 2  # when eliding, keep this many step lines at each end


def norm_hex(x) -> str:
    s = (x or "").strip()
    return s[2:].lower() if s[:2].lower() == "0x" else s.lower()


def _decode_step(data: bytes):
    """ABI-decode Step(string note, int256 value) event data -> (note, value)."""
    off = int.from_bytes(data[0:32], "big")
    value = int.from_bytes(data[32:64], "big", signed=True)
    slen = int.from_bytes(data[off:off + 32], "big")
    note = data[off + 32: off + 32 + slen].decode("utf-8", "replace")
    return note, value


def _steps_from_logs(logs):
    out = []
    for addr, topics, data in logs:
        if topics and topics[0] == STEP_TOPIC:
            try:
                note, value = _decode_step(data)
                out.append((note, value))
            except Exception:
                continue
    return out


def run_one(spec):
    ver = spec["solc_version"]
    comp = O.compile(spec["source"], ver, optimizer_runs=spec.get("optimizer_runs"), contract=spec.get("contract"))
    name = spec.get("contract") or next(iter(comp))
    c = comp[name]
    evm = O.EVM()
    cargs = bytes.fromhex(norm_hex(spec.get("constructor_args_hex", "")))
    addr, _ = evm.deploy(c.creation, deployer=DEPLOYER, args=cargs)
    if addr is None:
        raise O.OracleError("constructor reverted")
    for i, sc in enumerate(spec.get("setup_calls", []) or []):
        caller = bytes.fromhex("%040x" % int(sc.get("caller", 0xca11)))
        sr = evm.call(addr, O.selector(sc["sig"]) + bytes.fromhex(norm_hex(sc.get("args_hex", ""))),
                      value=int(sc.get("value", 0)), caller=caller)
        if not sr.success:
            raise O.OracleError(f"setup call {i} reverted")
    sig = spec["call"]["sig"]
    mcaller = bytes.fromhex("%040x" % int(spec["call"].get("caller", 0xca11)))
    res = evm.call(addr, O.selector(sig) + bytes.fromhex(norm_hex(spec["call"].get("args_hex", ""))),
                   value=int(spec["call"].get("value", 0)), caller=mcaller, trace=True)
    if not res.success:
        answer = "reverts"
        steps = _steps_from_logs(res.logs)
    else:
        answer = "0x" + res.returndata.hex()
        steps = _steps_from_logs(res.logs)
    receipt = {"solc_version": ver, "solc_sha256": c.receipt.get("solc_sha256"),
               "optimizer_runs": spec.get("optimizer_runs"), "evm_version": c.receipt.get("evm_version"),
               "runtime_sha256": c.receipt.get("runtime_sha256"), "source_sha256": c.receipt.get("source_sha256"),
               "call_sig": sig, "call_selector": "0x" + O.selector(sig).hex(), "success": res.success,
               "gas_used": res.gas_used, "returndata": "0x" + res.returndata.hex(), "label_basis": "evm-oracle-trace"}
    # opcode-trace audit artefact (compact; full trace is deterministically reproducible by re-running with trace=True)
    ot = res.opcode_trace or []
    receipt["opcode_trace_sha256"] = hashlib.sha256(json.dumps(ot, sort_keys=True).encode()).hexdigest()
    receipt["opcode_steps"] = len(ot)
    receipt["opcode_trace_truncated"] = bool(getattr(res, "opcode_trace_truncated", False))
    return answer, steps, receipt


def _decimal_of(answer: str):
    if answer == "reverts":
        return None
    raw = bytes.fromhex(norm_hex(answer))
    if len(raw) == 32:
        return int.from_bytes(raw, "big")
    return None


def build_think(steps, answer):
    lines = [f"{note} = {value}" for note, value in steps]
    # budget: elide the middle, keep the ends
    def render(ls):
        return "\n".join(ls)
    tail = []
    dec = _decimal_of(answer)
    if answer == "reverts":
        tail = ["Result: the call reverts."]
    else:
        tail = [f"Result (decimal): {dec if dec is not None else 'n/a'}", f"Result (32-byte hex): {answer}"]
    body = render(lines)
    while len(body) + len("\n".join(tail)) + 2 > MAX_CHARS and len(lines) > 2 * KEEP_ENDS + 1:
        elided = len(lines) - 2 * KEEP_ENDS
        lines = lines[:KEEP_ENDS] + [f"... ({elided} steps elided) ..."] + lines[-KEEP_ENDS:]
        body = render(lines)
    return body + "\n" + "\n".join(tail)


def build_prompt(spec):
    sig = spec["call"]["sig"]
    args = norm_hex(spec["call"].get("args_hex", ""))
    cargs = norm_hex(spec.get("constructor_args_hex", ""))
    ctor = f"\nConstructor args (abi-encoded): 0x{cargs}" if cargs else ""
    setup = ""
    scs = spec.get("setup_calls", []) or []
    if scs:
        setup = "\nFirst these setup calls run in order (each must succeed):\n" + "\n".join(
            f"  - {s['sig']} with args 0x{norm_hex(s.get('args_hex',''))} from 0x{int(s.get('caller',0xca11)):040x}" for s in scs)
    mwho = f"0x{int(spec['call'].get('caller', 0xca11)):040x}"
    return (f"A contract is deployed with the pinned solc {spec['solc_version']} "
            f"(optimizer_runs={spec.get('optimizer_runs')}).{ctor}{setup}\n"
            f"Then this call is made from {mwho}: {sig} with abi-encoded args 0x{args}.\n"
            f"Trace the execution and give the exact returndata (0x-hex); if it reverts, answer `reverts`.\nSOURCE\n{spec['source']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "eval": []}
    dropped, seen = [], set()
    for n, line in enumerate(a.specs.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            spec = json.loads(line)
            spec["family"] = a.family
            answer, steps, receipt = run_one(spec)
        except Exception as e:
            dropped.append({"line": n, "reason": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        claimed = spec.get("claimed_answer", "").strip()
        if norm_hex(claimed) != norm_hex(answer) and claimed != answer:
            dropped.append({"line": n, "reason": f"prediction {claimed!r} != executed {answer!r}"})
            continue
        if not steps:
            dropped.append({"line": n, "reason": "no Step trace events emitted"})
            continue
        canon = receipt["runtime_sha256"] + "|" + receipt["call_selector"] + "|" + norm_hex(spec["call"].get("args_hex", ""))
        if canon in seen:
            dropped.append({"line": n, "reason": "duplicate contract+call"})
            continue
        seen.add(canon)
        think = build_think(steps, answer)
        target = f"<think>\n{think}\n</think>\nAnswer: {answer}"
        prompt = build_prompt(spec)
        rid = hashlib.sha256((canon + "|" + answer).encode()).hexdigest()[:32]
        split = "eval" if spec.get("split") == "eval" else "train"
        rows[split].append({
            "id": rid, "prompt": prompt, "answer": answer, "family": a.family,
            "domain": "smart_contract", "trainer_domain": "smart_contract", "split": split,
            "think": think, "target": target, "label_basis": "evm-oracle-trace",
            "trace_steps": [[note, str(v)] for note, v in steps],
            "contract_id": receipt["runtime_sha256"][:16], "canonical_sha256": receipt["source_sha256"][:16],
            "runtime_sha256": receipt["runtime_sha256"], "oracle": receipt})
    for split in ("train", "eval"):
        (a.outdir / f"{split}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[split]))
    (a.outdir / "dropped.jsonl").write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in dropped))
    sums = subprocess.run(["sha256sum", "train.jsonl", "eval.jsonl"], cwd=a.outdir, capture_output=True, text=True)
    (a.outdir / "SHA256SUMS").write_text(sums.stdout)
    print(json.dumps({"family": a.family, "train": len(rows["train"]), "eval": len(rows["eval"]), "dropped": len(dropped)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
