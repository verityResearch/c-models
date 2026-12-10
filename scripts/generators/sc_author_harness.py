#!/usr/bin/env python3
"""Smart-contract coop-authoring harness (D-20261002-131 coop-write round; owner lane choice 2026-10-11).

An LLM agent authors diverse Solidity contracts + a call and PREDICTS the result. This harness is the oracle of record:
it compiles with the sha-pinned solc, executes the call on the offline py-evm sandbox, and the ANSWER IS THE EXECUTED
RESULT. The agent's predicted answer is only a cross-check: a row is kept iff the prediction equals the execution, so a
wrong agent label can never enter the corpus. No agent-supplied label is ever trusted.

Spec JSONL, one object per line:
  {"family": "<slug>", "solc_version": "0.8.24", "optimizer_runs": 200|null, "source": "<solidity>",
   "contract": "<name to deploy>", "constructor_args_hex": "0x..",            # optional
   "call": {"sig": "f(uint256)", "args_hex": "0x.."},                          # the call whose result is the answer
   "question_kind": "return"|"revert",                                         # what is asked
   "claimed_answer": "<agent prediction, cross-check only>",
   "split": "train"|"eval", "reasoning": "<oracle-independent explanation, no fabricated answer line>"}

  python3 scripts/generators/sc_author_harness.py --specs specs.jsonl --family <slug> --outdir <dir>
Writes <dir>/train.jsonl, <dir>/eval.jsonl, <dir>/dropped.jsonl, <dir>/SHA256SUMS. Exit 0 always; see the printed report."""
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


def norm_hex(x) -> str:
    s = (x or "").strip()
    if s.startswith("0x") or s.startswith("0X"):
        s = s[2:]
    return s.lower()


def derive_answer(spec, result):
    """Ground-truth answer from the execution, never from the spec."""
    kind = spec["question_kind"]
    if kind == "revert":
        return "reverts" if not result.success else "succeeds"
    if kind == "return":
        if not result.success:
            return "reverts"
        return "0x" + result.returndata.hex()
    raise ValueError(f"unknown question_kind {kind!r}")


def run_one(spec):
    """Compile + execute; return (answer, oracle_receipt) or raise O.OracleError / ValueError."""
    ver = spec["solc_version"]
    comp = O.compile(spec["source"], ver, optimizer_runs=spec.get("optimizer_runs"),
                     contract=spec.get("contract"))
    name = spec.get("contract") or next(iter(comp))
    c = comp[name]
    evm = O.EVM()
    cargs = bytes.fromhex(norm_hex(spec.get("constructor_args_hex", "")))
    addr, dres = evm.deploy(c.creation, deployer=DEPLOYER, args=cargs)
    if addr is None:
        raise O.OracleError("constructor reverted during deploy")
    # optional setup calls mutate state before the measured call; their results are ignored but a revert is fatal
    for i, sc in enumerate(spec.get("setup_calls", []) or []):
        scd = O.selector(sc["sig"]) + bytes.fromhex(norm_hex(sc.get("args_hex", "")))
        caller = bytes.fromhex("%040x" % int(sc.get("caller", 0xca11))) if sc.get("caller") is not None else CALLER
        sr = evm.call(addr, scd, value=int(sc.get("value", 0)), caller=caller)
        if not sr.success:
            raise O.OracleError(f"setup call {i} ({sc['sig']}) reverted")
    sig = spec["call"]["sig"]
    mcaller = bytes.fromhex("%040x" % int(spec["call"].get("caller", 0xca11))) if spec["call"].get("caller") is not None else CALLER
    calldata = O.selector(sig) + bytes.fromhex(norm_hex(spec["call"].get("args_hex", "")))
    result = evm.call(addr, calldata, value=int(spec["call"].get("value", 0)), caller=mcaller)
    answer = derive_answer(spec, result)
    receipt = {"solc_version": ver, "solc_sha256": c.receipt.get("solc_sha256"),
               "optimizer_runs": spec.get("optimizer_runs"), "evm_version": c.receipt.get("evm_version"),
               "runtime_sha256": c.receipt.get("runtime_sha256"), "creation_sha256": c.receipt.get("creation_sha256"),
               "source_sha256": c.receipt.get("source_sha256"), "call_sig": sig,
               "call_selector": "0x" + O.selector(sig).hex(), "success": result.success,
               "gas_used": result.gas_used, "returndata": "0x" + result.returndata.hex(),
               "label_basis": "evm-oracle"}
    return answer, receipt


def build_prompt(spec):
    sig = spec["call"]["sig"]
    args = norm_hex(spec["call"].get("args_hex", ""))
    q = ("What does the call revert or succeed? Answer `reverts` or `succeeds`."
         if spec["question_kind"] == "revert" else
         "What is the exact returndata of the call (0x-hex)? If it reverts, answer `reverts`.")
    cargs = norm_hex(spec.get("constructor_args_hex", ""))
    ctor = f"\nConstructor args (abi-encoded): 0x{cargs}" if cargs else ""
    setup = ""
    scs = spec.get("setup_calls", []) or []
    if scs:
        lines = []
        for sc in scs:
            who = f" from 0x{int(sc.get('caller', 0xca11)):040x}" if sc.get("caller") is not None else " from 0x..ca11"
            val = f" (value {int(sc.get('value', 0))} wei)" if int(sc.get("value", 0)) else ""
            lines.append(f"  - {sc['sig']} with args 0x{norm_hex(sc.get('args_hex',''))}{who}{val}")
        setup = "\nFirst these setup calls run in order (each must succeed):\n" + "\n".join(lines)
    mwho = f"0x{int(spec['call'].get('caller', 0xca11)):040x}" if spec["call"].get("caller") is not None else "0x..ca11"
    return (f"A contract is deployed with the pinned solc {spec['solc_version']} "
            f"(optimizer_runs={spec.get('optimizer_runs')}).{ctor}{setup}\n"
            f"Then this call is made from {mwho}: {sig} with abi-encoded args 0x{args}.\n"
            f"{q}\nSOURCE\n{spec['source']}")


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
            answer, receipt = run_one(spec)
        except (O.OracleError, ValueError, KeyError, Exception) as e:
            dropped.append({"line": n, "reason": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        claimed = spec.get("claimed_answer", "").strip()
        if norm_hex(claimed) != norm_hex(answer) and claimed != answer:
            dropped.append({"line": n, "reason": f"prediction {claimed!r} != executed {answer!r}"})
            continue
        canon = receipt["runtime_sha256"] + "|" + receipt["call_selector"] + "|" + norm_hex(spec["call"].get("args_hex", ""))
        if canon in seen:
            dropped.append({"line": n, "reason": "duplicate contract+call"})
            continue
        seen.add(canon)
        think = (spec.get("reasoning") or "").strip()
        target = f"<think>\n{think}\n</think>\nAnswer: {answer}"
        prompt = build_prompt(spec)
        rid = hashlib.sha256((canon + "|" + answer).encode()).hexdigest()[:32]
        split = "eval" if spec.get("split") == "eval" else "train"
        rows[split].append({
            "id": rid, "prompt": prompt, "answer": answer, "family": a.family,
            "domain": "smart_contract", "trainer_domain": "smart_contract", "split": split,
            "think": think, "target": target, "label_basis": "evm-oracle",
            "contract_id": receipt["runtime_sha256"][:16], "canonical_sha256": receipt["source_sha256"][:16],
            "runtime_sha256": receipt["runtime_sha256"], "oracle": receipt})
    for split in ("train", "eval"):
        (a.outdir / f"{split}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[split]))
    (a.outdir / "dropped.jsonl").write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in dropped))
    # SHA256SUMS over train/eval (frozen-bundle convention)
    sums = subprocess.run(["sha256sum", "train.jsonl", "eval.jsonl"], cwd=a.outdir, capture_output=True, text=True)
    (a.outdir / "SHA256SUMS").write_text(sums.stdout)
    print(json.dumps({"family": a.family, "train": len(rows["train"]), "eval": len(rows["eval"]),
                      "dropped": len(dropped), "outdir": str(a.outdir)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
