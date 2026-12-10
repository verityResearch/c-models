#!/usr/bin/env python3
"""Smart-contract semantics generators (track smart_contract_native): storage-layout and arith-version.

Synthetic contracts only, compiled with the sha-pinned solc of scripts/verifiers/evm_oracle.py and executed on offline py-evm.
Every answer is decided by two or three independent sources, and a candidate is dropped when they disagree:
  storage-layout: independent packing arithmetic == solc storageLayout == slot/bytes observed after a setter call on py-evm.
  arith-version:  hand arithmetic (wrap modulo 2^N before 0.8, Panic(0x11) after unless unchecked) == the executed result.
Rows are think-rows (`<think>` derivation, then `Answer: ...`), contract-level disjoint train/eval, canonical-form disjoint.
Run: PYTHONPATH=<sc-oracle>/evm-venv/lib/python3.12/site-packages:/usr/lib/python3/dist-packages \
     <sc-oracle>/evm-venv/bin/python scripts/generators/sc_semantics.py --outdir ~/cmqwen-families-new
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

FAMILIES = ("storage-layout", "arith-version")
VERSIONS = ("0.6.12", "0.7.6", "0.8.24")
OPTS = (None, 200)
CORPUS = "sc-semantics-v1"

SIZES = {"uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8, "uint128": 16, "uint256": 32, "address": 20, "bool": 1, "bytes32": 32}
FULL = {"mapping(address => uint256)": 32, "uint256[]": 32}          # always one whole slot
TYPE_W = [("uint8", 3), ("uint16", 2), ("uint32", 3), ("uint64", 3), ("uint128", 3), ("uint256", 3), ("address", 3), ("bool", 3),
          ("bytes32", 1), ("mapping(address => uint256)", 1), ("uint256[]", 1)]
SYL = ["ba", "ko", "ri", "zu", "me", "lo", "fa", "ti", "ne", "so", "da", "pu", "ve", "gi", "ha", "wo"]


def ident(rng, pre=""):
    return pre + "".join(rng.choice(SYL) for _ in range(rng.randint(2, 3)))


def sha(*parts) -> str:
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()


def finalize(family, prompt, think, final, label, src, canon, comp, extra, split):
    target = f"<think>\n{think}\n</think>\nAnswer: {final}"
    train = split == "train"
    return {"id": sha(family, prompt)[:32], "prompt": prompt, "answer": final, "family": family, "domain": "smart_contract",
            "trainer_domain": "smart_contract", "corpus_version": CORPUS if train else CORPUS + "-eval",
            "split_group": split, "partition": "train" if train else "dev", "quality": "verified", "review_status": "approved",
            "permitted_use": "training" if train else "evaluation", "label_basis": "evm-oracle", "label": label, "think": think,
            "target": target, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            "contract_id": sha(src)[:16], "canonical_sha256": sha(canon)[:16], "runtime_sha256": comp.receipt["runtime_sha256"],
            "oracle": {"solc_sha256": comp.receipt["solc_sha256"], **extra}}


def is_eval_form(canon: str) -> bool:
    return int(sha("split", canon)[:8], 16) % 4 == 0           # forms are assigned to a split by hash: canonical-disjoint


# ------------------------------------------------------------ storage-layout
def pack(types):
    """Independent packing arithmetic: returns [(slot, offset)] and the steps."""
    slot, used, out, steps = 0, 0, [], []
    for i, t in enumerate(types):
        size = FULL.get(t, SIZES.get(t))
        if size == 32 or used + size > 32:
            if used:
                slot, used = slot + 1, 0
        out.append((slot, used))
        steps.append((t, size, slot, used))
        used += size
        if size == 32:
            slot, used = slot + 1, 0
    return out, steps


def gen_layout(rng, version, opt, split):
    n = rng.randint(4, 8)
    types = [rng.choices([t for t, _ in TYPE_W], [w for _, w in TYPE_W])[0] for _ in range(n)]
    names = [ident(rng, "v") for _ in range(n)]
    if len(set(names)) < n:
        return None, "names"
    canon = f"layout|{version}|{'|'.join(types)}"
    if is_eval_form(canon) != (split == "eval"):
        return None, "split_form"
    body = "".join(f"    {t} {nm};\n" for t, nm in zip(types, names))
    setters = [(nm, t) for nm, t in zip(names, types) if t in SIZES]
    fns = "".join(f"    function set_{nm}({t} v) external {{ {nm} = v; }}\n" for nm, t in setters)
    cname = ident(rng, "C").capitalize()
    src = f"pragma solidity ={version};\ncontract {cname} {{\n{body}{fns}}}\n"
    try:
        comp = list(eo.compile(src, version, opt).values())[0]
    except eo.OracleError:
        return None, "compile"
    want, steps = pack(types)
    lay = comp.storage_layout
    if lay is None:
        return None, "no_layout"
    got = [(int(e["slot"]), e["offset"]) for e in lay["storage"]]
    if got != want:
        return None, "pack_vs_solc"
    if not setters:
        return None, "no_setter"
    qn, qt = rng.choice(setters)
    qi = names.index(qn)
    evm = eo.EVM(eo.default_evm_version(version))
    addr, dep = evm.deploy(comp.creation)
    if addr is None:
        return None, "deploy"
    size = SIZES[qt]
    val = 1 if qt == "bool" else int.from_bytes(bytes([0xAB]) * size, "big")
    sel = eo.selector(f"set_{qn}({qt})")
    arg = eo.abi_word(val) if qt != "bytes32" else val.to_bytes(32, "big")
    res = evm.call(addr, sel + arg)
    if not res.success:
        return None, "setter"
    diff = list(res.storage_diff.values())[0] if res.storage_diff else {}
    slot, off = want[qi]
    if set(diff) != {slot}:
        return None, "exec_slot"
    word = diff[slot][1].to_bytes(32, "big") if isinstance(diff[slot][1], int) else diff[slot][1]
    seg = word[32 - off - size:32 - off]
    if int.from_bytes(seg, "big") != val:
        return None, "exec_offset"
    lines = []
    for nm, (t, sz, sl, of) in zip(names, steps):
        lines.append(f"{nm}: {t} takes {sz} byte{'s' if sz != 1 else ''}; placed at slot {sl}, byte offset {of}"
                     + ("" if sz < 32 else " (whole slot, packing resets after it)"))
    lines.append(f"Queried {qn}: slot {slot}, byte offset {off} (offset counts bytes from the low-order end of the slot).")
    prompt = (f"Solidity {version} contract:\n```solidity\n{src}```\nVariables are laid out in declaration order starting at slot 0. "
              f"Which storage slot and byte offset does `{qn}` occupy? Answer as `slot S, offset O`.")
    final = f"slot {slot}, offset {off}"
    row = finalize("storage-layout", prompt, "\n".join(lines), final, f"n{n}", src, canon, comp,
                   {"solc_version": version, "optimizer_runs": opt, "query": qn}, split)
    return row, ""


# ------------------------------------------------------------ arith-version
OPS = {"add": ("a + b", lambda a, b, m: a + b), "sub": ("a - b", lambda a, b, m: a - b), "mul": ("a * b", lambda a, b, m: a * b),
       "avg": ("(a + b) / 2", lambda a, b, m: (a + b) // 2), "mulsub": ("a * b - a", lambda a, b, m: a * b - a)}
BITS = {"uint8": 8, "uint16": 16, "uint32": 32, "uint64": 64, "uint256": 256}


def gen_arith(rng, version, opt, split):
    t = rng.choice(list(BITS))
    op = rng.choice(list(OPS))
    unchecked = version.startswith("0.8") and rng.random() < 0.4
    canon = f"arith|{version}|{t}|{op}|{unchecked}"
    if is_eval_form(canon) != (split == "eval"):
        return None, "split_form"
    bits = BITS[t]
    mx = (1 << bits) - 1
    big = bits >= 64                      # wide types use boundary values and small numbers: long decimal arithmetic is not learnable
    a = (rng.randint(0, 1000) if big else rng.randint(0, mx)) if rng.random() < 0.5 else rng.choice([mx, mx - 1, 1 << (bits - 1), 3, 0])
    b = (rng.randint(0, 1000) if big else rng.randint(0, mx)) if rng.random() < 0.5 else rng.choice([mx, 2, 1, 0, 1 << (bits - 1)])
    expr = OPS[op][0]
    fname = ident(rng, "f")
    cname = ident(rng, "C").capitalize()
    inner = f"unchecked {{ return {expr}; }}" if unchecked else f"return {expr};"
    src = (f"pragma solidity ={version};\ncontract {cname} {{\n    function {fname}({t} a, {t} b) external pure returns ({t}) "
           f"{{ {inner} }}\n}}\n")
    try:
        comp = list(eo.compile(src, version, opt).values())[0]
    except eo.OracleError:
        return None, "compile"
    exact = OPS[op][1](a, b, mx)
    # hand semantics: exact value over the integers; out of range -> wrap (pre-0.8 or unchecked) or Panic(0x11) (checked 0.8)
    in_range = 0 <= exact <= mx
    checked = version.startswith("0.8") and not unchecked
    if op == "avg":                       # the sum is computed first in type t: its own overflow decides
        s_ok = a + b <= mx
        in_range, exact_t = s_ok, ((a + b) % (1 << bits)) // 2
        wrapped = exact_t
        exact = (a + b) // 2
    elif op == "mulsub":                  # a*b is computed first, then minus a
        mid = a * b
        if checked and mid > mx:
            in_range = False
        elif checked:
            in_range = mid - a >= 0
        wrapped = ((mid % (1 << bits)) - a) % (1 << bits)
    else:
        wrapped = exact % (1 << bits)
    if checked and not in_range:
        want_kind, want_val = "reverts", None
    elif in_range:
        want_kind, want_val = "returns", (exact if op != "avg" else (a + b) // 2) if op != "mulsub" else exact
        if op == "mulsub":
            want_val = a * b - a
    else:
        want_kind, want_val = "wraps", wrapped
    evm = eo.EVM(eo.default_evm_version(version))
    addr, _ = evm.deploy(comp.creation)
    if addr is None:
        return None, "deploy"
    res = evm.call(addr, eo.selector(f"{fname}({t},{t})") + eo.abi_word(a) + eo.abi_word(b))
    if want_kind == "reverts":
        if res.success or not res.revert_data.startswith(bytes.fromhex("4e487b71")) or int.from_bytes(res.revert_data[4:36], "big") != 0x11:
            return None, "exec_vs_hand"
        final = "reverts with Panic(0x11)"
    else:
        if not res.success or int.from_bytes(res.returndata[-32:], "big") != want_val:
            return None, "exec_vs_hand"
        final = f"returns {want_val}"
    rule = ("checked arithmetic (>=0.8, no unchecked block): an out-of-range intermediate result reverts with Panic(0x11)" if checked else
            "unchecked arithmetic (inside `unchecked`)" if unchecked else "pre-0.8 arithmetic is unchecked: results wrap modulo 2^%d" % bits)
    steps = [f"type {t}: range 0..{mx}; inputs a={a}, b={b}", f"expression `{expr}` over the integers"
             + (f" = {exact}" if op not in ("mulsub",) else f": a*b = {a * b}, minus a = {a * b - a}"),
             f"rule: {rule}"]
    if want_kind == "reverts":
        steps.append("an intermediate or final value leaves the range -> Panic(0x11)")
    elif want_kind == "wraps":
        steps.append(f"out of range -> reduced modulo 2^{bits} -> {want_val}")
    else:
        steps.append(f"in range -> {want_val}")
    prompt = (f"Solidity {version} contract:\n```solidity\n{src}```\nWhat happens when `{fname}({a}, {b})` is called? "
              f"Answer `returns V` or `reverts with Panic(0x11)`.")
    row = finalize("arith-version", prompt, "\n".join(steps), final, want_kind, src, canon, comp,
                   {"solc_version": version, "optimizer_runs": opt, "args": [a, b]}, split)
    return row, ""


GENS = {"storage-layout": gen_layout, "arith-version": gen_arith}


def generate_family(family, seed, n_train, n_eval):
    rng = random.Random(f"{seed}|{family}")
    out, drops = {"train": [], "eval": []}, {}
    seen_src, seen_rt, seen_row = set(), set(), set()
    labels: dict = {}
    for split, n in (("eval", n_eval), ("train", n_train)):
        tries = 0
        while len(out[split]) < n:
            tries += 1
            if tries > n * 400:
                raise RuntimeError(f"{family}: could not fill {split} ({drops})")
            version, opt = rng.choice(VERSIONS), rng.choice(OPTS)
            row, why = GENS[family](rng, version, opt, split)
            if row is None:
                drops[why] = drops.get(why, 0) + 1
                continue
            key = (row["contract_id"], row["prompt"])
            if row["prompt"] in seen_row or row["runtime_sha256"] in seen_rt and family == "storage-layout":
                drops["dup"] = drops.get("dup", 0) + 1
                continue
            lab = row["label"]
            cap = (n + 2) // 3 if family == "arith-version" else n
            if labels.get((split, lab), 0) >= cap:
                drops["label_cap"] = drops.get("label_cap", 0) + 1
                continue
            labels[(split, lab)] = labels.get((split, lab), 0) + 1
            seen_row.add(row["prompt"]); seen_rt.add(row["runtime_sha256"]); seen_src.add(row["contract_id"])
            out[split].append(row)
    return out, drops


def audit(family, rows, seed, drops):
    a = {"family": family, "generator": "scripts/generators/sc_semantics.py", "seed": seed, "corpus_version": CORPUS,
         "rows": {s: len(r) for s, r in rows.items()}, "dropped_candidates": drops}
    for s, rs in rows.items():
        a[f"{s}_prompt_chars"] = [min(len(r["prompt"]) for r in rs), max(len(r["prompt"]) for r in rs)]
        a[f"{s}_labels"] = {}
        forms: dict = {}
        for r in rs:
            a[f"{s}_labels"][r["label"]] = a[f"{s}_labels"].get(r["label"], 0) + 1
            forms.setdefault(r["label"], set()).add(r["canonical_sha256"])
        a[f"{s}_canonical_forms_per_label"] = {k: len(v) for k, v in forms.items()}
    tr, ev = rows["train"], rows["eval"]
    a["disjoint"] = {k: not ({r[k] for r in tr} & {r[k] for r in ev}) for k in ("contract_id", "canonical_sha256")}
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
        rows, drops = generate_family(fam, args.seed, args.train, args.eval)
        d = Path(args.outdir).expanduser() / f"{CORPUS}-{fam}"
        d.mkdir(parents=True, exist_ok=True)
        for s in ("train", "eval"):
            with open(d / f"{s}.jsonl", "w") as fh:
                for r in rows[s]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (d / "audit.json").write_text(json.dumps(audit(fam, rows, args.seed, drops), indent=1, sort_keys=True) + "\n")
        sums = "".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n" for n in ("train.jsonl", "eval.jsonl", "audit.json"))
        (d / "SHA256SUMS").write_text(sums)
        print(f"{fam}: train={len(rows['train'])} eval={len(rows['eval'])} -> {d} drops={drops}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
