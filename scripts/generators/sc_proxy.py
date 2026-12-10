#!/usr/bin/env python3
"""Smart-contract proxy generators (track smart_contract_native): upgrade-compat.

A toy delegatecall proxy (implementation pointer in storage slot 0, or at an ERC-1967-style fixed slot) is upgraded from
implementation V1 to a proposed V2. The label is decided by THREE independent sources and a candidate is dropped on disagreement:
  1. independent packing arithmetic over both sources (bases first, then own variables, 32-byte slot packing),
  2. the pinned solc storageLayout of V1 and V2 (must equal the arithmetic exactly),
  3. execution on offline py-evm: deploy V1 behind the proxy, set every variable, upgradeTo(V2), read each value back through V2's
     getters; for a slot collision, V2's setter is run through the proxy and the overwritten implementation pointer is observed.
Rows are think-rows; contract-level and canonical-form disjoint train/eval. Value-typed variables only (no mappings/arrays).
Run: PYTHONPATH=<sc-oracle>/evm-venv/lib/python3.12/site-packages:/usr/lib/python3/dist-packages \
     <sc-oracle>/evm-venv/bin/python scripts/generators/sc_proxy.py --outdir ~/cmqwen-families-new
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sc_semantics as ss  # noqa: E402
import evm_oracle as eo  # noqa: E402

FAMILIES = ("upgrade-compat",)
CORPUS = "sc-proxy-v1"
VERSIONS = ss.VERSIONS
OPTS = ss.OPTS
SIZES = {"uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8, "uint128": 16, "uint256": 32, "address": 20, "bool": 1}
TYPES = ["uint8", "uint16", "uint32", "uint64", "uint128", "uint256", "address", "bool"]
TYPE_W = [3, 3, 3, 3, 3, 3, 3, 2]
KINDS = ("slot0", "eip1967", "alt")
FIXED = {"eip1967": "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc",
         "alt": "0x7a1b3c5d9e0f2468ace13579bdf02468ace13579bdf02468ace13579bdf0246a"}
PTR = "_impl"


# ------------------------------------------------------------ spec / rendering
def flat(spec):
    """Storage-order variable list [(type, name)] (pointer base first when present)."""
    out = [("address", PTR)] if spec["slot"] else []
    for b in spec["bases"]:
        out += [tuple(v) for v in b["vars"]]
    return out + [tuple(v) for v in spec["impl"]]


def accessors(vs):
    return "".join(f"    function set_{n}({t} v) external {{ {n} = v; }}\n    function get_{n}() external view returns ({t}) {{ return {n}; }}\n"
                   for t, n in vs)


def render(spec, version, tag, full=True):
    s = f"pragma solidity ={version};\n" if full else ""
    if spec["slot"]:
        s += f"contract ProxyStorage {{ address private {PTR}; }}\n"
    for b in spec["bases"]:
        body = "".join(f"    {t} {n};\n" for t, n in b["vars"])
        s += f"contract {b['name']} {{\n{body}{accessors(b['vars']) if full else ''}}}\n"
    inh = (["ProxyStorage"] if spec["slot"] else []) + [b["name"] for b in spec["bases"]]
    body = "".join(f"    {t} {n};\n" for t, n in spec["impl"])
    const = f"    uint256 public constant {spec['const']} = 7;\n" if spec.get("const") else ""
    s += (f"contract {spec['impl_name']}{tag}{' is ' + ', '.join(inh) if inh else ''} {{\n{body}{const}"
          f"{accessors(spec['impl']) if full else ''}}}\n")
    return s


def render_proxy(kind, version, full=True):
    ctor_vis = " public" if version.startswith("0.6") else ""
    asm = ("assembly { calldatacopy(0, 0, calldatasize()) let r := delegatecall(gas(), i, 0, calldatasize(), 0, 0) "
           "returndatacopy(0, 0, returndatasize()) switch r case 0 { revert(0, returndatasize()) } default { return(0, returndatasize()) } }")
    head = f"pragma solidity ={version};\n" if full else ""
    if kind == "slot0":
        return (f"{head}contract Proxy {{\n    address private {PTR};\n    constructor(address i){ctor_vis} {{ {PTR} = i; }}\n"
                f"    function upgradeTo(address n) external {{ {PTR} = n; }}\n"
                f"    fallback() external payable {{ address i = {PTR}; {asm} }}\n}}\n")
    return (f"{head}contract Proxy {{\n    bytes32 private constant IMPL_SLOT = {FIXED[kind]};\n"
            f"    constructor(address i){ctor_vis} {{ bytes32 s = IMPL_SLOT; assembly {{ sstore(s, i) }} }}\n"
            f"    function upgradeTo(address n) external {{ bytes32 s = IMPL_SLOT; assembly {{ sstore(s, n) }} }}\n"
            f"    fallback() external payable {{ bytes32 s = IMPL_SLOT; address i; assembly {{ i := sload(s) }} {asm} }}\n}}\n")


def pack(vs):
    """Independent packing arithmetic: [(name, type, size, slot, offset)]."""
    slot, used, out = 0, 0, []
    for t, n in vs:
        size = SIZES[t]
        if used + size > 32:
            slot, used = slot + 1, 0
        out.append((n, t, size, slot, used))
        used += size
        if used == 32:
            slot, used = slot + 1, 0
    return out


def structure(spec):
    seg = lambda vs: ",".join(t for t, _ in vs)
    return ("S" if spec["slot"] else "-") + "|" + "|".join(seg(b["vars"]) for b in spec["bases"]) + "/" + seg(spec["impl"]) \
        + ("|K" if spec.get("const") else "")


# ------------------------------------------------------------ spec generation / mutation
class Names:
    def __init__(self, rng):
        self.rng, self.used = rng, {PTR, "ProxyStorage"}

    def new(self, pre):
        while True:
            n = ss.ident(self.rng, pre)
            if n not in self.used:
                self.used.add(n)
                return n


def rtype(rng):
    return rng.choices(TYPES, TYPE_W)[0]


def base_spec(rng, nm, slot):
    bases = []
    for _ in range(rng.choices([0, 1, 2], [55, 30, 15])[0]):
        bases.append({"name": nm.new("B").capitalize(), "vars": [[rtype(rng), nm.new("v")] for _ in range(rng.randint(1, 2))]})
    return {"slot": slot, "bases": bases, "impl": [[rtype(rng), nm.new("v")] for _ in range(rng.randint(3, 5))],
            "impl_name": nm.new("C").capitalize(), "const": None}


def mutate(rng, nm, v1, mut):
    s = copy.deepcopy(v1)
    imp = s["impl"]
    if mut == "append":
        imp += [[rtype(rng), nm.new("v")] for _ in range(rng.randint(1, 2))]
    elif mut == "const":
        s["const"] = nm.new("K").upper()
        if rng.random() < 0.5:
            imp.append([rtype(rng), nm.new("v")])
    elif mut == "insert":
        imp.insert(rng.randint(0, len(imp) - 1), [rtype(rng), nm.new("v")])
    elif mut == "insert_base_var":
        if not s["bases"]:
            return None
        b = rng.choice(s["bases"])
        b["vars"].insert(rng.randint(0, len(b["vars"])), [rtype(rng), nm.new("v")])
    elif mut == "new_base":
        s["bases"].insert(rng.randint(0, len(s["bases"])),
                          {"name": nm.new("B").capitalize(), "vars": [[rtype(rng), nm.new("v")] for _ in range(rng.randint(1, 2))]})
    elif mut == "reorder":
        i, j = rng.sample(range(len(imp)), 2)
        imp[i], imp[j] = imp[j], imp[i]
    elif mut == "retype":
        pool = imp + [v for b in s["bases"] for v in b["vars"]]
        v = rng.choice(pool)
        v[0] = rng.choice([t for t in TYPES if SIZES[t] != SIZES[v[0]]])
    elif mut == "drop_proxy_base":
        if not s["slot"]:
            return None
        s["slot"] = False
    else:
        raise ValueError(mut)
    return s


COMPAT_MUTS = ["append", "append", "const"]
MOVE_MUTS = ["insert", "insert", "insert_base_var", "new_base", "reorder", "retype", "retype"]


# ------------------------------------------------------------ evaluation (three-way)
def seg_of(word, off, size):
    return int.from_bytes(word[32 - off - size:32 - off], "big")


def evaluate(rng, kind, version, opt, s1, s2):
    """Returns (facts, reason). facts holds the decided label and evidence; None means the sources disagree/failed."""
    # 1. arithmetic
    l1, l2 = pack(flat(s1)), pack(flat(s2))
    p1 = {n: (t, sz, sl, o) for n, t, sz, sl, o in l1}
    p2 = {n: (t, sz, sl, o) for n, t, sz, sl, o in l2}
    moved = [n for n, *_ in l1 if n in p2 and n != PTR and p1[n][2:] != p2[n][2:]]
    retyped = [n for n, *_ in l1 if n in p2 and p1[n][0] != p2[n][0]]
    collide = [n for n, t, sz, sl, o in l2 if n != PTR and sl == 0 and o < 20] if kind == "slot0" else []
    if collide:
        label, final = "collision", f"incompatible: proxy slot collision with {collide[0]}"
    elif moved:
        n = moved[0]
        label = "move"
        final = f"incompatible: {n} moves from slot {p1[n][2]} offset {p1[n][3]} to slot {p2[n][2]} offset {p2[n][3]}"
    elif retyped:
        return None, "retype_without_move"
    else:
        label, final = "compatible", "compatible"
    # 2. solc
    try:
        cp = list(eo.compile(render_proxy(kind, version), version, opt, contract="Proxy").values())[0]
        c1 = list(eo.compile(render(s1, version, "V1"), version, opt, contract=s1["impl_name"] + "V1").values())[0]
        c2 = list(eo.compile(render(s2, version, "V2"), version, opt, contract=s2["impl_name"] + "V2").values())[0]
    except eo.OracleError:
        return None, "compile"
    if c1.name != s1["impl_name"] + "V1" or c2.name != s2["impl_name"] + "V2":
        return None, "contract_pick"
    for c, l in ((c1, l1), (c2, l2)):
        lay = c.storage_layout
        if lay is None:
            return None, "no_layout"
        if [(e["label"], int(e["slot"]), e["offset"]) for e in lay["storage"]] != [(n, sl, o) for n, _, _, sl, o in l]:
            return None, "pack_vs_solc"
    # 3. execution
    evm = eo.EVM(eo.default_evm_version(version))
    a1, _ = evm.deploy(c1.creation)
    a2, _ = evm.deploy(c2.creation)
    pa, _ = evm.deploy(cp.creation, args=eo.abi_word(int.from_bytes(a1, "big"))) if a1 and a2 else (None, None)
    if not (a1 and a2 and pa):
        return None, "deploy"
    vals = {}
    for t, n in flat(s1):
        if n == PTR:
            continue
        vals[n] = 1 if t == "bool" else rng.randint(1, min((1 << (8 * SIZES[t])) - 1, 9999))
        if not evm.call(pa, eo.selector(f"set_{n}({t})") + eo.abi_word(vals[n])).success:
            return None, "setter"
    if not evm.call(pa, eo.selector("upgradeTo(address)") + eo.abi_word(int.from_bytes(a2, "big"))).success:
        return None, "upgrade"
    got, bad = {}, []
    for t, n in flat(s1):
        if n == PTR:
            continue
        r = evm.call(pa, eo.selector(f"get_{n}()"))
        got[n] = int.from_bytes(r.returndata[-32:], "big") if r.success and r.returndata else None
        if got[n] != vals[n]:
            bad.append(n)
    changed = set(moved) | set(retyped)
    if not set(bad) <= changed:
        return None, "exec_unchanged_var_wrong"
    ev = {"values": vals, "readback": got, "mismatch": bad, "pointer_overwritten": None}
    if label == "compatible":
        if bad:
            return None, "exec_vs_compat"
    elif label == "move":
        if moved[0] not in bad:
            return None, "exec_vs_move"
    else:
        if not bad:
            return None, "exec_vs_collision"
        n = collide[0]
        t = p2[n][0]
        sz, off = p2[n][1], p2[n][3]
        val = 1 if t == "bool" else (0xAB if SIZES[t] == 1 else 0xABCD)
        r = evm.call(pa, eo.selector(f"set_{n}({t})") + eo.abi_word(val))
        if not r.success:
            return None, "collide_setter"
        diff = r.storage_diff.get("0x" + pa.hex(), {})
        if set(diff) != {0}:
            return None, "collide_slot"
        b4, af = (x.to_bytes(32, "big") if isinstance(x, int) else x for x in diff[0])
        if seg_of(af, off, sz) != val or (int.from_bytes(b4, "big") ^ int.from_bytes(af, "big")) & ((1 << 160) - 1) == 0:
            return None, "collide_exec"
        ev["pointer_overwritten"] = True
    return {"label": label, "final": final, "l1": l1, "l2": l2, "moved": moved, "retyped": retyped, "collide": collide,
            "ev": ev, "comps": (cp, c1, c2), "kind": kind}, ""


# ------------------------------------------------------------ rows
def think_text(f, s1, s2, version):
    kind = f["kind"]
    if kind == "slot0":
        head = f"Proxy keeps its implementation address in its own slot 0 (bytes 0-19), so implementations reserve slot 0 via a ProxyStorage base."
    else:
        head = "Proxy keeps the implementation at a fixed hashed slot, outside the sequential layout; implementations start at slot 0."
    fmt = lambda l: "\n".join(f"  {n}: {t} {sz}B s{sl} o{o}" for n, t, sz, sl, o in l)
    d = {n: (t, sz, sl, o) for n, t, sz, sl, o in f["l1"]}
    d2 = {n: (t, sz, sl, o) for n, t, sz, sl, o in f["l2"]}
    diff = []
    for n in d:
        if n in d2 and (d[n] != d2[n]):
            a, b = d[n], d2[n]
            diff.append(f"  {n}: s{a[2]} o{a[3]}" + (f" {a[0]}" if a[0] != b[0] else "") + f" -> s{b[2]} o{b[3]}" + (f" {b[0]}" if a[0] != b[0] else ""))
    new = [n for n in d2 if n not in d]
    if new:
        diff.append("  new in V2: " + ", ".join(f"{n} (s{d2[n][2]} o{d2[n][3]})" for n in new))
    if f["collide"]:
        diff.append(f"  V2 declares no ProxyStorage base: {f['collide'][0]} sits at s0 o{d2[f['collide'][0]][3]}, inside the pointer bytes 0-19")
    if not diff:
        diff.append("  every V1 variable keeps its slot, offset and type" + ("; V2 only adds a constant (no storage)" if s2.get("const") and not s1.get("const") else ""))
    ev = f["ev"]
    nv = len(ev["values"])
    obs = f"Execution: set all {nv} V1 values through the proxy, upgradeTo(V2), read via V2 getters: {nv - len(ev['mismatch'])}/{nv} correct"
    if ev["mismatch"]:
        obs += "; wrong: " + ", ".join(f"{n} set {ev['values'][n]} read {ev['readback'][n]}" for n in ev["mismatch"][:4])
    if ev["pointer_overwritten"]:
        obs += f"; V2 set_{f['collide'][0]} through the proxy overwrote the implementation pointer in slot 0"
    obs += "."
    return (f"{head}\nV1 layout (bases first, 32-byte slots, offset from low end):\n{fmt(f['l1'])}\nV2 layout:\n{fmt(f['l2'])}\n"
            f"Diff by name:\n" + "\n".join(diff) + f"\n{obs}\nRule: a collision with the pointer is checked first, otherwise the first moved V1 variable is named.")


def build_prompt(f, s1, s2, version):
    k = f["kind"]
    return (f"Solidity {version}. A delegatecall proxy is upgraded from implementation V1 to V2; storage written while V1 was active is read through V2.\n"
            f"```solidity\n// Proxy\n{render_proxy(k, version, True)}// V1 (every variable also has set_<name>(v) and get_<name>() accessors, omitted)\n"
            f"{render(s1, version, 'V1', False)}// V2 (same accessors)\n{render(s2, version, 'V2', False)}```\n"
            f"After the proxy is pointed at V2, is existing state preserved? Answer `compatible`, `incompatible: <variable> moves from slot S offset O to "
            f"slot S2 offset O2` (first moved V1 variable in declaration order), or `incompatible: proxy slot collision with <variable>` "
            f"(a V2 variable overlapping the proxy's own implementation pointer).")


def make_row(f, s1, s2, version, opt, split, canon):
    cp, c1, c2 = f["comps"]
    prompt = build_prompt(f, s1, s2, version)
    think = think_text(f, s1, s2, version)
    final = f["final"]
    target = f"<think>\n{think}\n</think>\nAnswer: {final}"
    train = split == "train"
    src = "\n".join([render_proxy(f["kind"], version), render(s1, version, "V1"), render(s2, version, "V2")])
    return {"id": ss.sha("upgrade-compat", prompt)[:32], "prompt": prompt, "answer": final, "family": "upgrade-compat",
            "domain": "smart_contract", "trainer_domain": "smart_contract", "corpus_version": CORPUS if train else CORPUS + "-eval",
            "split_group": split, "partition": "train" if train else "dev", "quality": "verified", "review_status": "approved",
            "permitted_use": "training" if train else "evaluation", "label_basis": "evm-oracle", "label": f["label"], "think": think,
            "target": target, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            "contract_id": ss.sha(src)[:16], "canonical_sha256": ss.sha(canon)[:16],
            "runtime_sha256": ss.sha(cp.receipt["runtime_sha256"], c1.receipt["runtime_sha256"], c2.receipt["runtime_sha256"]),
            "oracle": {"solc_sha256": cp.receipt["solc_sha256"], "solc_version": version, "optimizer_runs": opt, "proxy_kind": f["kind"],
                       "mutation": None, "readback_mismatch": f["ev"]["mismatch"]}}


def targets(n):
    return {"compatible": n // 2, "collision": n // 5, "move": n - n // 2 - n // 5}


def generate_family(family, seed, n_train, n_eval):
    if family != "upgrade-compat":
        raise ValueError(family)
    rng = random.Random(f"{seed}|{family}")
    out, drops = {"train": [], "eval": []}, {}
    seen = set()
    for split, n in (("eval", n_eval), ("train", n_train)):
        caps, cnt, tries = targets(n), {}, 0
        while len(out[split]) < n:
            tries += 1
            if tries > n * 600:
                raise RuntimeError(f"{family}: could not fill {split} ({drops})")
            want = rng.choices(list(caps), [max(caps[k] - cnt.get(k, 0), 0) for k in caps])[0] if any(cnt.get(k, 0) < caps[k] for k in caps) else None
            if want is None:
                break
            version, opt = rng.choice(VERSIONS), rng.choice(OPTS)
            kind = "slot0" if want == "collision" else rng.choice(KINDS)
            nm = Names(rng)
            s1 = base_spec(rng, nm, kind == "slot0")
            mut = "drop_proxy_base" if want == "collision" else rng.choice(COMPAT_MUTS if want == "compatible" else MOVE_MUTS)
            s2 = mutate(rng, nm, s1, mut)
            if s2 is None:
                drops["mutation_na"] = drops.get("mutation_na", 0) + 1
                continue
            canon = f"upgrade|{kind}|{version}|{structure(s1)}=>{structure(s2)}"
            if ss.is_eval_form(canon) != (split == "eval"):
                drops["split_form"] = drops.get("split_form", 0) + 1
                continue
            f, why = evaluate(rng, kind, version, opt, s1, s2)
            if f is None:
                drops[why] = drops.get(why, 0) + 1
                continue
            if cnt.get(f["label"], 0) >= caps[f["label"]]:
                drops["label_cap"] = drops.get("label_cap", 0) + 1
                continue
            row = make_row(f, s1, s2, version, opt, split, canon)
            row["oracle"]["mutation"] = mut
            if row["prompt"] in seen:
                drops["dup"] = drops.get("dup", 0) + 1
                continue
            seen.add(row["prompt"])
            cnt[f["label"]] = cnt.get(f["label"], 0) + 1
            out[split].append(row)
    return out, drops


def audit(family, rows, seed, drops):
    a = {"family": family, "generator": "scripts/generators/sc_proxy.py", "seed": seed, "corpus_version": CORPUS,
         "rows": {s: len(r) for s, r in rows.items()}, "dropped_candidates": drops}
    for s, rs in rows.items():
        a[f"{s}_prompt_chars"] = [min(len(r["prompt"]) for r in rs), max(len(r["prompt"]) for r in rs)]
        a[f"{s}_row_chars"] = [min(len(r["prompt"]) + len(r["target"]) for r in rs), max(len(r["prompt"]) + len(r["target"]) for r in rs)]
        a[f"{s}_labels"], forms = {}, {}
        a[f"{s}_mutations"] = {}
        for r in rs:
            a[f"{s}_labels"][r["label"]] = a[f"{s}_labels"].get(r["label"], 0) + 1
            a[f"{s}_mutations"][r["oracle"]["mutation"]] = a[f"{s}_mutations"].get(r["oracle"]["mutation"], 0) + 1
            forms.setdefault(r["label"], set()).add(r["canonical_sha256"])
        a[f"{s}_canonical_forms_per_label"] = {k: len(v) for k, v in forms.items()}
    tr, ev = rows["train"], rows["eval"]
    a["disjoint"] = {k: not ({r[k] for r in tr} & {r[k] for r in ev}) for k in ("contract_id", "canonical_sha256")}
    return a


def write_family(fam, rows, drops, seed, outdir):
    d = Path(outdir).expanduser() / f"{CORPUS}-{fam}"
    d.mkdir(parents=True, exist_ok=True)
    for s in ("train", "eval"):
        with open(d / f"{s}.jsonl", "w") as fh:
            for r in rows[s]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / "audit.json").write_text(json.dumps(audit(fam, rows, seed, drops), indent=1, sort_keys=True) + "\n")
    (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n"
                                          for n in ("train.jsonl", "eval.jsonl", "audit.json")))
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--outdir", default=str(Path.home() / "cmqwen-families-new"))
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--eval", type=int, default=60)
    args = ap.parse_args(argv)
    rows, drops = generate_family("upgrade-compat", args.seed, args.train, args.eval)
    d = write_family("upgrade-compat", rows, drops, args.seed, args.outdir)
    print(f"upgrade-compat: train={len(rows['train'])} eval={len(rows['eval'])} -> {d} drops={drops}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
