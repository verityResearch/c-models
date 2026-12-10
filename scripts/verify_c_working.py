#!/usr/bin/env python3
"""Per-line oracle for strict-C trace rows: check every `Working:` line against a real, instrumented run of the C.

Independent of any generator: it compiles the row's own `code` (which must equal the source in the prompt) with -g -O0,
runs the call named in the prompt under gdb, single-steps through the program and records, for every local and
argument, the sequence of values it held and every array state. A row is accepted only if
  * the Working text contains at least 3 distinct input-dependent intermediates: values the program held in this run
    that are not source literals, not the call's arguments, and not held in both of two runs on perturbed inputs
    (input+1, input+7), excluding the returned value; OR it shows a list equal to an array state that only this input
    produces. A generic description of the family repeats only input-independent numbers (and the answer) and fails;
  * every `name=value` / `name = value` claim whose name is a C variable of the program names a value that variable
    held during the run (claims about names the program does not have, e.g. `fold:`, are not trusted, they are just
    not checkable);
  * every list `[a, b, ...]` of three or more integers is a prefix of some array state the program held, or equal to
    the sequence of values one scalar took (e.g. a running fold);
  * the Final equals the call's return value.
Every rejection carries a reason. Requires gcc and gdb; run under a memory cap.

    python3 scripts/verify_c_working.py <tier root> [--limit N]
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

GDB_SCRIPT = r'''
import gdb, json
OWN = set(%(own)s)
hist, arrays, steps, events = {}, [], 0, []
def snap():
    f = gdb.selected_frame()
    try:
        block = f.block()
    except RuntimeError:
        return
    while block is not None and not block.is_global and not block.is_static:
        for sym in block:
            if not (sym.is_variable or sym.is_argument):
                continue
            try:
                v = sym.value(f)
                t = v.type.strip_typedefs()
                if t.code == gdb.TYPE_CODE_INT:
                    x = int(v)
                    h = hist.setdefault(sym.name, [])
                    if not h or h[-1] != x:
                        h.append(x)
                        events.append([sym.name, x])
                elif t.code == gdb.TYPE_CODE_ARRAY and t.target().strip_typedefs().code == gdb.TYPE_CODE_INT:
                    lo, hi = t.range()
                    a = [int(v[i]) for i in range(lo, hi + 1)]
                    if not arrays or arrays[-1] != a:
                        arrays.append(a)
                        events.append([sym.name, a])
                elif t.code == gdb.TYPE_CODE_PTR and t.target().strip_typedefs().code == gdb.TYPE_CODE_INT and int(v) != 0:
                    k = 0
                    for nm in ("n", "len", "count", "size", "m"):
                        if nm in hist and 0 < hist[nm][-1] <= 256:
                            k = hist[nm][-1]; break
                    if k:
                        a = [int(v[i]) for i in range(k)]
                        if not arrays or arrays[-1] != a:
                            arrays.append(a)
                            events.append([sym.name, a])
            except Exception:
                pass
        block = block.superblock
try:
    gdb.execute("set pagination off")
    gdb.execute("break %(fn)s")
    gdb.execute("run")
    def in_own():
        f = gdb.selected_frame()
        while f is not None:
            if f.name() in OWN:
                return True
            f = f.older()
        return False
    while steps < 20000:
        if gdb.selected_frame().name() not in OWN:
            if not in_own():
                break  # returned out of the program's own code
            gdb.execute("finish", to_string=True)  # library call without debug info: run it to completion
            continue
        snap()
        gdb.execute("step", to_string=True)
        steps += 1
finally:
    json.dump({"hist": hist, "arrays": arrays, "steps": steps, "events": events}, open("%(dump)s", "w"))
'''

INT = re.compile(r"-?\d+")


class Reject(Exception):
    pass


def need(cond, why):
    if not cond:
        raise Reject(why)


def call_of(user):
    tail = user.split("\n\n")[-1]
    m = re.search(r"What does (\w+)\(([-\d, ]*)\) return", tail) or \
        re.search(r"What does (\w+) return for \w+ \w+=(-?\d+)", tail)
    need(m, "no call in the question")
    return m.group(1), m.group(2).replace(" ", "")


def run_traced(code, fn, args):
    """Compile and run fn(args) under gdb; return (return value, per-variable histories, array states)."""
    with tempfile.TemporaryDirectory() as d:
        main = f"#include <stdio.h>\n{_decl(code, fn)}\nint main(void) {{ printf(\"%d\\n\", {fn}({args})); return 0; }}\n"
        open(f"{d}/c.c", "w").write(code)
        open(f"{d}/m.c", "w").write(main)
        r = subprocess.run(["gcc", "-std=c11", "-g", "-O0", "-w", f"{d}/c.c", f"{d}/m.c", "-o", f"{d}/a"],
                           capture_output=True, timeout=60)
        need(r.returncode == 0, "compile failed: " + r.stderr.decode()[:120])
        ret = int(subprocess.run([f"{d}/a"], capture_output=True, timeout=10).stdout.decode().strip())
        own = sorted(set(re.findall(r"^\s*(?:static\s+)?(?:inline\s+)?(?:int|long|unsigned|void|size_t|struct\s+\w+\s*\*?)\s+\**\s*(\w+)\s*\(", code, re.M)))
        open(f"{d}/g.py", "w").write(GDB_SCRIPT % {"fn": fn, "dump": f"{d}/dump.json", "own": repr(own)})
        subprocess.run(["gdb", "-q", "-batch", "-nx", "-x", f"{d}/g.py", f"{d}/a"], capture_output=True, timeout=120)
        need(os.path.exists(f"{d}/dump.json"), "gdb trace failed")
        dump = json.load(open(f"{d}/dump.json"))
    return ret, dump["hist"], dump["arrays"], dump.get("events", [])


def _decl(code, fn):
    m = re.search(r"\bint\s+" + re.escape(fn) + r"\s*\([^)]*\)", code)
    need(m, "entry function not found in code")
    return m.group(0) + ";"


def literals(code):
    body = re.sub(r"/\*.*?\*/|//[^\n]*", " ", code, flags=re.S)
    return {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])", body)}


LINE_CLAIM = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(-?\d+|\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\])\s*$")


def match_assignment_lines(body, hist, events, ret=None):
    """Every whole-line `name = value` claim must name a C variable observed in the run (no aliases: a renamed or
    invented name is rejected) and give a value THAT variable held; a list must equal an array state of that same
    variable (a prefix only when it has 3+ elements, e.g. a compacted buffer)."""
    arrays_by = {}
    for var, ev in events:
        if isinstance(ev, list):
            arrays_by.setdefault(var, []).append(ev)
    seq = {}
    for line in body.split("\n"):
        m = LINE_CLAIM.match(line)
        if not m:
            continue
        name, v = m.group(1), m.group(2)
        if v.startswith("["):
            xs = [int(x) for x in v.strip("[] ").split(",")]
            states = arrays_by.get(name)
            need(states is not None, f"`{name}` is not an array of the program")
            need(any(a == xs or (len(xs) >= 3 and a[:len(xs)] == xs) for a in states), f"{name} = {xs} is no state of `{name}`")
        else:
            if name not in hist and int(v) == ret:
                continue  # a label restating the answer (e.g. `maximum = 33`)
            need(name in hist, f"`{name}` is not a variable of the program")
            need(int(v) in hist[name], f"{name} = {v} never held by `{name}`")
            seq.setdefault(name, []).append(int(v))
    for name, xs in seq.items():  # per variable, the claimed values in order are a contiguous run of its history
        h = hist[name]
        need(any(h[i:i + len(xs)] == xs for i in range(len(h) - len(xs) + 1)),
             f"`{name}` values {xs[:6]} are not consecutive values of `{name}` in the run")


def check_row(row):
    msgs = row["messages"]
    user, work = msgs[1]["content"], msgs[2]["content"]
    code = row.get("code") or ""
    need(code and code.strip() in user, "code field does not equal the prompt source")
    fn, args = call_of(user)
    ret, hist, arrays, events = run_traced(code, fn, args)
    final = work.rsplit("Final:", 1)
    need(len(final) == 2 and final[1].strip() == str(ret), f"Final != return value {ret}")
    body = final[0].replace("Working:", "", 1)
    held = {v for vs in hist.values() for v in vs} | {x for a in arrays for x in a}
    lits = literals(code)
    nums = [int(x) for x in INT.findall(body)]
    callargs = {int(x) for x in args.split(",")}
    # input-dependent intermediates: held in this run, not in BOTH of two runs on perturbed inputs (constants recur)
    others, other_arrays = None, []
    for delta in (1, 7):
        alt = ",".join(str(int(x) + delta) for x in args.split(","))
        _, h2, a2, _ = run_traced(code, fn, alt)
        seen = {v for vs in h2.values() for v in vs} | {x for a in a2 for x in a}
        others = seen if others is None else others & seen
        other_arrays += a2
    derived = {n for n in nums if n in held and n not in lits and n not in callargs and n not in others and n != ret}
    lists = [[int(x) for x in l.split(",")] for l in re.findall(r"\[(-?\d+(?:,\s*-?\d+){2,})\]", body)]
    list_evidence = any(any(a[:len(xs)] == xs for a in arrays) and not any(a[:len(xs)] == xs for a in other_arrays)
                        for xs in lists)
    need(len(derived) >= 3 or list_evidence,
         f"no input-specific trace in Working ({len(derived)} input-dependent intermediates, no input-dependent array state): generic description")
    match_assignment_lines(body, hist, events, ret)
    for lst in re.findall(r"\[(-?\d+(?:,\s*-?\d+){0,1})\]", body):  # lists shorter than 3: exact match only
        xs = [int(x) for x in lst.split(",")]
        need(any(a == xs for a in arrays) or any(vs[i:i + len(xs)] == xs for vs in hist.values() for i in range(len(vs))),
             f"short list {xs} equals no array state or variable-history window")
    # name=value claims about real C variables
    for name, idx, val in re.findall(r"\b([A-Za-z_]\w*)\s*\[(\d+)\]\s*=\s*(-?\d+)\b", body):
        i, v = int(idx), int(val)
        need(any(len(a) > i and a[i] == v for a in arrays), f"{name}[{i}]={v} matches no array state")
    for name, val in re.findall(r"(?<![\w\]])([A-Za-z_]\w*)\s*=\s*(-?\d+)\b", body):
        v = int(val)
        if name in hist:
            need(v in hist[name], f"{name}={val} never held by `{name}` (held {hist[name][:8]})")
        else:  # a label that is not a C variable (e.g. `maximum = 33`): the value must be one the program held
            need(v in held or v == ret or v in lits, f"{name}={val}: the program never held {val}")
    # integer lists of length >= 3
    for lst in re.findall(r"\[(-?\d+(?:,\s*-?\d+){2,})\]", body):
        xs = [int(x) for x in lst.split(",")]
        ok = any(a[:len(xs)] == xs for a in arrays) or any(vs == xs or vs[-len(xs):] == xs for vs in hist.values())
        need(ok, f"list {xs[:6]}... matches no array state or variable history")
    return True


def _check_one(line):
    r = json.loads(line)
    try:
        check_row(r)
        return r.get("id"), "ok"
    except (Reject, subprocess.TimeoutExpired, ValueError) as e:
        return r.get("id"), str(e).split(" (held")[0][:70]


def main(argv=None):
    import glob
    argv = argv if argv is not None else sys.argv[1:]
    root = argv[0]
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 1       # D-20261002-115: rows are independent
    results_path = argv[argv.index("--results") + 1] if "--results" in argv else None
    lines = []
    for p in sorted(glob.glob(os.path.join(root, "**/train.jsonl"), recursive=True)):
        for line in open(p):
            r = json.loads(line)
            if r.get("behavior") != "direct" or not r.get("code"):
                continue
            lines.append(line)
    if limit is not None:
        lines = lines[:limit]
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            outcomes = pool.map(_check_one, lines, chunksize=8)
    else:
        outcomes = [_check_one(l) for l in lines]
    acc = sum(1 for _, o in outcomes if o == "ok")
    reasons = {}
    for _, o in outcomes:
        if o != "ok":
            reasons[o] = reasons.get(o, 0) + 1
    if results_path:
        json.dump({i: o for i, o in outcomes}, open(results_path, "w"))
    print(json.dumps({"accepted": acc, "rejected": len(outcomes) - acc,
                      "reasons": dict(sorted(reasons.items(), key=lambda x: -x[1])[:12])}))
    return 0 if acc == len(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
