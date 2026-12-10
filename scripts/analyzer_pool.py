#!/usr/bin/env python3
"""Joint analyzer workload pool (D-20261002-80): hp holds the queue, every host churns chunks of the backlog.

The backlog is cut into small chunks (default 40 rows). A dispatcher on hp keeps one lane per analyzer shard of each host:
a lane claims a pending chunk (a lease, re-queued if it expires), ships it to the host, runs the pinned analyzer on it inside
that host's capped slice, fetches the audit and admitted files, and submits them. A submission is validated against the chunk
(every audited key belongs to it, no key twice); rows the sandbox could not judge (infrastructure, timeout) are NOT decisions
and go back into a retry chunk. `merge` unions every result, refuses a key decided twice with different verdicts, and exports
the layout `build_strict_admitted_inventory.py` reads. Nothing here changes the analyzer, its image or its flags.

    analyzer_pool.py init     --pool DIR --backlog FILE... [--decided-audit FILE...] [--chunk-rows 40]
    analyzer_pool.py claim    --pool DIR --host H           (prints a JSON chunk or null)
    analyzer_pool.py submit   --pool DIR --host H --chunk N --audit FILE [--admitted FILE]
    analyzer_pool.py status   --pool DIR
    analyzer_pool.py merge    --pool DIR --out DIR
    analyzer_pool.py dispatch --pool DIR --hosts scripts/analyzer_pool.hosts [--lanes maple=10,onyx=12,hp=6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

NOT_A_DECISION = ("infrastructure", "timeout")
LEASE_SECONDS = 3 * 3600
MAX_ATTEMPTS = 3


def connect(pool: Path) -> sqlite3.Connection:
    db = sqlite3.connect(pool / "pool.sqlite3", timeout=60, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, file TEXT NOT NULL, rows INTEGER NOT NULL, "
               "sha256 TEXT NOT NULL, state TEXT NOT NULL, host TEXT, lease_until REAL, attempts INTEGER NOT NULL DEFAULT 0, "
               "parent INTEGER, keys_sha256 TEXT)")
    if "priority" not in [r[1] for r in db.execute("PRAGMA table_info(chunks)")]:   # D-20261002-108: priority lane
        db.execute("ALTER TABLE chunks ADD COLUMN priority INTEGER NOT NULL DEFAULT 0")
    db.execute("CREATE TABLE IF NOT EXISTS results (chunk INTEGER PRIMARY KEY, host TEXT, rows_decided INTEGER, "
               "rows_requeued INTEGER, admitted INTEGER, audit_sha256 TEXT, submitted_at REAL)")
    return db


def row_key(line: str) -> str:
    """The analyzer's own sample key (needs the pinned analyzer on sys.path; see --analyzer-root)."""
    from admit_output_candidates import item_quad, sample_key_from_quad
    return sample_key_from_quad(item_quad(json.loads(line)))


def admitted_keys(admitted_files, keyfn_quad=None) -> set:
    """Keys of admitted samples that actually reached an admitted file (the analyzer's own key of each quadruplet)."""
    from admit_output_candidates import item_quad, sample_key_from_quad
    keys = set()
    for path in admitted_files:
        doc = json.loads(Path(path).read_text())
        for sample in doc["samples"] if isinstance(doc, dict) and "samples" in doc else doc:
            keys.add(sample_key_from_quad(item_quad(sample["quadruplet"])))
    return keys


def decided_keys(audit_files, admitted_in_files=None) -> set:
    """A decision is final if it is a rejection (not infrastructure or timeout) or an admission that reached an admitted
    file; with admitted_in_files=None every audited admission counts (used by tests and by merge on pool results)."""
    done = set()
    for path in audit_files:
        for raw in Path(path).read_text().splitlines():
            if not raw.strip():
                continue
            r = json.loads(raw)
            if not r.get("admitted") and any(x in (r.get("failure_kind") or "") for x in NOT_A_DECISION):
                continue
            if r.get("admitted") and admitted_in_files is not None and r["sample_key"] not in admitted_in_files:
                continue
            done.add(r["sample_key"])
    return done


def write_chunk(pool: Path, db, lines: list, parent=None, attempts=0, priority=0) -> int:
    cur = db.execute("INSERT INTO chunks (file, rows, sha256, state, attempts, parent, priority) VALUES ('', 0, '', 'pending', ?, ?, ?)",
                     (attempts, parent, priority))
    cid = cur.lastrowid
    body = ("\n".join(lines) + "\n").encode()
    name = f"chunk-{cid:06d}.jsonl"
    (pool / "chunks").mkdir(exist_ok=True)
    (pool / "chunks" / name).write_bytes(body)
    db.execute("UPDATE chunks SET file=?, rows=?, sha256=? WHERE id=?", (name, len(lines), hashlib.sha256(body).hexdigest(), cid))
    return cid


def init(pool: Path, backlog, decided, chunk_rows: int, keyfn=row_key, admitted_in_files=None) -> dict:
    pool.mkdir(parents=True, exist_ok=True)
    db = connect(pool)
    if db.execute("SELECT count(*) FROM chunks").fetchone()[0]:
        raise SystemExit("pool already initialised")
    done, seen, buf, total, skipped, dup = decided_keys(decided, admitted_in_files), set(), [], 0, 0, 0
    for path in backlog:
        for raw in Path(path).read_text().splitlines():
            if not raw.strip():
                continue
            total += 1
            key = keyfn(raw)
            if key in done:
                skipped += 1
                continue
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            buf.append(raw)
            if len(buf) == chunk_rows:
                write_chunk(pool, db, buf)
                buf = []
    if buf:
        write_chunk(pool, db, buf)
    n = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"backlog_rows": total, "already_decided": skipped, "duplicate_keys": dup, "queued_rows": len(seen), "chunks": n}


def claim(pool: Path, host: str, now=None):
    db = connect(pool)
    now = time.time() if now is None else now
    db.execute("BEGIN IMMEDIATE")
    db.execute("UPDATE chunks SET state='pending', host=NULL, lease_until=NULL WHERE state='leased' AND lease_until < ?", (now,))
    row = db.execute("SELECT id, file, rows, sha256 FROM chunks WHERE state='pending' ORDER BY priority DESC, attempts, id LIMIT 1").fetchone()
    if row:
        db.execute("UPDATE chunks SET state='leased', host=?, lease_until=? WHERE id=?", (host, now + LEASE_SECONDS, row[0]))
    db.execute("COMMIT")
    return None if not row else {"id": row[0], "file": row[1], "rows": row[2], "sha256": row[3]}


def submit(pool: Path, host: str, cid: int, audit: Path, admitted: Path | None) -> dict:
    db = connect(pool)
    chunk = db.execute("SELECT file, rows, state, attempts, priority FROM chunks WHERE id=?", (cid,)).fetchone()
    if not chunk:
        raise SystemExit(f"unknown chunk {cid}")
    if chunk[2] == "done":
        return {"chunk": cid, "state": "already_done"}
    lines = (pool / "chunks" / chunk[0]).read_text().splitlines()
    entries = [json.loads(l) for l in audit.read_text().splitlines() if l.strip()]
    seen = set()
    for e in entries:
        if e["sample_key"] in seen:
            raise SystemExit("a key is audited twice in one submission")
        seen.add(e["sample_key"])
        if not (1 <= e["line"] <= chunk[1]):
            raise SystemExit("audit line outside the chunk")
    redo = [e for e in entries if not e.get("admitted") and any(x in (e.get("failure_kind") or "") for x in NOT_A_DECISION)]
    judged_lines = {e["line"] for e in entries if e not in redo}
    missing = [i for i in range(1, chunk[1] + 1) if i not in {e["line"] for e in entries}]
    redo_lines = sorted({e["line"] for e in redo} | set(missing))
    out = pool / "results" / f"chunk-{cid:06d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.jsonl").write_bytes(audit.read_bytes())
    if admitted and admitted.exists():
        (out / "admitted.json").write_bytes(admitted.read_bytes())
    new = None
    if redo_lines:
        if chunk[3] + 1 >= MAX_ATTEMPTS:
            new = "gave_up_after_attempts"
        else:
            new = write_chunk(pool, db, [lines[i - 1] for i in redo_lines], parent=cid, attempts=chunk[3] + 1, priority=chunk[4])
    db.execute("UPDATE chunks SET state='done', host=?, lease_until=NULL WHERE id=?", (host, cid))
    db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?)",
               (cid, host, len(judged_lines), len(redo_lines), sum(1 for e in entries if e.get("admitted")),
                hashlib.sha256(audit.read_bytes()).hexdigest(), time.time()))
    return {"chunk": cid, "decided": len(judged_lines), "requeued": len(redo_lines), "retry_chunk": new}


def status(pool: Path) -> dict:
    db = connect(pool)
    s = dict(db.execute("SELECT state, count(*) FROM chunks GROUP BY state").fetchall())
    rows = dict(db.execute("SELECT state, sum(rows) FROM chunks GROUP BY state").fetchall())
    per = db.execute("SELECT host, count(*), sum(rows_decided), sum(admitted) FROM results GROUP BY host").fetchall()
    open_prio = db.execute("SELECT count(*), coalesce(sum(rows), 0) FROM chunks WHERE priority > 0 AND state != 'done'").fetchone()
    return {"priority_open": {"chunks": open_prio[0], "rows": open_prio[1]}, "chunks": s, "rows_by_state": rows, "by_host": {h: {"chunks": c, "decided": d, "admitted": a} for h, c, d, a in per}}


def merge(pool: Path, out: Path) -> dict:
    db = connect(pool)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool").mkdir(exist_ok=True)
    (out / "admitted" / "pool").mkdir(parents=True, exist_ok=True)
    verdict, conflicts, decided = {}, [], 0
    for cid, name in db.execute("SELECT r.chunk, c.file FROM results r JOIN chunks c ON c.id=r.chunk ORDER BY r.chunk"):
        d = pool / "results" / f"chunk-{cid:06d}"
        for raw in (d / "audit.jsonl").read_text().splitlines():
            if not raw.strip():
                continue
            e = json.loads(raw)
            if not e.get("admitted") and any(x in (e.get("failure_kind") or "") for x in NOT_A_DECISION):
                continue
            decided += 1
            v = (bool(e.get("admitted")), e.get("failure_kind") if not e.get("admitted") else None)
            if e["sample_key"] in verdict and verdict[e["sample_key"]][0] != v[0]:
                conflicts.append(e["sample_key"])
            verdict.setdefault(e["sample_key"], (v[0], v[1], cid))
        (out / "pool" / f"audit-{cid:06d}.jsonl").write_bytes((d / "audit.jsonl").read_bytes())
        (out / "pool" / name).write_bytes((pool / "chunks" / name).read_bytes())
        if (d / "admitted.json").exists():
            (out / "admitted" / "pool" / f"admitted-{cid:06d}.json").write_bytes((d / "admitted.json").read_bytes())
    report = {"chunks_merged": db.execute("SELECT count(*) FROM results").fetchone()[0], "decisions": decided,
              "distinct_keys": len(verdict), "admitted": sum(1 for v in verdict.values() if v[0]),
              "conflicts": conflicts}
    (out / "merge-report.json").write_text(json.dumps(report, indent=1))
    if conflicts:
        raise SystemExit(f"REFUSED: {len(conflicts)} keys decided twice with different verdicts (see {out}/merge-report.json)")
    return report


def inference_busy(cfg: dict, ssh: list) -> bool:
    """True when the host's `busy_probe` command prints a number at or above `busy_threshold` (default 15). The probe is a
    shell command run on the host (e.g. peak GPU utilisation of the model server). A failing probe means not busy."""
    cmd = cfg.get("busy_probe")
    if not cmd:
        return False
    try:
        r = subprocess.run((ssh + [cmd]) if ssh else ["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip().split()[0]) >= float(cfg.get("busy_threshold", 15))
    except Exception:
        return False


def lane(pool: Path, name: str, cfg: dict, stop: threading.Event, log) -> None:
    """One analyzer shard of a host: claim, ship, run in the capped slice, fetch, submit. Runs on hp (push model)."""
    opts = ["-o", "BatchMode=yes", "-o", "ControlPath=none", "-o", "ServerAliveInterval=30"]   # own connection per command: no shared-session limit
    ssh = [] if cfg.get("ssh") in (None, "") else ["ssh", *opts, cfg["ssh"]]
    while not stop.is_set():
        if inference_busy(cfg, ssh):          # inference stays first: no new chunk while the host's model server works
            time.sleep(20)
            continue
        ch = claim(pool, name)
        if ch is None:
            time.sleep(60)
            continue
        cid = ch["id"]
        scratch = f"{cfg['scratch']}/{name}-lane-{threading.get_ident()}-{cid}"
        try:
            run = lambda cmd, **kw: subprocess.run((ssh + [cmd]) if ssh else ["bash", "-c", cmd], capture_output=True, text=True, **kw)
            run(f"mkdir -p {scratch}")
            src = pool / "chunks" / ch["file"]
            if ssh:
                subprocess.run(["scp", "-q", *opts, str(src), f"{cfg['ssh']}:{scratch}/{ch['file']}"], check=True)
            else:
                run(f"cp {src} {scratch}/{ch['file']}")
            analyze = (f"cd {cfg['workdir']} && sudo -n systemd-run --pipe --wait --collect --slice={cfg.get('slice', 'analyzer.slice')} "
                       f"-p User=user -p SupplementaryGroups=docker -p MemoryMax={cfg.get('lane_memory', '3G')} -p MemorySwapMax=0 "
                       f"-p WorkingDirectory={cfg['workdir']} env STRICT_C_STATE_PROOF=1 DOCKER_HOST={cfg['docker_host']} {cfg['python']} "
                       f"scripts/admit_output_candidates.py --fresh --max-new 1000000 --save-every 25 --source {scratch}/{ch['file']} "
                       f"--out {scratch}/admitted.json --audit-log {scratch}/audit.jsonl --container-image cmodels-strict-c-verifier:ubuntu24")
            r = run(analyze, timeout=6 * 3600)
            local = pool / "inbox" / f"{cid:06d}-{name}"
            local.mkdir(parents=True, exist_ok=True)
            if ssh:
                subprocess.run(["scp", "-q", *opts, f"{cfg['ssh']}:{scratch}/audit.jsonl", str(local / "audit.jsonl")], check=True)
                subprocess.run(["scp", "-q", *opts, f"{cfg['ssh']}:{scratch}/admitted.json", str(local / "admitted.json")], check=False)
            else:
                run(f"cp {scratch}/audit.jsonl {local}/audit.jsonl; cp {scratch}/admitted.json {local}/admitted.json 2>/dev/null || true")
            res = submit(pool, name, cid, local / "audit.jsonl", local / "admitted.json")
            log(f"{name} chunk {cid}: {res}")
            run(f"rm -rf {scratch}")
        except Exception as error:  # a failed lane leaves the lease to expire; the chunk is re-queued
            log(f"{name} chunk {cid}: lane error {error!r}; lease will expire")
            time.sleep(120)


def dispatch(pool: Path, hosts: dict, lanes: dict, keep_leases: bool = False) -> None:
    db = connect(pool)   # a restarted dispatcher: leases held by the previous dispatcher's lanes are dead, release them at once
    if not keep_leases:   # --keep-leases: an ADDITIONAL dispatcher adding lanes while another one runs
        db.execute("UPDATE chunks SET state='pending', host=NULL, lease_until=NULL WHERE state='leased'")
    stop, threads = threading.Event(), []
    logf = (pool / "dispatch.log").open("a", buffering=1)
    log = lambda m: logf.write(f"{time.strftime('%F %T')} {m}\n")
    for name, n in lanes.items():
        cfg = hosts[name]
        if cfg.get("verdicts") is False:
            log(f"{name}: diagnostic host, no lanes started")
            continue
        for _ in range(n):
            t = threading.Thread(target=lane, args=(pool, name, cfg, stop, log), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(2)
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(30)
    except KeyboardInterrupt:
        stop.set()


def enqueue(pool: Path, files, priority: int, keyfn=row_key) -> dict:
    """Add rows ahead of the backlog (D-20261002-108): new chunks with `priority`, claimed before every priority-0 chunk. The
    analyzer sample keys are appended to `priority-keys.json` so the judge refeed can pick exactly these rows up first."""
    db = connect(pool)
    keys_file = pool / "priority-keys.json"
    keys = set(json.loads(keys_file.read_text())) if keys_file.exists() else set()
    queued, buf, chunks = 0, [], 0
    for path in files:
        for raw in Path(path).read_text().splitlines():
            if not raw.strip():
                continue
            key = keyfn(raw)
            if key in keys:
                continue
            keys.add(key)
            buf.append(raw)
            queued += 1
            if len(buf) == 40:
                write_chunk(pool, db, buf, priority=priority)
                chunks += 1
                buf = []
    if buf:
        write_chunk(pool, db, buf, priority=priority)
        chunks += 1
    keys_file.write_text(json.dumps(sorted(keys)))
    return {"queued_rows": queued, "chunks": chunks, "priority": priority}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["init", "enqueue", "claim", "submit", "status", "merge", "dispatch"])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--backlog", type=Path, nargs="*", default=[])
    ap.add_argument("--decided-audit", type=Path, nargs="*", default=[])
    ap.add_argument("--admitted-files", type=Path, nargs="*", default=[], help="analyzer admitted-*.json files: an admission only counts once it is in one")
    ap.add_argument("--chunk-rows", type=int, default=40)
    ap.add_argument("--analyzer-root", type=Path, help="pinned analyzer workspace (for key derivation in init)")
    ap.add_argument("--host")
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--admitted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--hosts", type=Path)
    ap.add_argument("--lanes", default="")
    ap.add_argument("--priority", type=int, default=1, help="enqueue: chunks with a higher priority are claimed first")
    ap.add_argument("--keep-leases", action="store_true", help="dispatch: add lanes without releasing existing leases")
    a = ap.parse_args(argv)
    if a.analyzer_root:
        sys.path.insert(0, str(a.analyzer_root / "scripts"))
        sys.path.insert(0, str(a.analyzer_root))
    if a.cmd == "init":
        print(json.dumps(init(a.pool, a.backlog, a.decided_audit, a.chunk_rows, admitted_in_files=admitted_keys(a.admitted_files) if a.admitted_files else None)))
    elif a.cmd == "enqueue":
        print(json.dumps(enqueue(a.pool, a.backlog, a.priority)))
    elif a.cmd == "claim":
        print(json.dumps(claim(a.pool, a.host)))
    elif a.cmd == "submit":
        print(json.dumps(submit(a.pool, a.host, a.chunk, a.audit, a.admitted)))
    elif a.cmd == "status":
        print(json.dumps(status(a.pool), indent=1))
    elif a.cmd == "merge":
        print(json.dumps(merge(a.pool, a.out)))
    else:
        lanes = {k: int(v) for k, v in (x.split("=") for x in a.lanes.split(",") if x)}
        dispatch(a.pool, json.loads(a.hosts.read_text()), lanes, a.keep_leases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
