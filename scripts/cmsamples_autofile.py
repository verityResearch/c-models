#!/usr/bin/env python3
"""Automatic filing of judge-accepted samples into cmSamples (D-20261002-24).

One run does: lock -> key probe -> clean clone + fast-forward -> export new accepted rows from the configured
judge databases (owner signature and full-domain acceptance re-checked) -> incremental clear-sign filing ->
quick verification -> commit -> push. A locked key, a dirty clone or a failed push never loses work: the run
reports a status and the next run continues. Nothing is ever force-pushed or unfiled.

    python3 scripts/cmsamples_autofile.py --config <config.json>

config: {"repo", "key", "databases": [...], "state_dir", "domains": [...optional allow-list]}
Status is written to <state_dir>/status.json; exit codes: 0 ok/idle, 2 key locked, 3 repository not clean,
4 filing or verification failed, 5 push failed.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmsamples_catalog as catalog  # noqa: E402
from frontier_acceptance import NAMESPACE, domain_content_key, verify_owner_signature  # noqa: E402


def git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


def key_unlocked(key: str) -> bool:
    probe = subprocess.run(["gpg", "--batch", "--pinentry-mode", "error", "--local-user", key, "--clearsign"],
                           input=b"cmsamples autofile probe\n", capture_output=True)
    return probe.returncode == 0


def export_rows(databases, domains):
    """Accepted rows whose owner signature verifies and whose full-domain acceptance is recorded."""
    lines, skipped = [], 0
    for database in databases:
        path = Path(database).resolve(strict=True)
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            rows = db.execute("SELECT record,owner_signature FROM accepted_samples ORDER BY sample_sha256").fetchall()
        for raw, signature in rows:
            try:
                verify_owner_signature(raw, signature)
                record = json.loads(raw)
                if (record.get("kind") != NAMESPACE or record.get("accepted") is not True
                        or record.get("judge_verdict", {}).get("verdict") != "accept"
                        or record.get("domain_report", {}).get("status") != "pass"):
                    raise ValueError("not full-domain accepted")
                if domains and record["task"]["domain"] not in domains:
                    raise ValueError("domain not allowed")
            except Exception:
                skipped += 1
                continue
            lines.append(json.dumps(record, sort_keys=True))
    return lines, skipped


def discover_databases(config):
    """Configured databases plus every existing file matching `database_globs`, so a new run's accepted database is
    filed without editing the config. Order is stable; duplicates are dropped."""
    found = list(config["databases"])
    for pattern in config.get("database_globs", []):
        found += sorted(glob.glob(pattern))
    return list(dict.fromkeys(str(Path(d).resolve()) for d in found if Path(d).is_file()))


def pending_new(repo, dump):
    previous = {json.loads(l)["content_key"] for l in (repo / "catalog" / "catalog.jsonl").read_text().splitlines() if l}
    keys = set()
    for rec in catalog.corpus_records(dump, None):
        keys.add(domain_content_key({"domain": rec["domain"], "candidate": rec["candidate"]}))
    return len(keys - previous)


def run_once(config: dict) -> int:
    repo, state = Path(config["repo"]), Path(config["state_dir"])
    state.mkdir(parents=True, exist_ok=True)

    def status(code, **fields):
        (state / "status.json").write_text(json.dumps({"updated_unix": time.time(), "exit": code, **fields}, indent=1))
        return code

    with (state / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return status(0, state="another_run_active")
        if git(repo, "status", "--porcelain").stdout.strip():
            return status(3, state="repository_not_clean")
        git(repo, "pull", "--ff-only", "-q", check=False)
        ahead = git(repo, "rev-list", "--count", "@{u}..HEAD", check=False).stdout.strip()
        pushed_late = False
        if ahead not in ("", "0"):  # an earlier commit that failed to push
            pushed_late = git(repo, "push", "-q", check=False).returncode == 0
            if not pushed_late:
                return status(5, state="push_failed", unpushed_commits=int(ahead))
        databases = discover_databases(config)
        lines, skipped = export_rows(databases, set(config.get("domains") or []))
        if not lines:
            return status(0, state="idle", exported=0, skipped_invalid=skipped, pushed_pending=pushed_late)
        dump = state / "accepted.dump"
        digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
        dump.write_text(f"autofile-{digest} {','.join(Path(d).name for d in databases)}\n" + "\n".join(lines) + "\n")
        new = pending_new(repo, dump)
        if not new:
            return status(0, state="idle", exported=len(lines), skipped_invalid=skipped, new=0)
        if not key_unlocked(config["key"]):
            return status(2, state="key_locked", waiting_new_samples=new, exported=len(lines))
        rc = catalog.main(["--repo", str(repo), "--key", config["key"], "--accepted-corpus", str(dump),
                           "--incremental", "--quick-verify"])
        if rc != 0:
            git(repo, "checkout", "--", ".", check=False)
            git(repo, "clean", "-fdq", check=False)
            return status(4, state="filing_failed", rc=rc, new=new)
        summary = json.loads((repo / "catalog" / "summary.json").read_text())
        git(repo, "add", "-A")
        message = (f"auto-file {new} judge-accepted samples; {summary['unique']} total "
                   f"({', '.join(f'{k} {v}' for k, v in sorted(summary['by_domain'].items()))})")
        git(repo, "commit", "-q", "-m", message)
        sha = git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        if git(repo, "push", "-q", check=False).returncode != 0:
            return status(5, state="push_failed", commit=sha, new=new)
        return status(0, state="filed_and_pushed", commit=sha, new=new, total=summary["unique"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    a = ap.parse_args(argv)
    config = json.loads(a.config.read_text())
    code = run_once(config)
    print(json.dumps(json.loads((Path(config["state_dir"]) / "status.json").read_text())))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
