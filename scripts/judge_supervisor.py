"""Unattended Sonnet judging supervisor (D-20261002-41).

Runs the frontier controller in cycles and keeps it going across Claude usage resets, crashes and reboots:

- It dispatches nothing while Claude is unavailable (a cheap probe on Maple) and resumes by itself when usage resets.
- When a cycle leaves held or in-flight batches (usually a window that closed mid-batch), it checks Maple for a recorded
  result, releases the task claims of batches that never produced a verdict (backup kept), and starts a new cycle over
  the rows that still lack one. Rows with a verdict, or with a result already on Maple, are never released or re-judged.
- Before each cycle it re-pins the signing policy to the installed Claude binary (Claude auto-updates).
- `STOP` in the supervisor directory stops it after in-flight batches drain; `systemctl --user stop` is safe too.

    python3 scripts/judge_supervisor.py --config supervisor.json

config: {"dir", "controller_config" (base controller config), "selection_ids" (full id list), "workers", "name",
         "ledger" (Maple path of the shared call ledger), "poll_seconds"}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continue_frontier_history as cfh  # noqa: E402
from cli_judge_receipt import digest  # noqa: E402

CONTROLLER = Path(__file__).resolve().parent / "continue_frontier_history.py"


def log(directory: Path, message: str) -> None:
    with (directory / "supervisor.log").open("a") as stream:
        stream.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")


def phases(queue: Path) -> dict:
    if not queue.exists():
        return {}
    with sqlite3.connect(f"file:{queue}?mode=ro", uri=True) as db:
        try:
            return dict(db.execute("SELECT phase,count(*) FROM jobs GROUP BY phase").fetchall())
        except sqlite3.OperationalError:
            return {}


def rows_by_phase(queue: Path, wanted: tuple) -> list:
    """(run, record) for every record in jobs whose phase is in `wanted`."""
    out = []
    if not queue.exists():
        return out
    with sqlite3.connect(f"file:{queue}?mode=ro", uri=True) as db:
        for run, inventory, phase in db.execute("SELECT run,inventory,phase FROM jobs"):
            if phase in wanted:
                out += [(run, r) for r in json.loads(inventory)["records"]]
    return out


def claim_key(record: dict) -> str:
    return digest({"purpose": "historical_review", "domain": record["domain"],
                   "candidate_sha256": digest(record["candidate"])})


def remaining_ids(selection: list, state_queues: list) -> list:
    """Selected rows with no verdict yet: not in a done/reviewed job of any cycle."""
    judged = {r["id"] for q in state_queues for _, r in rows_by_phase(q, ("done", "reviewed"))}
    return [i for i in selection if i not in judged]


def release_plan(queue: Path, with_result: set) -> tuple:
    """Held or in-flight rows split into (release these, keep: their batch has a result on Maple)."""
    release, keep = [], []
    for run, record in rows_by_phase(queue, ("held", "inflight")):
        (keep if run in with_result else release).append([run, claim_key(record), record["id"], record["domain"]])
    return release, keep


def remote_results(remote_root: str, runs: list) -> set:
    probe = ("import json,os,sys; root,runs=sys.argv[1],json.loads(sys.argv[2]); "
             "print(json.dumps([r for r in runs if os.path.exists(f'{root}/.logs/{r}-batch-000/result.json')]))")
    out = subprocess.run(cfh.SSH + [shlex.join(["python3", "-c", probe, remote_root, json.dumps(runs)])],
                         capture_output=True, text=True, check=True, timeout=120).stdout
    return set(json.loads(out))


def release_claims(ledger: str, pairs: list, backup: str) -> int:
    """Delete exactly these claims (matched by key and batch directory name) from the shared ledger, with a backup."""
    script = '''
import json,os,sqlite3,sys
ledger,backup=sys.argv[1],sys.argv[2]
pairs=json.load(sys.stdin)
d=sqlite3.connect(ledger,timeout=120); d.execute("BEGIN IMMEDIATE"); found=set()
for run,key,ident,dom in pairs:
    for r in d.execute("select task_key,run,task_id,task_sha from frontier_task_claims where task_key=?",(key,)):
        if os.path.basename(r[1])==run+"-batch-000": found.add(tuple(r))
found=[list(x) for x in found]
json.dump(found,open(backup,"w")); os.chmod(backup,0o600)
n=sum(d.execute("delete from frontier_task_claims where task_key=? and run=?",(k,run)).rowcount for k,run,_,_ in found)
assert n==len(found); d.commit(); print(n)
'''
    out = subprocess.run(cfh.SSH + [shlex.join(["python3", "-c", script, ledger, backup])], input=json.dumps(pairs),
                         capture_output=True, text=True, check=True, timeout=300).stdout
    return int(out.strip().splitlines()[-1])


def stop_remote_runners(remote_root: str) -> int:
    """SIGTERM this runtime's remote run_frontier_history processes (matched on argv[0], never on a shell line)."""
    script = (
        "import os,signal,sys\nneedle=sys.argv[1]+'/.ci-venv/bin/python'; n=0\n"
        "for pid in os.listdir('/proc'):\n"
        "    if not pid.isdigit(): continue\n"
        "    try: cmd=open('/proc/'+pid+'/cmdline','rb').read().split(b'\\0')\n"
        "    except OSError: continue\n"
        "    if cmd and cmd[0].decode(errors='ignore')==needle and any(b.endswith(b'run_frontier_history.py') for b in cmd[:6]):\n"
        "        os.kill(int(pid),signal.SIGTERM); n+=1\n"
        "print(n)")
    out = subprocess.run(cfh.SSH + [shlex.join(["python3", "-c", script, remote_root])], capture_output=True, text=True,
                         timeout=120).stdout.strip()
    return int(out) if out.isdigit() else 0


def reconcile(sup: dict, directory: Path, base: dict) -> int:
    """Release the claims of held or in-flight batches with no recorded result (their runners are stopped first)."""
    stop_remote_runners(base["remote_root"])
    released_total = 0
    for queue in sorted(directory.glob("state-c*/queue.sqlite3")):
        runs = sorted({run for run, _ in rows_by_phase(queue, ("held", "inflight"))})
        if not runs:
            continue
        kept = remote_results(base["remote_root"], runs)
        release, keep = release_plan(queue, kept)
        if release:
            backup = f"{sup['ledger_backup_dir']}/claims-supervisor-{queue.parent.name}-{int(time.time())}.json"
            released = release_claims(sup["ledger"], release, backup)
            released_total += released
            log(directory, f"{queue.parent.name}: released {released} verdict-less claims ({len(keep)} rows kept)")
            with sqlite3.connect(queue) as db:  # settled: do not release the same rows again
                db.execute("UPDATE jobs SET phase='released' WHERE phase IN ('held','inflight') AND run NOT IN (%s)"
                           % ",".join("?" * len(kept)) if kept else "UPDATE jobs SET phase='released' WHERE phase IN ('held','inflight')",
                           tuple(kept))
    return released_total


def remote_usage(remote_root: str, runs: list) -> list:
    """Per call: prompt characters and the API usage the CLI reported, read from the call receipts on Maple."""
    script = (
        "import glob,json,os,sys\nroot,runs=sys.argv[1],json.loads(sys.argv[2]); out=[]\n"
        "for run in runs:\n"
        "    for c in sorted(glob.glob(f'{root}/.logs/{run}-batch-000/call-*')):\n"
        "        try:\n"
        "            req=json.load(open(c+'/request.json')); m=json.load(open(c+'/last-message.json')); u=m.get('usage') or {}\n"
        "            n=len(req['data'].get('requests') or [])\n"
        "            out.append({'run':run,'phase':req['phase'],'rows':n,'stdin_chars':os.path.getsize(c+'/stdin.txt'),\n"
        "              'api_input':u.get('input_tokens',0)+u.get('cache_creation_input_tokens',0)+u.get('cache_read_input_tokens',0),\n"
        "              'cache_read':u.get('cache_read_input_tokens',0),'output':u.get('output_tokens',0),'usd':m.get('total_cost_usd',0)})\n"
        "        except Exception: pass\n"
        "print(json.dumps(out))")
    out = subprocess.run(cfh.SSH + [shlex.join(["python3", "-c", script, remote_root, json.dumps(runs)])],
                         capture_output=True, text=True, timeout=300).stdout
    try:
        return json.loads(out)
    except ValueError:
        return []


def meter_cycle(sup: dict, directory: Path, number: int, queue: Path, base: dict) -> None:
    """Append this cycle's per-call usage to usage.jsonl and log the spend per judged row."""
    runs = sorted({run for run, _ in rows_by_phase(queue, ("done", "reviewed", "held", "released"))})
    calls = remote_usage(base["remote_root"], runs) if runs else []
    if not calls:
        return
    with (directory / "usage.jsonl").open("a") as stream:
        for c in calls:
            stream.write(json.dumps({"cycle": number, **c}) + "\n")
    rows = sum(c["rows"] for c in calls if c["phase"] == "review-batch")
    usd = sum(c["usd"] for c in calls)
    tok = sum(c["api_input"] + c["output"] for c in calls)
    log(directory, f"cycle {number} usage: {len(calls)} calls, {rows} rows reviewed, "
                   f"{tok} tokens (input {sum(c['api_input'] for c in calls)}, output {sum(c['output'] for c in calls)}), "
                   f"USD {usd:.2f}" + (f", {usd / rows:.4f} per row, {tok // rows} tokens per row" if rows else ""))


def installed_cli() -> str:
    probe = ("import hashlib,os,sys; p=os.path.realpath(os.path.expanduser('~/.local/bin/claude')); "
             "assert '/.local/share/claude/versions/' in p, p; print(hashlib.sha256(open(p,'rb').read()).hexdigest())")
    return subprocess.run(cfh.SSH + [shlex.join(["python3", "-c", probe])], capture_output=True, text=True,
                          check=True, timeout=120).stdout.strip()


def repin_cli(config: dict, directory: Path) -> dict:
    """Policy cli_sha256 follows the installed (official versions/ path) Claude binary."""
    policy_path = Path(config["policy"])
    policy = json.loads(policy_path.read_bytes())
    current = installed_cli()
    if policy["cli_sha256"] != current:
        policy["cli_sha256"] = current
        raw = json.dumps(policy, sort_keys=True, indent=1).encode()
        policy_path.write_bytes(raw)
        config = {**config, "policy_sha256": hashlib.sha256(raw).hexdigest()}
        log(directory, f"re-pinned Claude CLI to {current[:12]}")
    return config


def wait_for_claude(directory: Path, poll: int) -> None:
    announced = False
    while not cfh.claude_available():
        if (directory / "STOP").exists():
            raise SystemExit(0)
        if not announced:
            log(directory, "Claude unavailable; waiting for the usage window")
            announced = True
        time.sleep(poll)
    if announced:
        log(directory, "Claude available again")


def run_cycle(sup: dict, directory: Path, number: int, selection: list) -> tuple:
    state = directory / f"state-c{number:03d}"
    state.mkdir(exist_ok=True)
    ids_file = directory / f"selection-c{number:03d}.json"
    ids_file.write_text(json.dumps(selection))
    config = json.loads(Path(sup["controller_config"]).read_text())
    config = repin_cli(config, directory)
    config.update(name=f"{sup['name']}-c{number:03d}", seed=f"{sup['name']}-c{number:03d}",
                  selection_ids=str(ids_file), probe_claude=True, allow_repairs=False)
    config_path = directory / f"config-c{number:03d}.json"
    config_path.write_text(json.dumps(config, indent=1))
    proc = subprocess.Popen([sys.executable, str(CONTROLLER), "--config", str(config_path), "--state", str(state),
                             "--workers", str(sup["workers"])],
                            stdout=(state / "controller.log").open("a"), stderr=subprocess.STDOUT,
                            start_new_session=True)
    CURRENT["proc"] = proc
    log(directory, f"cycle {number}: controller pid {proc.pid}, {len(selection)} rows")
    queue = state / "queue.sqlite3"
    while proc.poll() is None:
        time.sleep(sup.get("poll_seconds", 120))
        counts = phases(queue)
        stopping = (directory / "STOP").exists()
        if stopping and not (state / "PAUSE").exists():
            (state / "PAUSE").write_text("{}")
        # A window that closed mid-batch leaves held batches: drain, stop, release, start a clean cycle.
        if (counts.get("held") and not counts.get("inflight")) or (stopping and not counts.get("inflight")):
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            break
    stop_remote_runners(json.loads(Path(sup["controller_config"]).read_text())["remote_root"])
    return state, queue


CURRENT: dict = {}


def shutdown(*_):
    proc = CURRENT.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(30)
        except Exception:
            pass
    raise SystemExit(0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    a = ap.parse_args(argv)
    sup = json.loads(a.config.read_text())
    directory = Path(sup["dir"])
    directory.mkdir(parents=True, exist_ok=True)
    selection = json.loads(Path(sup["selection_ids"]).read_text())
    base = json.loads(Path(sup["controller_config"]).read_text())
    signal.signal(signal.SIGTERM, shutdown)
    log(directory, "supervisor started")
    reconcile(sup, directory, base)
    stalled = 0
    while True:
        queues = sorted(directory.glob("state-c*/queue.sqlite3"))
        left = remaining_ids(selection, queues)
        if not left:
            log(directory, "all selected rows have verdicts; done")
            return 0
        if (directory / "STOP").exists():
            log(directory, "STOP requested; exiting")
            return 0
        wait_for_claude(directory, sup.get("poll_seconds", 120) * 2)
        number = len(queues) + 1
        state, queue = run_cycle(sup, directory, number, left)
        counts = phases(queue)
        log(directory, f"cycle {number} ended: {counts}")
        if not counts:
            # Every remaining row is already claimed (verdict-less claims need a release decision): never spin on it.
            log(directory, f"cycle {number} created no jobs; {len(left)} rows are claimed without a verdict; stopping")
            return 3
        runs = sorted({run for run, _ in rows_by_phase(queue, ("held", "inflight"))})
        reconcile(sup, directory, base)
        try:
            meter_cycle(sup, directory, number, queue, base)
        except Exception as error:  # metering must never stop judging
            log(directory, f"meter failed: {error!r}")
        progress = len(left) - len(remaining_ids(selection, sorted(directory.glob("state-c*/queue.sqlite3"))))
        stalled = stalled + 1 if progress == 0 and not runs else 0
        if stalled >= 3:
            log(directory, "three cycles without progress; stopping for inspection")
            return 4
        if counts.get("reviewed"):
            log(directory, f"cycle {number}: {counts['reviewed']} reviewed batches await hand-off; rows excluded from re-judging")
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
