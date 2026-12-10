#!/usr/bin/env python3
"""Priority lane for mwQwen's new samples (D-20261002-108): they are analysed ahead of the backlog and judged ahead of the
running judge queue.

    python3 scripts/analyzer_pool.py enqueue --pool <pool> --backlog <file.jsonl> --analyzer-root <ws> --priority 1
    python3 scripts/priority_lane.py            # timer entry, every ten minutes

Analyzer side: priority chunks are claimed first by every lane (retries keep their priority). Judge side (this script): once
no priority chunk is open and the enqueued keys have not been judged, it asks the running judge supervisors to drain (STOP file
marked `prio`; in-flight batches finish, nothing is killed), starts `pool_refeed.py --priority` as soon as the controller lock is
free (24 workers), and restarts the drained supervisors when the priority supervisor has finished. State: .logs/priority-lane/state.json.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

H = Path.home() / "c-models"
LOGS = H / ".logs"
POOL = LOGS / "analyzer-pool-20261006" / "pool"
STATE = LOGS / "priority-lane" / "state.json"


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def units(pattern="judge-supervisor-*"):
    out = sh(["systemctl", "--user", "list-units", pattern + ".service", "--state=active", "--no-legend", "--plain"]).stdout
    return [l.split()[0].removesuffix(".service") for l in out.splitlines() if l.strip()]


def controller_running():
    return sh(["pgrep", "-f", "continue_frontier_history"]).returncode == 0


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {"fed_keys_mtime": 0, "drained": [], "prio_unit": None}


def save(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st))


def step(now=None) -> str:
    st = load()
    keys = POOL / "priority-keys.json"
    # 1. a priority supervisor is judging: wait; when it has finished, bring the drained supervisors back
    if st["prio_unit"]:
        if st["prio_unit"] in units():
            return "priority supervisor running"
        for unit in st["drained"]:
            stop = LOGS / unit / "STOP"
            if stop.exists() and stop.read_text().strip() == "prio":
                stop.unlink()
            sh(["systemctl", "--user", "start", unit])
        st.update(prio_unit=None, drained=[])
        save(st)
        return "priority supervisor finished; drained supervisors restarted"
    if not keys.exists() or keys.stat().st_mtime <= st["fed_keys_mtime"]:
        return "nothing new in the priority lane"
    status = json.loads(sh([sys.executable, str(H / "scripts/analyzer_pool.py"), "status", "--pool", str(POOL)]).stdout)
    if status["priority_open"]["chunks"]:
        return f"analyzer still working on {status['priority_open']['rows']} priority rows"
    # 2. results are in: drain the running supervisors, then start the priority one when the controller lock is free
    if controller_running():
        for unit in units():
            stop = LOGS / unit / "STOP"
            if not stop.exists():
                stop.write_text("prio")
            if unit not in st["drained"]:
                st["drained"].append(unit)
        save(st)
        return "draining the running judge supervisors"
    tag = "prio" + time.strftime("%m%d%H%M")
    out = sh([sys.executable, str(H / "scripts/pool_refeed.py"), "--tag", tag, "--priority", "--workers", "24"])
    started = re.search(r"started (judge-supervisor-\S+) with", out.stdout)
    if started:
        st.update(prio_unit=started.group(1), fed_keys_mtime=keys.stat().st_mtime)
    else:   # nothing to judge (all duplicates or already judged): stand down and restore
        st.update(fed_keys_mtime=keys.stat().st_mtime)
        for unit in st["drained"]:
            stop = LOGS / unit / "STOP"
            if stop.exists() and stop.read_text().strip() == "prio":
                stop.unlink()
            sh(["systemctl", "--user", "start", unit])
        st["drained"] = []
    save(st)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip()[-200:]


if __name__ == "__main__":
    print(time.strftime("%T"), step())
