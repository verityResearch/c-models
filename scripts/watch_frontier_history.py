#!/usr/bin/env python3
"""Notify the lead mailbox when frontier history processing stops progressing."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time


def snapshot(state: Path, database: Path) -> tuple[object, ...]:
    queue = state / "queue.sqlite3"
    with sqlite3.connect(f"file:{queue}?mode=ro", uri=True) as connection:
        phases = tuple(connection.execute(
            "SELECT phase,count(*) FROM jobs GROUP BY phase ORDER BY phase"))
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        accepted = connection.execute(
            "SELECT count(*) FROM accepted_samples").fetchone()[0]
    logs = tuple(sorted(
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        for path in state.glob("*.log") if path.is_file()))
    release = state / "latest-release.json"
    release_marker = (release.stat().st_size, release.stat().st_mtime_ns) \
        if release.is_file() else None
    return phases, accepted, logs, release_marker


def notify(recipient: str, state: Path, stale_seconds: int) -> None:
    subprocess.run([
        "_send", recipient,
        f"Frontier Sonnet controller has made no queue, log, acceptance, or release "
        f"progress for {stale_seconds} seconds. Inspect {state}/status.json and queue.sqlite3."
    ], check=True, timeout=30)


def run(state: Path, database: Path, recipient: str, stale_seconds: int,
        interval: int) -> None:
    previous = snapshot(state, database)
    progressed_at = time.monotonic()
    alerted = False
    while True:
        time.sleep(interval)
        current = snapshot(state, database)
        if current != previous:
            previous = current
            progressed_at = time.monotonic()
            alerted = False
        elif not alerted and time.monotonic() - progressed_at >= stale_seconds:
            notify(recipient, state, stale_seconds)
            alerted = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--recipient", default="lead")
    parser.add_argument("--stale-seconds", type=int, default=600)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.stale_seconds < 1 or args.interval < 1:
        parser.error("timings must be positive")
    run(args.state.resolve(), args.database.resolve(), args.recipient,
        args.stale_seconds, args.interval)


if __name__ == "__main__":
    main()
