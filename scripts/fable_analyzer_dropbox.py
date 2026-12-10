#!/usr/bin/env python3
"""Append/read immutable steering events for a prepared Fable analyzer review."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sys

SCRATCH_ROOT = Path("/tmp/c-models/compound-engineering-1000")


def resolve_workspace(raw: str) -> Path:
    candidate = Path(raw)
    if candidate.is_symlink():
        raise ValueError("workspace symlink refused")
    workspace = candidate.resolve(strict=True)
    root = SCRATCH_ROOT.resolve(strict=True)
    if not workspace.is_relative_to(root) or not workspace.is_dir():
        raise ValueError("workspace must be a prepared directory under the scoped scratch root")
    return workspace


def event_dir(workspace: Path) -> Path:
    path = workspace / "working" / "dropbox" / "events"
    if path.is_symlink() or not path.is_dir():
        raise ValueError("prepared workspace has no regular dropbox event directory")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(workspace):
        raise ValueError("dropbox path escapes workspace")
    return resolved


def read_events(workspace: Path) -> list[dict]:
    directory = event_dir(workspace)
    events = []
    for path in sorted(directory.glob("update-*.json")):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid dropbox event path: {path.name}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(item, dict) or item.get("event_id") != path.stem:
            raise ValueError(f"event identity mismatch: {path.name}")
        events.append(item)
    return events


def add_event(workspace: Path, sender: str, message: str) -> dict:
    if not re.fullmatch(r"[a-z0-9_-]{1,32}", sender):
        raise ValueError("sender must be a short lowercase identifier")
    message = message.strip()
    if not message or len(message) > 4000:
        raise ValueError("message must contain 1..4000 characters")
    directory = event_dir(workspace)
    lock_path = directory.parent / ".writer.lock"
    if lock_path.is_symlink():
        raise ValueError("dropbox lock symlink refused")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        existing = read_events(workspace)
        sequence = len(existing) + 1
        if existing and existing[-1]["event_id"] != f"update-{sequence - 1:06d}":
            raise ValueError("dropbox event sequence is not contiguous")
        event_id = f"update-{sequence:06d}"
        event = {
            "event_id": event_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "sender": sender,
            "message": message,
        }
        payload = (json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode()
        tmp = directory / f".{event_id}.{os.getpid()}.tmp"
        out_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(out_fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            target = directory / f"{event_id}.json"
            if target.exists() or target.is_symlink():
                raise ValueError("event already exists")
            os.replace(tmp, target)
            dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            tmp.unlink(missing_ok=True)
        return event
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add")
    add.add_argument("--sender", default="owner")
    add.add_argument("--message", required=True)
    sub.add_parser("read")
    args = parser.parse_args()
    try:
        workspace = resolve_workspace(args.workspace)
        result = add_event(workspace, args.sender, args.message) if args.action == "add" else read_events(workspace)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"dropbox error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
