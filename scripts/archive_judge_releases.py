#!/usr/bin/env python3
"""Archive the older release snapshots of the judge supervisor (D-20261002-77/-79). COPY AND VERIFY ONLY: nothing is removed.

Every `state-c*/release-*` directory is a full cumulative snapshot of its cycle, so all but the newest K of a cycle are
redundant. This script (1) selects the older ones, (2) proves per cycle that each older release's samples are a subset of the
newest release's samples, (3) writes a manifest of ids, sizes and sha256 of the plain files, (4) streams a tar through zstd
to a second host, and (5) verifies there: zstd integrity, the tar member count, and every plain file's sha256 after
extraction into a scratch directory. Removal on this host is a separate, owner-confirmed step (`--print-removals`).

    python3 scripts/archive_judge_releases.py --dir <judge-supervisor-v2> --keep 3 --host maple --dest archive/<name> --report <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_ids(release: Path) -> set:
    out = set()
    for line in (release / "samples.jsonl").read_text().splitlines():
        if line.strip():
            out.add(hashlib.sha256(line.encode()).hexdigest())
    return out


def plan(root: Path, keep: int):
    older, newest = [], {}
    for state in sorted(root.glob("state-c*")):
        rel = sorted(state.glob("release-*"), key=lambda p: int(p.name.split("-")[1]))
        if len(rel) > keep:
            older += rel[:-keep]
        if rel:
            newest[state.name] = rel[-1]
    return older, newest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--host", required=True)
    ap.add_argument("--dest", required=True, help="directory on the host, relative to its home")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--print-removals", action="store_true", help="print the verified-archived directories and exit")
    a = ap.parse_args(argv)
    older, newest = plan(a.dir, a.keep)
    if a.print_removals:
        rep = json.loads(a.report.read_text())
        if not rep.get("verified_on_host"):
            raise SystemExit("the archive was not verified on the host; refusing to list removals")
        print("\n".join(rep["archived"]))
        return 0
    # (2) subset proof per cycle
    proofs = {}
    for rel in older:
        last = newest[rel.parent.name]
        proofs.setdefault(rel.parent.name, {"newest": last.name, "checked": 0})
        if not sample_ids(rel) <= sample_ids(last):
            raise SystemExit(f"{rel} is not a subset of {last}: refusing to archive")
        proofs[rel.parent.name]["checked"] += 1
    # (3) manifest of plain files
    files = {}
    for rel in older:
        for f in sorted(rel.iterdir()):
            files[str(f.relative_to(a.dir))] = {"size": f.stat().st_size, "sha256": sha(f)}
    sums = "".join(f"{v['sha256']}  {k}\n" for k, v in sorted(files.items()))
    report = {"dir": str(a.dir), "keep_per_cycle": a.keep, "archived": [str(r.relative_to(a.dir)) for r in older],
              "subset_proofs": proofs, "files": len(files), "plain_bytes": sum(v["size"] for v in files.values()),
              "host": a.host, "dest": a.dest, "verified_on_host": False}
    a.report.write_text(json.dumps({**report, "file_hashes": files}, indent=1, sort_keys=True))
    # (4) stream to the host at idle priority
    members = [str(r.relative_to(a.dir)) for r in older]
    ssh = ["ssh", "-o", "BatchMode=yes", a.host]
    subprocess.run(ssh + [f"mkdir -p {a.dest}"], check=True)
    subprocess.run(ssh + [f"cat > {a.dest}/SHA256SUMS"], input=sums.encode(), check=True)
    tar = subprocess.Popen(["nice", "-n", "19", "ionice", "-c", "3", "tar", "-C", str(a.dir), "-cf", "-", *members], stdout=subprocess.PIPE)
    zst = subprocess.Popen(["nice", "-n", "19", "zstd", "-T2", "-3", "-q"], stdin=tar.stdout, stdout=subprocess.PIPE)
    tar.stdout.close()
    send = subprocess.run(ssh + [f"cat > {a.dest}/releases.tar.zst"], stdin=zst.stdout)
    zst.stdout.close()
    if tar.wait() or zst.wait() or send.returncode:
        raise SystemExit("copy failed")
    # (5) verification on the host
    check = (f"set -e; cd {a.dest}; zstd -t -q releases.tar.zst; n=$(zstd -dc releases.tar.zst | tar -t | grep -vc '/$' || true); "
             f"echo members=$n; rm -rf verify.tmp; mkdir verify.tmp; zstd -dc releases.tar.zst | tar -x -C verify.tmp; "
             f"(cd verify.tmp && sha256sum -c --quiet ../SHA256SUMS) && echo sha256_ok; rm -rf verify.tmp; ls -l releases.tar.zst | awk '{{print $5}}'")
    out = subprocess.run(ssh + [check], capture_output=True, text=True)
    print(out.stdout.strip())
    ok = out.returncode == 0 and "sha256_ok" in out.stdout and f"members={len(files)}" in out.stdout
    report["verified_on_host"] = bool(ok)
    report["host_output"] = out.stdout.strip()
    a.report.write_text(json.dumps({**report, "file_hashes": files}, indent=1, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
