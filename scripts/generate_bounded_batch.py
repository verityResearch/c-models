#!/usr/bin/env python3
"""Bounded, receipted wrapper around ``scripts/generate_candidates.py``.

Runs one generator worker at a time (one per selected family index) under
``RLIMIT_AS``/``RLIMIT_CPU`` and a wall-clock timeout. Before any work it
verifies the repository is a clean source tree at the pinned commit
(``git rev-parse HEAD`` equals ``--pinned-sha`` and
``git status --porcelain`` is empty) and refuses otherwise.

Every run writes an execution receipt (argv, pinned SHA, per-worker exit
codes, output SHA-256s) with ``generate_candidates._atomic_write_json`` and
``generate_candidates._file_sha256``. Output is UNVERIFIED candidate data:
nothing here compiles or runs generated C; admission still requires the
sandboxed oracle.

Example (paths are illustrative):

    python3 scripts/generate_bounded_batch.py --pinned-sha <sha> \\
        --out .logs/gen-batch --families 0,1,2 --skip-families 1 \\
        --dupe-root strict_c_pipeline/data/verified --auto-complexity
"""
import argparse
import importlib.util
import os
import resource
import signal
import subprocess
import sys
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
GENERATOR = os.path.join(SCRIPTS_DIR, "generate_candidates.py")
VERIFICATION_LABEL = "UNVERIFIED"
_HELPERS = None


class SourceTreeError(RuntimeError):
    """Raised when the source tree is not clean at the pinned SHA."""


def _helpers():
    """Lazily load generate_candidates for its atomic-write/hash helpers."""
    global _HELPERS
    if _HELPERS is None:
        if SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, SCRIPTS_DIR)
        spec = importlib.util.spec_from_file_location(
            "_bounded_generate_candidates", GENERATOR)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _HELPERS = mod
    return _HELPERS


def verify_clean_source(repo, pinned_sha, run=subprocess.run):
    """Return HEAD if it equals pinned_sha and the tree is clean; else raise."""
    head = run(["git", "-C", repo, "rev-parse", "HEAD"],
               capture_output=True, text=True, check=False)
    if head.returncode != 0:
        raise SourceTreeError("git rev-parse failed: %s" % head.stderr.strip())
    sha = head.stdout.strip()
    if not pinned_sha or sha != pinned_sha.strip():
        raise SourceTreeError("HEAD %s != pinned %s" % (sha, pinned_sha))
    status = run(["git", "-C", repo, "status", "--porcelain"],
                 capture_output=True, text=True, check=False)
    if status.returncode != 0:
        raise SourceTreeError("git status failed: %s" % status.stderr.strip())
    if status.stdout.strip():
        raise SourceTreeError("source tree is dirty:\n" + status.stdout)
    return sha


def _parse_indices(text):
    return [int(p) for p in (text or "").split(",") if p.strip()]


def _limits(mem_bytes, cpu_seconds):
    def apply():
        if mem_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        if cpu_seconds:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    return apply


def worker_argv(args, family_index, out_dir):
    argv = [sys.executable, GENERATOR, "--out", out_dir,
            "--family-index", str(family_index)]
    if args.dupe_root:
        argv += ["--dupe-root", args.dupe_root]
    if args.auto_complexity:
        argv.append("--auto-complexity")
    argv += list(args.extra or [])
    return argv


def _output_hashes(out_dir, sha256):
    hashes = {}
    if os.path.isdir(out_dir):
        for root, _dirs, files in os.walk(out_dir):
            for name in sorted(files):
                path = os.path.join(root, name)
                hashes[os.path.relpath(path, out_dir)] = sha256(path)
    return hashes


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pinned-sha", required=True,
                   help="Exact committed SHA the clean tree must be at.")
    p.add_argument("--repo", default=REPO_ROOT)
    p.add_argument("--out", required=True, help="Batch output directory.")
    p.add_argument("--families", required=True,
                   help="Comma-separated family indices, run one at a time.")
    p.add_argument("--skip-families", default="",
                   help="Comma-separated family indices to skip.")
    p.add_argument("--dupe-root", default=None)
    p.add_argument("--auto-complexity", action="store_true")
    p.add_argument("--mem-mb", type=int, default=4096, help="RLIMIT_AS in MiB.")
    p.add_argument("--cpu-seconds", type=int, default=3600, help="RLIMIT_CPU.")
    p.add_argument("--wall-timeout", type=float, default=3600.0,
                   help="Per-worker wall-clock timeout in seconds.")
    p.add_argument("--receipt", default=None,
                   help="Receipt path (default: <out>/execution_receipt.json).")
    p.add_argument("extra", nargs=argparse.REMAINDER,
                   help="Extra args after '--' passed to generate_candidates.py.")
    return p


def _run_group(cmd, **kw):
    """subprocess.run, except a bounded worker (preexec_fn given) runs in its own session and a
    wall-clock timeout kills the whole process group, so no grandchild outlives the bound."""
    if "preexec_fn" not in kw:
        return subprocess.run(cmd, **kw)
    timeout = kw.pop("timeout", None)
    kw.pop("check", None)
    proc = subprocess.Popen(cmd, start_new_session=True, **kw)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode)


def main(argv=None, run=_run_group):
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]
    try:
        sha = verify_clean_source(args.repo, args.pinned_sha, run=run)
    except SourceTreeError as exc:
        print("refusing: %s" % exc, file=sys.stderr)
        return 2
    helpers = _helpers()
    skip = set(_parse_indices(args.skip_families))
    os.makedirs(args.out, exist_ok=True)
    workers = []
    failed = False
    for idx in _parse_indices(args.families):
        if idx in skip:
            workers.append({"family_index": idx, "skipped": True})
            continue
        out_dir = os.path.join(args.out, "family_%d" % idx)
        cmd = worker_argv(args, idx, out_dir)
        entry = {"family_index": idx, "argv": cmd, "skipped": False,
                 "timed_out": False}
        start = time.monotonic()
        try:
            proc = run(cmd, cwd=args.repo, check=False,
                       timeout=args.wall_timeout,
                       preexec_fn=_limits(args.mem_mb * 1024 * 1024,
                                          args.cpu_seconds))
            entry["exit_code"] = proc.returncode
        except subprocess.TimeoutExpired:
            entry["exit_code"] = None
            entry["timed_out"] = True
        entry["wall_seconds"] = round(time.monotonic() - start, 3)
        entry["outputs"] = _output_hashes(out_dir, helpers._file_sha256)
        if entry["exit_code"] != 0:
            failed = True
        workers.append(entry)
    try:
        verify_clean_source(args.repo, args.pinned_sha, run=run)
        clean_after = True
    except SourceTreeError as exc:
        print("source changed during generation: %s" % exc, file=sys.stderr)
        clean_after = False
        failed = True
    receipt = {
        "schema_version": 1,
        "source_clean_after": clean_after,
        "kind": "bounded_generation_receipt",
        "verification": VERIFICATION_LABEL,
        "argv": raw,
        "pinned_sha": sha,
        "limits": {"mem_mb": args.mem_mb, "cpu_seconds": args.cpu_seconds,
                   "wall_timeout": args.wall_timeout},
        "skip_families": sorted(skip),
        "workers": workers,
        "ok": not failed,
    }
    path = args.receipt or os.path.join(args.out, "execution_receipt.json")
    helpers._atomic_write_json(path, receipt)
    print("receipt: %s (%s)" % (path, VERIFICATION_LABEL))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
