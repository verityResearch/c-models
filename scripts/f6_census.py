#!/usr/bin/env python3
"""F6 forced-edge census and monotonicity recheck.

Subcommands:
  reasons     Re-run the F6 check (engine._forced_edge_overflow_check) over
              forced_edge rejects and tally verdicts / boundary reasons.
  recheck     Compare two strict_c_pipeline source trees pinned to exact Git
              SHAs over rejects+admits; any reject->admit flip is flagged as
              non-monotone (exit 1).
  gap-census  Offline: classify each function with forced_edge_state
              (parse + prove) without executing any C.

``reasons`` and ``recheck`` execute generated C only through a sandboxed
``VerificationEngine(container_mode=True)`` and fail closed (exit 2) when
Docker is unavailable. Input rows are JSON/JSONL objects with ``code`` plus
optional ``reasoning``, ``testbench``, ``instruction`` and
``verification.failure_kind``.

Examples (paths are illustrative):
  python3 scripts/f6_census.py gap-census --input judged.json
  python3 scripts/f6_census.py recheck --input rows.jsonl \\
      --old-root /path/old/checkout --old-sha <sha> --new-root . --new-sha <sha>
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Exact admission failure kinds produced by the F6 gate (engine.py); substring matching would
# also catch unrelated kinds.
F6_FAILURE_KINDS = frozenset({"forced_edge_unsupported", "forced_edge_infrastructure_error"})
# _forced_edge_overflow_check verdicts: "clear" admits; these three are definite rejects; anything
# else (infrastructure_error, a crash) is UNKNOWN and never counts as either an admit or a reject.
REJECT_VERDICTS = frozenset({"unsupported", "wrong_code", "evidence"})


class DockerUnavailable(RuntimeError):
    pass


def _flatten(row):
    """Accept flat rows, admitted datasets ({quadruplet:{...}, verification}) and accepted-corpus
    rows ({candidate:{...}}); nested sample fields are lifted, row-level fields win."""
    inner = row.get("quadruplet") or row.get("candidate") or row.get("sample")
    if isinstance(inner, dict):
        merged = dict(inner)
        merged.update({k: v for k, v in row.items() if k not in ("quadruplet", "candidate", "sample")})
        if "reasoning" not in merged and isinstance(inner.get("evidence"), str):
            merged["reasoning"] = inner["evidence"]
        return merged
    return row


def load_rows(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("samples") or data.get("rows") or data.get("candidates") or [data]
    rows = [_resolve_audit_row(_flatten(r)) for r in data if isinstance(r, dict)]
    return [r for r in rows if isinstance(r.get("code"), str)]


def _resolve_audit_row(row):
    """An admission audit-log row ({path, line, failure_kind, admitted}) carries no code: join it
    to the exact candidate line it cites. A missing or unreadable source leaves the row codeless,
    so it is dropped rather than guessed."""
    if isinstance(row.get("code"), str) or not isinstance(row.get("path"), str):
        return row
    line = row.get("line")
    if not isinstance(line, int) or line < 1:
        return row
    try:
        with open(row["path"], encoding="utf-8") as handle:
            for number, text in enumerate(handle, 1):
                if number == line:
                    candidate = _flatten(json.loads(text))
                    break
            else:
                return row
    except (OSError, json.JSONDecodeError):
        return row
    merged = dict(candidate)
    merged["verification"] = {"failure_kind": row.get("failure_kind"),
                              "passed": row.get("admitted") is True}
    merged["id"] = row.get("sample_key") or f"{row['path']}:{line}"
    return merged


def failure_kind(row):
    ver = row.get("verification") or {}
    return str(ver.get("failure_kind") or row.get("failure_kind") or "")


def is_f6_reject(row):
    return failure_kind(row) in F6_FAILURE_KINDS


def is_admit(row):
    ver = row.get("verification") or {}
    for key in ("passed", "success"):
        if key in ver:
            return ver[key] is True
    return row.get("passed", row.get("admitted", row.get("verified"))) is True


def load_pipeline(pipeline_root):
    """sys.path load of strict_c_pipeline ``src`` with cached src* modules evicted."""
    root = str(Path(pipeline_root).resolve())
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    sys.path[:] = [p for p in sys.path if p != root]
    sys.path.insert(0, root)
    return importlib.import_module("src.verification.engine")


def require_docker():
    docker = shutil.which("docker")
    if not docker:
        raise DockerUnavailable("docker not found; F6 execution refuses host fallback")
    try:
        proc = subprocess.run([docker, "info"], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise DockerUnavailable(f"docker info failed: {exc}") from exc
    if proc.returncode != 0:
        raise DockerUnavailable("docker daemon unavailable")


def make_engine(engine_mod):
    require_docker()
    engine = engine_mod.VerificationEngine(container_mode=True)
    if getattr(engine, "container_mode", None) is not True:
        raise DockerUnavailable("engine did not enable container_mode")
    return engine


def run_check(engine_mod, engine, row):
    verdict, findings = engine_mod._forced_edge_overflow_check(
        row["code"], str(row.get("reasoning") or ""), engine,
        str(row.get("testbench") or ""), instruction=str(row.get("instruction") or ""))
    return verdict, list(findings or [])


def row_id(row, index):
    return str(row.get("id") or row.get("sample_id") or index)


def cmd_reasons(args):
    mod = load_pipeline(args.pipeline_root)
    engine = make_engine(mod)
    verdicts, reasons = collections.Counter(), collections.Counter()
    rows = [r for r in load_rows(args.input) if is_f6_reject(r)]
    for row in rows:
        verdict, findings = run_check(mod, engine, row)
        verdicts[verdict] += 1
        for f in findings:
            if f.get("fired"):
                reasons[str(f.get("boundary_key") or f.get("ub_kind") or "?")] += 1
    return {"rows": len(rows), "verdicts": dict(verdicts), "reasons": dict(reasons)}


def git_head(root):
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--",
                            "strict_c_pipeline"], capture_output=True, text=True,
                           check=True).stdout.strip()
    return head, bool(dirty)


def pinned_pipeline(root, sha):
    head, dirty = git_head(root)
    if head != sha:
        raise SystemExit(f"{root}: HEAD {head} != pinned {sha}")
    if dirty:
        raise SystemExit(f"{root}: strict_c_pipeline has uncommitted changes")
    return Path(root) / "strict_c_pipeline"


def classify(verdict):
    if verdict == "clear":
        return "admit"
    if verdict in REJECT_VERDICTS:
        return "reject"
    return "unknown"


def cmd_recheck(args):
    rows = [r for r in load_rows(args.input) if is_f6_reject(r) or is_admit(r)]
    results = {}
    for label, root, sha in (("old", args.old_root, args.old_sha),
                             ("new", args.new_root, args.new_sha)):
        mod = load_pipeline(pinned_pipeline(root, sha))
        engine = make_engine(mod)
        results[label] = [run_check(mod, engine, r)[0] for r in rows]
    # --mode tightening (reject-only change): no reject may become an admit.
    # --mode extension (coverage change): no admit may be lost.
    # Both directions are always reported; an UNKNOWN verdict on either side (infrastructure error,
    # crash) cannot prove the invariant, so it fails closed unless --allow-unknown.
    forbidden = "reject->admit" if args.mode == "tightening" else "admit->reject"
    flips = collections.Counter()
    lost_admits, new_admits, unknown, violations = [], [], [], []
    for i, (old, new) in enumerate(zip(results["old"], results["new"])):
        key = f"{classify(old)}->{classify(new)}"
        flips[key] += 1
        entry = {"id": row_id(rows[i], i), "old": old, "new": new}
        if key == "admit->reject":
            lost_admits.append(entry)
        elif key == "reject->admit":
            new_admits.append(entry)
        if "unknown" in key:
            unknown.append(entry)
        if key == forbidden:
            violations.append(entry)
    ok = not violations and (args.allow_unknown or not unknown)
    return {"rows": len(rows), "old_sha": args.old_sha, "new_sha": args.new_sha, "mode": args.mode,
            "transitions": dict(flips), "lost_admits": lost_admits, "new_admits": new_admits,
            "unknown": unknown, "non_monotone": violations, "monotone": ok}


def cmd_gap_census(args):
    load_pipeline(args.pipeline_root)
    state = importlib.import_module("src.verification.forced_edge_state")
    outcomes = collections.Counter()
    per_row = []
    for i, row in enumerate(load_rows(args.input)):
        try:
            names = list(state.parsed_functions(row["code"]).keys())
        except Exception as exc:  # parse/coverage gap
            label = f"parse:{type(exc).__name__}:{str(exc)[:80]}"
            outcomes[label] += 1
            per_row.append({"id": row_id(row, i), "outcome": label})
            continue
        for name in names:
            try:
                state.prove_function_state(row["code"], name)
                label = "proved"
            except Exception as exc:
                label = f"{type(exc).__name__}:{str(exc)[:80]}"
            outcomes[label] += 1
            per_row.append({"id": row_id(row, i), "function": name, "outcome": label})
    return {"outcomes": dict(outcomes), "rows": per_row if args.detail else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_root = str(REPO / "strict_c_pipeline")
    p = sub.add_parser("reasons")
    p.add_argument("--input", required=True)
    p.add_argument("--pipeline-root", default=default_root)
    p = sub.add_parser("recheck")
    p.add_argument("--input", required=True)
    for side in ("old", "new"):
        p.add_argument(f"--{side}-root", required=True, help="clean Git checkout root")
        p.add_argument(f"--{side}-sha", required=True)
    p.add_argument("--mode", required=True, choices=("tightening", "extension"),
                   help="tightening: forbid reject->admit; extension: forbid admit->reject")
    p.add_argument("--allow-unknown", action="store_true",
                   help="do not fail on verdicts that are neither clear nor a definite reject")
    p = sub.add_parser("gap-census")
    p.add_argument("--input", required=True)
    p.add_argument("--pipeline-root", default=default_root)
    p.add_argument("--detail", action="store_true")
    args = ap.parse_args(argv)
    try:
        result = {"reasons": cmd_reasons, "recheck": cmd_recheck,
                  "gap-census": cmd_gap_census}[args.cmd](args)
    except DockerUnavailable as exc:
        print(f"fail-closed: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.cmd == "recheck" and not result["monotone"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
