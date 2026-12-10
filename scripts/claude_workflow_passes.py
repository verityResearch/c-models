#!/usr/bin/env python3
"""Generate the bounded pass manifest for Claude workflow audits."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

PASSES = (
    (1, "model_and_effort", "Verify backend-attested model identity and requested/effective effort."),
    (2, "collaboration", "Verify leader, workers, peer visibility, and shared dropbox coordination."),
    (3, "provenance", "Verify source, row assignment, snapshot, and hash pinning."),
    (4, "schema_and_closure", "Verify schema validation, raw output retention, and closure separation."),
    (5, "failure_handling", "Verify timeout, retry, terminal receipt, and cleanup behavior."),
    (6, "arc_continuity", "Verify seven-phase continuity, replay, parity, and evidence handoff."),
    (7, "adversarial", "Try to identify a false-closure path and require a concrete fix."),
)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    a = ap.parse_args(); a.workspace.mkdir(parents=True, exist_ok=True)
    repo = a.repo.resolve(); files = sorted(str(p.relative_to(repo)) for p in repo.glob("scripts/run_*analyzer*.py"))
    manifest = {"schema":"claude-workflow-pass-manifest-v1", "repo":str(repo), "repo_head":None,
                "files":files, "passes":[{"number":n,"name":name,"objective":obj,
                "status":"pending"} for n,name,obj in PASSES]}
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    (a.workspace/"pass-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"passes":len(PASSES),"manifest":str(a.workspace/"pass-manifest.json")}))
    return 0
if __name__ == "__main__": raise SystemExit(main())
