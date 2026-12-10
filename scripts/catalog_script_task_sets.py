#!/usr/bin/env python3
"""Build task-oriented sets over the durable scripts inventory."""
from __future__ import annotations
import argparse, json
from pathlib import Path

SET_ORDER = ("training", "corpus_work", "model_design", "generation", "judging_admission", "analyzer_closure", "operations", "audit_reporting", "development_tests")

def task_sets(path: str, category: str, kind: str) -> list[str]:
    p = path.lower(); name = Path(path).name.lower(); out=[]
    if kind == "test" or "/tests/" in p: out.append("development_tests")
    if any(x in p for x in ("train", "training", "checkpoint", "grpo", "qlora", "lora")): out.append("training")
    if any(x in p for x in ("corpus", "dataset", "holdout", "sample", "dedupe", "catalog", "merge")): out.append("corpus_work")
    if any(x in p for x in ("model", "architecture", "tokenizer", "quant", "export", "gguf")): out.append("model_design")
    if category == "generation" or any(x in name for x in ("generate", "family", "candidate")): out.append("generation")
    if category == "validation/admission" or any(x in name for x in ("judge", "admit", "verify", "precheck")): out.append("judging_admission")
    if "analyzer" in p or "closure" in p or "replay" in name: out.append("analyzer_closure")
    if category == "operations" or any(x in p for x in ("resume", "operation", "runner", "hook")): out.append("operations")
    if category in {"audit", "packaging/reporting", "crypto"} or any(x in name for x in ("audit", "report", "manifest", "check_")): out.append("audit_reporting")
    if not out: out.append("operations" if category == "core" else "audit_reporting")
    return list(dict.fromkeys(out))

def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("inventory", type=Path); ap.add_argument("--json", type=Path, required=True); ap.add_argument("--markdown", type=Path, required=True); ap.add_argument("--verified-date", default=None, help="YYYY-MM-DD for the docs status header (default: today)")
    a=ap.parse_args(); inv=json.loads(a.inventory.read_text()); assets=[x for x in inv["assets"] if x["kind"] not in {"cache","generated/artifact"}]
    sets={k:[] for k in SET_ORDER}
    for item in assets:
        item["task_sets"]=task_sets(item["path"], item["category"], item["kind"])
        for key in item["task_sets"]: sets[key].append(item["path"])
    data={"schema_version":1,"source_inventory":str(a.inventory),"asset_count":len(assets),"set_order":list(SET_ORDER),"sets":sets,"assets":assets}
    a.json.parent.mkdir(parents=True,exist_ok=True); a.markdown.parent.mkdir(parents=True,exist_ok=True)
    a.json.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    lines=["# Scripts task sets", f"> Status: current (verified {a.verified_date or __import__('datetime').date.today().isoformat()})", "", f"Durable assets classified: **{len(assets)}**.", "", "Each script may belong to multiple sets when it participates in more than one task.", ""]
    for key in SET_ORDER:
        lines += [f"## {key.replace('_',' ').title()} ({len(sets[key])})", ""]
        lines += [f"- `{p}`" for p in sorted(sets[key])]; lines.append("")
    a.markdown.write_text("\n".join(lines))
    print(json.dumps({"asset_count":len(assets),"sets":{k:len(v) for k,v in sets.items()}},sort_keys=True)); return 0
if __name__ == "__main__": raise SystemExit(main())
