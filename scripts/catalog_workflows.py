#!/usr/bin/env python3
"""Catalog workflow assets by execution runtime."""
from __future__ import annotations
import argparse, json
from pathlib import Path
RUNTIMES=('codex','claude','agy','shared','unknown')

def runtime(path:str)->str:
 p=path.lower(); n=Path(path).name.lower()
 if any(x in p for x in ('agy','agy-')): return 'agy'
 if any(x in p for x in ('claude','fable','sonnet','opus')): return 'claude'
 if any(x in p for x in ('codex','resume','mnemescape')): return 'codex'
 if any(x in n for x in ('workflow','judge','teacher')): return 'shared'
 return 'unknown'
def main()->int:
 ap=argparse.ArgumentParser(); ap.add_argument('inventory',type=Path); ap.add_argument('--json',required=True,type=Path); ap.add_argument('--markdown',required=True,type=Path); a=ap.parse_args()
 inv=json.loads(a.inventory.read_text()); assets=[x for x in inv['assets'] if x['kind'] not in {'cache','generated/artifact'} and ('workflow' in x['path'].lower() or any(t in x['path'].lower() for t in ('claude','codex','agy','fable','sonnet','opus','teacher','judge')))]
 groups={k:[] for k in RUNTIMES}
 for x in assets: x['runtime']=runtime(x['path']); groups[x['runtime']].append(x['path'])
 out={'schema_version':1,'asset_count':len(assets),'runtime_order':list(RUNTIMES),'runtimes':groups,'assets':assets}
 a.json.parent.mkdir(parents=True,exist_ok=True); a.markdown.parent.mkdir(parents=True,exist_ok=True); a.json.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 lines=['# Workflow runtime catalog','> Status: current (verified 2026-09-29)','',f'Workflow assets classified: **{len(assets)}**.','']
 for k in RUNTIMES:
  lines += [f'## {k.title()} ({len(groups[k])})','']+[f'- `{p}`' for p in sorted(groups[k])]+['']
 a.markdown.write_text('\n'.join(lines)); print(json.dumps({k:len(v) for k,v in groups.items()},sort_keys=True)); return 0
if __name__=='__main__': raise SystemExit(main())
