#!/usr/bin/env python3
"""Run one bounded Claude pass and always emit a durable terminal receipt."""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path

def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--workspace",type=Path,required=True)
    ap.add_argument("--model",required=True); ap.add_argument("--effort",required=True)
    ap.add_argument("--timeout",type=int,default=600); ap.add_argument("--max-turns",type=int,default=8)
    a=ap.parse_args(); w=a.workspace; w.mkdir(parents=True,exist_ok=True)
    prompt=w/"prompt.txt"; out=w/"stdout.json"; err=w/"stderr.log"; receipt=w/"receipt.json"
    cmd=[str(Path.home()/".local/bin/claude"),"--print","--restricted","--no-session-persistence",
         "--setting-sources","","--disable-slash-commands","--strict-mcp-config","--mcp-config",'{"mcpServers":{}}',
         "--settings",'{"disableAllHooks":true}',"--add-dir",str(Path.cwd()),"--model",a.model,"--effort",a.effort,
         "--max-turns",str(a.max_turns),"--tools","Read,Glob,Grep","--allowedTools","Read,Glob,Grep",
         "--disallowedTools","Bash,Edit,Write,Task,WebFetch,WebSearch","--output-format","json"]
    started=time.time(); status="success"; code=None
    if not prompt.is_file():
        receipt.write_text(json.dumps({"status":"input_missing","model":a.model,"effort":a.effort,
            "max_turns":a.max_turns,"timeout_seconds":a.timeout,"returncode":None,
            "elapsed_seconds":0.0,"stdout_bytes":0,"stderr_bytes":0},indent=2)+"\n")
        print(receipt.read_text(), end="")
        return 2
    try:
        with prompt.open() as inp, out.open("w") as so, err.open("w") as se:
            p=subprocess.run(cmd,stdin=inp,stdout=so,stderr=se,text=True,timeout=a.timeout,check=False)
            code=p.returncode
            if code: status="process_error"
    except subprocess.TimeoutExpired:
        status="timeout"
    if status=="success":
        try:
            env=json.loads(out.read_text());
            if env.get("type")!="result" or env.get("subtype")!="success" or env.get("is_error") is not False: status="invalid_receipt"
        except (ValueError,OSError): status="invalid_receipt"
    receipt.write_text(json.dumps({"status":status,"model":a.model,"effort":a.effort,"max_turns":a.max_turns,
        "timeout_seconds":a.timeout,"returncode":code,"elapsed_seconds":round(time.time()-started,3),
        "stdout_bytes":out.stat().st_size if out.exists() else 0,"stderr_bytes":err.stat().st_size if err.exists() else 0},indent=2)+"\n")
    print(json.dumps(json.loads(receipt.read_text())))
    return 0 if status=="success" else 2
if __name__=="__main__": raise SystemExit(main())
