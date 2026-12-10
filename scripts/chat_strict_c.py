#!/usr/bin/env python3
"""Interactive REPL for the strict-C tinyModel.

This is NOT a conversational chat model — scale7000 is a single-turn strict-C
function generator with no dialogue history. Each line you type is an
*independent* instruction (spec in, `<thought>` + C out). The REPL adds live
controls (temperature, token budget), colored output, readline history, and an
inline verify loop so you can iterate specs and check them against the real
gcc oracle.

    cd ~/c-models
    ./.venv/bin/python scripts/chat_strict_c.py            # talk to running server
    ./.venv/bin/python scripts/chat_strict_c.py --local --allow-verify  # self-host, no server

Type :help for commands. Ctrl-D or :q to quit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

try:  # arrow-key history + line editing when available; harmless if absent
    import readline  # noqa: F401
except Exception:  # pragma: no cover
    pass

EXAMPLE = (
    "Implement int f_124708(int seed): build 5 pre-images ((seed+i) mod 68), "
    "apply the affine map (4*x + 1) mod 68 to each, and return the sum of the "
    "mapped values."
)

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


DIM = lambda s: c(s, "2")
GREEN = lambda s: c(s, "32")
RED = lambda s: c(s, "31")
CYAN = lambda s: c(s, "36")
MAGENTA = lambda s: c(s, "35")
YELLOW = lambda s: c(s, "33")
BOLD = lambda s: c(s, "1")


# --- backends: HTTP client (default) or in-process model (--local) ------------

class HttpBackend:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _req(self, path, obj=None):
        data = json.dumps(obj).encode() if obj is not None else None
        headers = {"content-type": "application/json"} if obj is not None else {}
        req = urllib.request.Request(self.url + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())

    def health(self):
        return self._req("/health")

    def generate(self, instruction, temperature, max_new_tokens, top_k):
        return self._req("/generate", {
            "instruction": instruction, "temperature": temperature,
            "max_new_tokens": max_new_tokens, "top_k": top_k})

    def verify(self, code, testbench):
        return self._req("/verify", {"code": code, "testbench": testbench})


class LocalBackend:
    def __init__(self, args):
        from serve_strict_c_model import ModelServer  # sets CWD + sys.path on import
        self.srv = ModelServer(args)

    def health(self):
        return self.srv.health()

    def generate(self, instruction, temperature, max_new_tokens, top_k):
        return self.srv.generate(instruction, max_new_tokens=max_new_tokens,
                                 temperature=temperature or 0.0, top_k=top_k)

    def verify(self, code, testbench):
        return self.srv.verify(code, testbench)


# --- REPL ---------------------------------------------------------------------

HELP = """commands:
  :help                 show this
  :temp <float>         sampling temperature (0 = greedy/deterministic)
  :tokens <int>         max_new_tokens budget
  :topk <int|off>       top-k sampling cutoff (only used when temp > 0)
  :raw                  toggle showing the raw reasoning envelope
  :verify [path]        verify the LAST generated code; path = testbench file,
                        or omit to paste one (end with a lone '.')
  :tb [path|off]        set a persistent testbench (auto-verify every gen);
                        path = file, omit to paste, 'off' to clear
  :example [run]        print the in-distribution example ('run' to generate it)
  :settings             show current settings
  :q / :quit            exit
anything else is treated as an instruction and sent to the model."""


def read_block(hint: str) -> str:
    print(DIM(hint))
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == ".":
            break
        lines.append(line)
    return "\n".join(lines)


def load_testbench(arg: str) -> str | None:
    """Return testbench text from a file path, or paste mode if arg is empty."""
    if arg:
        try:
            return open(os.path.expanduser(arg)).read()
        except OSError as e:
            print(RED(f"could not read {arg}: {e}"))
            return None
    tb = read_block("paste testbench, end with a lone '.' on its own line:")
    return tb or None


def show_verify(res: dict) -> None:
    if not res.get("enabled", True):
        print(YELLOW(
            "verify: unavailable (the strict-C sandbox could not be initialized)"))
        return
    if res.get("success"):
        print(GREEN("verify: ✓ PASS"))
    else:
        errs = res.get("errors") or ["fail"]
        print(RED("verify: ✗ " + "; ".join(str(e) for e in errs)[:600]))


def do_generate(backend, state, instruction):
    temp = state["temperature"]
    print(DIM(f"⋯ generating ({'greedy' if temp <= 0 else f'temp {temp}'}, "
              f"≤{state['tokens'] or 'default'} tok)…"))
    try:
        d = backend.generate(instruction, temp, state["tokens"], state["topk"])
    except urllib.error.URLError as e:
        print(RED(f"request failed: {e}  — is the server up? (see :help / --local)"))
        return
    if d.get("error"):
        print(RED("error: " + d["error"]))
        return
    state["last_code"] = d.get("code", "")
    thought = d.get("thought") or "(model emitted no closed reasoning block — likely out-of-distribution)"
    print(MAGENTA("┌ thought"))
    print(DIM(thought))
    print(GREEN("├ code"))
    print(d.get("code") or "(no code extracted)")
    if state["show_raw"]:
        print(DIM("├ raw"))
        print(DIM(d.get("raw", "")))
    stats = (f"└ {d.get('new_tokens','?')} tok · {d.get('elapsed_s','?')}s · "
             f"{'greedy' if d.get('greedy') else 'temp ' + str(d.get('temperature'))}"
             f"{'' if d.get('greedy') or not d.get('top_k') else ' top_k ' + str(d.get('top_k'))}")
    print(CYAN(stats))
    if d.get("truncated"):
        print(YELLOW("⚠ truncated — hit token budget without <eos>; raise :tokens"))
    if state["testbench"]:
        show_verify(backend.verify(state["last_code"], state["testbench"]))


def handle_command(backend, state, line) -> bool:
    """Return False to signal quit."""
    parts = line[1:].split(maxsplit=1)
    cmd = parts[0].lower() if parts else ""
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd in ("q", "quit", "exit"):
        return False
    elif cmd == "help":
        print(HELP)
    elif cmd == "temp":
        try:
            state["temperature"] = float(arg)
            print(DIM(f"temperature = {state['temperature']} "
                      f"({'greedy' if state['temperature'] <= 0 else 'sampling'})"))
        except ValueError:
            print(RED("usage: :temp <float>"))
    elif cmd == "tokens":
        try:
            state["tokens"] = int(arg)
            print(DIM(f"max_new_tokens = {state['tokens']}"))
        except ValueError:
            print(RED("usage: :tokens <int>"))
    elif cmd == "topk":
        if arg.lower() in ("off", "none", "0", ""):
            state["topk"] = None
            print(DIM("top_k = off"))
        else:
            try:
                state["topk"] = int(arg)
                print(DIM(f"top_k = {state['topk']}"))
            except ValueError:
                print(RED("usage: :topk <int|off>"))
    elif cmd == "raw":
        state["show_raw"] = not state["show_raw"]
        print(DIM(f"show raw = {state['show_raw']}"))
    elif cmd == "verify":
        if not state.get("last_code"):
            print(RED("nothing to verify yet — generate something first"))
        else:
            tb = load_testbench(arg)
            if tb:
                show_verify(backend.verify(state["last_code"], tb))
    elif cmd == "tb":
        if arg.lower() == "off":
            state["testbench"] = None
            print(DIM("persistent testbench cleared"))
        else:
            tb = load_testbench(arg)
            if tb:
                state["testbench"] = tb
                print(DIM(f"persistent testbench set ({len(tb)} chars) — auto-verify on"))
    elif cmd == "example":
        print(CYAN(EXAMPLE))
        if arg.lower() == "run":
            do_generate(backend, state, EXAMPLE)
    elif cmd == "settings":
        print(DIM(f"temperature={state['temperature']} tokens={state['tokens']} "
                  f"top_k={state['topk']} raw={state['show_raw']} "
                  f"testbench={'set' if state['testbench'] else 'none'}"))
    else:
        print(RED(f"unknown command :{cmd} — try :help"))
    return True


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000",
                   help="Server URL (default). Ignored under --local.")
    p.add_argument("--local", action="store_true",
                   help="Load the model in-process instead of using a running server.")
    # local-mode model flags (mirror serve_strict_c_model.py defaults)
    p.add_argument("--checkpoint", default="strict_c_pipeline/data/ablation_work/"
                   "curated_scale7000_formulafix_seq3072_d256.pt")
    p.add_argument("--tokenizer", default="strict_c_pipeline/data/ablation_work/tok.json")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=3072)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--allow-verify", action="store_true",
                   help="(local mode) enable host-gcc verify")
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        backend = LocalBackend(args) if args.local else HttpBackend(args.url)
        health = backend.health()
    except urllib.error.URLError as e:
        print(RED(f"cannot reach server at {args.url}: {e}"))
        print(DIM("start it with:  ./.venv/bin/python scripts/serve_strict_c_model.py --allow-verify"))
        print(DIM("or run this chat self-hosted:  ... scripts/chat_strict_c.py --local --allow-verify"))
        return 1

    print(BOLD("strict-C tinyModel · interactive REPL"))
    print(DIM(f"  {health['params']:,} params · {health['device']} · ctx {health['seq_len']} · "
              f"verify {'on' if health.get('verify_enabled') else 'off'}"))
    print(DIM("  single-turn, narrow-domain: phrase specs like"))
    print(DIM("    Implement int f_NNNNN(int seed): build N pre-images ((seed+i) mod M), "
              "apply the affine map (a*x + b) mod M to each, and return the sum."))
    print(DIM("  :help for commands · :example to see one · Ctrl-D to quit"))

    state = {"temperature": 0.0, "tokens": None, "topk": None,
             "show_raw": False, "testbench": None, "last_code": ""}
    prompt = CYAN("strict-c ▸ ")
    while True:
        try:
            line = input(prompt)
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\n" + DIM("(interrupted — Ctrl-D or :q to quit)"))
            continue
        line = line.strip()
        if not line:
            continue
        if line.startswith(":") or line.startswith("/"):
            if not handle_command(backend, state, line):
                break
            continue
        do_generate(backend, state, line)
    print(DIM("bye."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
