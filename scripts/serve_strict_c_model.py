#!/usr/bin/env python3
"""Local single-user endpoint for interacting with the strict-C tinyModel.

Defaults to the scale7000 4M checkpoint. Loads the model once, then serves a
browser UI at ``/`` plus a JSON API (``/generate``, ``/health``, ``/verify``).
``/verify`` always runs generated C in the strict-C sandbox
(``container_mode=True``); with Docker unavailable it refuses to execute rather
than falling back to the host, so this server has no host compile-and-run path.
Uses the *exact* generation path the audit harness uses
(``load_eval_model_from_state`` + a tokenizer-compatible reasoning prompt
scaffold), so what you see here matches audit behavior.

    cd ~/c-models
    ./.venv/bin/python scripts/serve_strict_c_model.py
    # then open http://127.0.0.1:8000

The model is *narrow-domain*: it was trained only on strict-C function specs of
the form "Implement int f_NNNNN(int seed): ...". Free-form English is
out-of-distribution and will produce garbage — phrase tasks like the prefilled
example. Bind stays on 127.0.0.1 (localhost only) by default.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from typing import Any, ClassVar, Dict, Optional, TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from gem_pipeline.main import TinyLanguageModel

# Repo root is one level up from scripts/. chdir there so the relative default
# checkpoint/tokenizer paths resolve regardless of where the server is launched,
# and the local runtime resolves repository-relative configuration consistently.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)
# Insert in reverse priority because each new entry goes at index zero. GEM
# must remain first so ``from main`` resolves the trainer, never strict-C's
# generation entry point.
for _p in ("strict_c_pipeline", "scripts", "gem_pipeline"):
    _ap = os.path.abspath(_p)
    if _ap not in sys.path:
        sys.path.insert(0, _ap)

from reasoning_envelope import (  # noqa: E402
    prompt_with_reasoning_seed,
    reasoning_format_from_run_config,
    reasoning_tags_for_format,
    split_reasoning_response,
)

DEFAULT_CHECKPOINT = (
    "strict_c_pipeline/data/ablation_work/"
    "curated_scale7000_formulafix_seq3072_d256.pt"
)
DEFAULT_TOKENIZER = "strict_c_pipeline/data/ablation_work/tok.json"

# Sampling above 2.0 is not useful for this narrow-domain tiny model and makes
# output approach an unstable near-uniform draw. Keep the HTTP contract bounded
# to the conventional 0.0 (greedy) through 2.0 sampling range.
MAX_SAMPLING_TEMPERATURE = 2.0

# A completion may use at most one configured context window, and no request
# may monopolize the serialized model lock for more than 4096 decode steps even
# when a future checkpoint has a larger context. The default 768-token budget
# remains comfortably inside the current 3072-token context.
ABSOLUTE_MAX_NEW_TOKENS = 4096

# Keep request parsing and tokenization bounded before client input can reach
# JSON decoding or the tokenizer. Strict-C prompts are normally a few hundred
# bytes, so these limits leave ample room for legitimate requests while making
# accidental or hostile multi-megabyte inputs fail before allocation-heavy
# work. The body cap also bounds /verify payloads.
MAX_REQUEST_BODY_BYTES = 64 * 1024
MAX_INSTRUCTION_BYTES = 16 * 1024
VERIFY_TOKEN_HEADER = "X-CModels-Verify-Token"
MIN_VERIFY_TOKEN_BYTES = 32

EXAMPLE_INSTRUCTION = (
    "Implement int f_124708(int seed): build 5 pre-images ((seed+i) mod 68), "
    "apply the affine map (4*x + 1) mod 68 to each, and return the sum of the "
    "mapped values."
)

# Response-envelope parsing, mirrored from src/audit/auditor.py so the extracted
# `code` matches exactly what the verifier would be handed during an audit.
_LEADING_REASONING_CLOSE = re.compile(
    r"^\s*(?:</(?:think|thought)>\s*)+", re.I)
_CODE_FENCE = re.compile(r"```c\s*(.*?)```", re.S | re.I)


def split_response(raw: str) -> Dict[str, str]:
    """Split a raw response envelope into thought + extracted C code."""
    thought, body, _closed = split_reasoning_response(raw)
    body = _LEADING_REASONING_CLOSE.sub("", body)
    m = _CODE_FENCE.search(body)
    code = (m.group(1) if m else body).strip()
    return {"thought": thought or "", "code": code}


class RequestValidationError(ValueError):
    """A client-controlled request error that must be returned as HTTP 400."""


class RequestTooLargeError(RequestValidationError):
    """A bounded-input violation that must be returned as HTTP 413."""


def canonical_host_name(value: str) -> str:
    """Return one comparison form for an HTTP host name or IP literal."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise RequestValidationError("invalid Host header")
    value = value.rstrip(".")
    if not value:
        raise RequestValidationError("invalid Host header")
    try:
        return ipaddress.ip_address(value).compressed
    except ValueError:
        pass
    try:
        ascii_name = value.encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise RequestValidationError("invalid Host header") from None
    if (
            len(ascii_name) > 253
            or any(
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or re.fullmatch(r"[a-z0-9-]+", label) is None
                for label in ascii_name.split(".")
            )):
        raise RequestValidationError("invalid Host header")
    return ascii_name


def parse_http_authority(value: str) -> tuple[str, Optional[int]]:
    """Parse one bare Host-style authority without credentials or paths."""
    if not isinstance(value, str) or not value:
        raise RequestValidationError("invalid Host header")
    try:
        parsed = urlsplit("//" + value)
        port = parsed.port
    except ValueError:
        raise RequestValidationError("invalid Host header") from None
    if (
            parsed.scheme
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.hostname is None):
        raise RequestValidationError("invalid Host header")
    return canonical_host_name(parsed.hostname), port


def resolve_allowed_hosts(
    bind_host: str, explicit_hosts: Optional[list[str]] = None
) -> frozenset[str]:
    """Resolve the exact Host-header names accepted by the local server."""
    bind = canonical_host_name(bind_host)
    explicit = explicit_hosts or []
    allowed = {canonical_host_name(item) for item in explicit}
    if bind in {"0.0.0.0", "::"}:
        if not allowed:
            raise SystemExit(
                "wildcard --host requires at least one --allowed-host")
        return frozenset(allowed)
    try:
        loopback = ipaddress.ip_address(bind).is_loopback
    except ValueError:
        loopback = bind == "localhost"
    if loopback:
        allowed.update({"127.0.0.1", "::1", "localhost"})
    else:
        allowed.add(bind)
    return frozenset(allowed)


def resolve_verify_token(value: Optional[str] = None) -> str:
    """Return a strong per-process verification nonce."""
    token = value if value is not None else secrets.token_urlsafe(32)
    if not isinstance(token, str):
        raise SystemExit("CMODELS_VERIFY_TOKEN must be text")
    try:
        token_bytes = token.encode("utf-8")
    except UnicodeEncodeError:
        raise SystemExit("CMODELS_VERIFY_TOKEN must be valid UTF-8") from None
    if not MIN_VERIFY_TOKEN_BYTES <= len(token_bytes) <= 512:
        raise SystemExit(
            "CMODELS_VERIFY_TOKEN must contain between "
            f"{MIN_VERIFY_TOKEN_BYTES} and 512 UTF-8 bytes")
    if not all(33 <= ord(char) <= 126 for char in token):
        raise SystemExit(
            "CMODELS_VERIFY_TOKEN must contain printable ASCII without whitespace")
    return token


def valid_utf8_size(value: str, field: str) -> int:
    """Return encoded size or reject JSON strings that cannot be UTF-8."""
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise RequestValidationError(
            f"'{field}' must contain valid Unicode text") from None


def validate_generation_request(
    body: Dict[str, Any],
    max_top_k: Optional[int] = None,
    max_new_tokens_limit: int = ABSOLUTE_MAX_NEW_TOKENS,
    max_instruction_bytes: int = MAX_INSTRUCTION_BYTES,
) -> Dict[str, Any]:
    """Validate and normalize every client-controlled generation option."""
    instruction = body.get("instruction")
    if not isinstance(instruction, str):
        raise RequestValidationError(
            "missing 'instruction' (non-empty string)")
    # A Python string has at least one UTF-8 byte per code point, so this O(1)
    # check rejects enormous direct-call inputs without first copying/encoding
    # the whole string. The bounded encode then handles multibyte text exactly.
    if len(instruction) > max_instruction_bytes:
        raise RequestTooLargeError(
            "'instruction' must not exceed server UTF-8 byte limit "
            f"({max_instruction_bytes})")
    instruction_utf8_size = valid_utf8_size(instruction, "instruction")
    if instruction_utf8_size > max_instruction_bytes:
        raise RequestTooLargeError(
            "'instruction' must not exceed server UTF-8 byte limit "
            f"({max_instruction_bytes})")
    if not instruction.strip():
        raise RequestValidationError(
            "missing 'instruction' (non-empty string)")

    max_new_tokens = body.get("max_new_tokens")
    if "max_new_tokens" in body and (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens <= 0):
        raise RequestValidationError(
            "'max_new_tokens' must be a positive integer")
    if max_new_tokens is not None and max_new_tokens > max_new_tokens_limit:
        raise RequestValidationError(
            "'max_new_tokens' must not exceed server limit "
            f"({max_new_tokens_limit})")

    temperature = body.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(
            temperature, (int, float)):
        raise RequestValidationError(
            "'temperature' must be a finite number between 0.0 and "
            f"{MAX_SAMPLING_TEMPERATURE:.1f}")
    try:
        temperature_value = float(temperature)
    except (OverflowError, ValueError):
        raise RequestValidationError(
            "'temperature' must be a finite number between 0.0 and "
            f"{MAX_SAMPLING_TEMPERATURE:.1f}") from None
    if (
            not math.isfinite(temperature_value)
            or not 0.0 <= temperature_value <= MAX_SAMPLING_TEMPERATURE):
        raise RequestValidationError(
            "'temperature' must be a finite number between 0.0 and "
            f"{MAX_SAMPLING_TEMPERATURE:.1f}")

    top_k = body.get("top_k")
    if top_k is not None and (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0):
        raise RequestValidationError(
            "'top_k' must be null or a positive integer")
    if top_k is not None and max_top_k is not None and top_k > max_top_k:
        raise RequestValidationError(
            f"'top_k' must not exceed model vocabulary size ({max_top_k})")

    return {
        "instruction": instruction,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature_value,
        "top_k": top_k,
    }


def validate_server_generation_config(
    seq_len: int, default_max_new_tokens: int
) -> int:
    """Validate CLI generation settings and return the effective hard cap."""
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise SystemExit(f"--seq-len must be a positive integer, got {seq_len!r}")
    limit = min(seq_len, ABSOLUTE_MAX_NEW_TOKENS)
    if (
            isinstance(default_max_new_tokens, bool)
            or not isinstance(default_max_new_tokens, int)
            or default_max_new_tokens <= 0):
        raise SystemExit(
            "--max-new-tokens must be a positive integer, got "
            f"{default_max_new_tokens!r}")
    if default_max_new_tokens > limit:
        raise SystemExit(
            f"--max-new-tokens={default_max_new_tokens} exceeds the server "
            f"generation limit ({limit}) for --seq-len={seq_len}")
    return limit


class ModelServer:
    """Loads the model once and serializes generation behind a lock."""

    def __init__(self, args: argparse.Namespace):
        self.allowed_hosts = resolve_allowed_hosts(
            getattr(args, "host", "127.0.0.1"),
            getattr(args, "allowed_host", None),
        )
        self.verify_token = resolve_verify_token(
            os.environ.get("CMODELS_VERIFY_TOKEN")
        )
        from checkpoint_model_loader import (
            load_eval_model_from_state,
        )
        from checkpoint_metadata import (
            CheckpointMetadataError,
            load_checkpoint_consumer_bundle,
        )

        # Reject an impossible explicit request before touching checkpoint or
        # tokenizer bytes. Metadata-derived contexts are validated below.
        if args.seq_len is not None:
            validate_server_generation_config(
                args.seq_len, args.max_new_tokens)

        # Projection shapes do not encode head partitioning, context length, or
        # dense/MoE routing semantics. Resolve the complete contract before
        # loading weights or validating generation limits.
        try:
            with load_checkpoint_consumer_bundle(
                args.checkpoint,
                args.tokenizer,
                {
                    "d_model": args.d_model,
                    "num_heads": getattr(args, "num_heads", None),
                    "n_layers": args.n_layers,
                    "n_kv_heads": getattr(args, "n_kv_heads", None),
                    "seq_len": args.seq_len,
                    "rope_theta": getattr(args, "rope_theta", None),
                    "d_ff": getattr(args, "d_ff", None),
                    "use_mla": getattr(args, "use_mla", None),
                    "use_moe": getattr(args, "use_moe", None),
                    "num_experts": getattr(args, "num_experts", None),
                    "moe_top_k": getattr(args, "moe_top_k", None),
                    "moe_aux_coef": getattr(args, "moe_aux_coef", None),
                },
            ) as bundle:
                architecture = bundle.architecture
                max_new_tokens_limit = validate_server_generation_config(
                    architecture["seq_len"], args.max_new_tokens)
                snapshot = bundle.snapshot
                loaded_checkpoint_sha256 = snapshot.checkpoint_sha256
                loaded_tokenizer_sha256 = snapshot.tokenizer_sha256
                loaded_reasoning_format = reasoning_format_from_run_config(
                    snapshot.run_config)
                if snapshot.tokenizer_sha256 is None:
                    raise CheckpointMetadataError(
                        "checkpoint consumer bundle lost its tokenizer snapshot")
                trainer, tokenizer = load_eval_model_from_state(
                    bundle.state,
                    args.tokenizer,
                    **architecture,
                    checkpoint_path=snapshot.checkpoint_path,
                    checkpoint_run_config=snapshot.run_config,
                    actual_tokenizer_sha256=snapshot.tokenizer_sha256,
                    tokenizer_bytes=snapshot.read_tokenizer_bytes(),
                    device=torch.device("cpu") if args.cpu else None,
                )
        except CheckpointMetadataError as exc:
            raise SystemExit(str(exc)) from exc
        # The shared loader uses the scratch factory, which builds this model.
        self.model = cast("TinyLanguageModel", trainer.model)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = next(self.model.parameters()).device
        self.seq_len = architecture["seq_len"]
        self.num_heads = architecture["num_heads"]
        self.default_max_new_tokens = args.max_new_tokens
        self.max_new_tokens_limit = max_new_tokens_limit
        self.max_instruction_bytes = MAX_INSTRUCTION_BYTES
        self.checkpoint = args.checkpoint
        self.checkpoint_sha256 = loaded_checkpoint_sha256
        self.tokenizer_sha256 = loaded_tokenizer_sha256
        self.reasoning_format = loaded_reasoning_format
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self._lock = threading.Lock()

        # /verify always runs generated C in the strict-C sandbox
        # (explicit container_mode=True). Doctrine: with Docker
        # unavailable the engine refuses to execute rather than falling back to
        # the host, so this server never compiles-and-runs untrusted C on the
        # host. Best-effort build: if the verifier cannot be constructed,
        # /verify reports unavailable instead of taking down /generate.
        self.verifier = None
        try:
            from src_root_loader import activate_src_root

            try:
                activate_src_root("strict_c_pipeline")
                from src.verification.engine import VerificationEngine

                self.verifier = VerificationEngine(container_mode=True)
            finally:
                # Activating strict src must not change bare main's GEM priority.
                gem_root = os.path.join(REPO_ROOT, "gem_pipeline")
                while gem_root in sys.path:
                    sys.path.remove(gem_root)
                sys.path.insert(0, gem_root)
        except Exception as exc:  # noqa: BLE001 - /verify degrades, /generate stays up
            print(f"WARNING: /verify unavailable ({type(exc).__name__}: {exc})",
                  flush=True)

    def generate(
        self,
        instruction: str,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        request_body: Dict[str, Any] = {
            "instruction": instruction,
            "temperature": temperature,
            "top_k": top_k,
        }
        if max_new_tokens is not None:
            request_body["max_new_tokens"] = max_new_tokens
        request = validate_generation_request(
            request_body,
            max_top_k=self.tokenizer.vocab_size,
            max_new_tokens_limit=self.max_new_tokens_limit,
            max_instruction_bytes=getattr(
                self, "max_instruction_bytes", MAX_INSTRUCTION_BYTES),
        )
        budget = request["max_new_tokens"] or self.default_max_new_tokens
        temperature = request["temperature"]
        top_k = request["top_k"]
        # temperature <= 0 => deterministic greedy decode (the audit default).
        greedy = not (temperature and temperature > 0)
        seeded_prompt = prompt_with_reasoning_seed(
            instruction,
            self.tokenizer,
            getattr(self, "reasoning_format", None),
        )
        ids = self.tokenizer.encode(seeded_prompt)
        if len(ids) > self.seq_len:
            raise RequestTooLargeError(
                "tokenized instruction prompt must not exceed model context "
                f"({self.seq_len} tokens)")
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        t0 = time.time()
        with self._lock:
            with torch.no_grad():
                out = self.model.generate(
                    input_ids,
                    max_new_tokens=budget,
                    eos_id=self.tokenizer.eos_id,
                    temperature=float(temperature) if not greedy else 1.0,
                    top_k=int(top_k) if (top_k and not greedy) else None,
                    greedy=greedy,
                )
        elapsed = time.time() - t0
        new_ids = out[0, len(ids):].tolist()
        truncated = self.tokenizer.eos_id not in new_ids
        open_tag, _ = reasoning_tags_for_format(
            getattr(self, "reasoning_format", None))
        raw = f"{open_tag}\n" + self.tokenizer.decode(new_ids)
        parts = split_response(raw)
        return {
            "instruction": instruction,
            "raw": raw,
            "thought": parts["thought"],
            "code": parts["code"],
            "truncated": truncated,
            "new_tokens": len(new_ids),
            "prompt_tokens": len(ids),
            "greedy": greedy,
            "temperature": 0.0 if greedy else float(temperature),
            "top_k": None if greedy else (int(top_k) if top_k else None),
            "elapsed_s": round(elapsed, 3),
        }

    def verify(self, code: str, testbench: str) -> Dict[str, Any]:
        if self.verifier is None:
            return {"success": False, "enabled": False,
                    "errors": ["verification unavailable (strict-C sandbox "
                               "could not be initialized)"]}
        with self._lock:
            res = self.verifier.verify_c_code(code, testbench)
        res = dict(res)
        res["enabled"] = True
        return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "params": self.n_params,
            "vocab_size": self.tokenizer.vocab_size,
            "device": str(self.device),
            "seq_len": self.seq_len,
            "num_heads": self.num_heads,
            "default_max_new_tokens": self.default_max_new_tokens,
            "max_new_tokens_limit": self.max_new_tokens_limit,
            "max_request_body_bytes": MAX_REQUEST_BODY_BYTES,
            "max_instruction_bytes": self.max_instruction_bytes,
            "verify_enabled": self.verifier is not None,
            "allowed_hosts": sorted(self.allowed_hosts),
        }


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>scale7000 · strict-C tinyModel</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{color-scheme:dark}
 body{font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;margin:0;
   background:#0d1117;color:#c9d1d9}
 header{padding:14px 20px;border-bottom:1px solid #21262d;background:#010409}
 header b{color:#58a6ff} header .meta{color:#6e7681;font-size:12px;margin-top:4px}
 main{max-width:960px;margin:0 auto;padding:20px}
 label{display:block;color:#8b949e;font-size:12px;margin:14px 0 4px}
 textarea,input,button{font:inherit;background:#0d1117;color:#c9d1d9;
   border:1px solid #30363d;border-radius:6px;padding:8px}
 textarea{width:100%;box-sizing:border-box;resize:vertical}
 .row{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end;margin-top:8px}
 .row>div{flex:0 0 auto} .row input{width:110px}
 button{background:#238636;border-color:#2ea043;color:#fff;cursor:pointer;
   padding:8px 18px;margin-top:14px} button:disabled{opacity:.5;cursor:wait}
 button.alt{background:#21262d;border-color:#30363d;color:#c9d1d9}
 h3{color:#8b949e;font-size:12px;text-transform:uppercase;letter-spacing:.05em;
   margin:22px 0 6px;border-bottom:1px solid #21262d;padding-bottom:4px}
 pre{background:#010409;border:1px solid #21262d;border-radius:6px;padding:12px;
   overflow:auto;white-space:pre-wrap;word-break:break-word;margin:0}
 pre.code{color:#7ee787;white-space:pre} .thought{color:#d2a8ff}
 .warn{background:#3d1e00;border:1px solid #9e6a03;color:#f0b429;padding:8px 12px;
   border-radius:6px;margin-top:12px;display:none}
 .stat{color:#6e7681;font-size:12px;margin-top:8px}
 .note{color:#6e7681;font-size:12px;margin-top:6px}
 details{margin-top:14px} summary{cursor:pointer;color:#8b949e;font-size:12px}
 #verifybox{display:none;border-top:1px solid #21262d;margin-top:24px;padding-top:8px}
 .ok{color:#7ee787} .bad{color:#ff7b72}
</style></head><body>
<header><b>scale7000</b> · 4M strict-C tinyModel <span id="hmeta" class="meta"></span></header>
<main>
 <label>Instruction <span class="note">— must match the trained spec form: "Implement int f_NNNNN(int seed): ..."</span></label>
 <textarea id="instr" rows="4"></textarea>
 <div class="row">
   <div><label>max_new_tokens</label><input id="mnt" type="number" min="1" value="768"></div>
   <div><label>temperature <span class="note">(0 = greedy; max 2)</span></label><input id="temp" type="number" min="0" max="2" step="0.1" value="0"></div>
   <div><label>top_k <span class="note">(blank = off)</span></label><input id="topk" type="number" min="1" placeholder=""></div>
 </div>
 <button id="go">Generate</button>
 <span id="busy" class="stat"></span>
 <div id="warn" class="warn">⚠ Output hit the token budget without emitting &lt;eos&gt; — the answer is truncated. Raise max_new_tokens.</div>
 <div id="out" style="display:none">
   <h3>Reasoning &lt;thought&gt;</h3><pre class="thought" id="thought"></pre>
   <h3>C code</h3><pre class="code" id="code"></pre>
   <div class="stat" id="stat"></div>
   <div id="verifybox">
     <label>testbench (for host-gcc verify)</label>
     <textarea id="tb" rows="4"></textarea>
     <button id="verify" class="alt">Verify code</button>
     <span id="vres" class="stat"></span>
   </div>
   <details><summary>raw response envelope</summary><pre id="raw"></pre></details>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
$('instr').value=%EXAMPLE%;
let VERIFY=false;
fetch('/health').then(r=>r.json()).then(h=>{
  $('hmeta').textContent=`· ${h.params.toLocaleString()} params · ${h.device} · ctx ${h.seq_len} · vocab ${h.vocab_size}`;
  $('mnt').max=h.max_new_tokens_limit;
  VERIFY=h.verify_enabled;
});
async function gen(){
  $('go').disabled=true; $('busy').textContent='generating…'; $('warn').style.display='none';
  const body={instruction:$('instr').value,max_new_tokens:+$('mnt').value,
    temperature:+$('temp').value, top_k: $('topk').value?+$('topk').value:null};
  const t0=performance.now();
  try{
    const r=await fetch('/generate',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
    const d=await r.json();
    if(d.error){$('busy').textContent='error: '+d.error; $('go').disabled=false; return;}
    $('out').style.display='block';
    $('thought').textContent=d.thought||'(no <thought> block)';
    $('code').textContent=d.code||'(no code extracted)';
    $('raw').textContent=d.raw;
    $('stat').textContent=`${d.new_tokens} tokens · ${d.elapsed_s}s · ${d.greedy?'greedy':'temp '+d.temperature+(d.top_k?' top_k '+d.top_k:'')} · prompt ${d.prompt_tokens} tok`;
    $('warn').style.display=d.truncated?'block':'none';
    $('verifybox').style.display=VERIFY?'block':'none';
    $('vres').textContent='';
  }catch(e){$('busy').textContent='request failed: '+e;}
  $('busy').textContent=''; $('go').disabled=false;
}
async function verify(){
  $('verify').disabled=true; $('vres').textContent='verifying…';
  try{
    const r=await fetch('/verify',{method:'POST',headers:{
      'content-type':'application/json','X-CModels-Verify-Token':%VERIFY_TOKEN%},
      body:JSON.stringify({code:$('code').textContent,testbench:$('tb').value})});
    const d=await r.json();
    $('vres').innerHTML = d.success ? '<span class="ok">✓ PASS</span>'
      : '<span class="bad">✗ '+((d.errors&&d.errors.join('; '))||'fail')+'</span>';
  }catch(e){$('vres').textContent='verify failed: '+e;}
  $('verify').disabled=false;
}
$('go').onclick=gen;
$('instr').addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')gen();});
$('verify').onclick=verify;
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "strictC/1.0"
    # Bound idle socket reads/writes, not time spent generating or verifying.
    timeout = 30.0
    srv: ClassVar[ModelServer]  # assigned before constructing any handler
    server: ThreadingHTTPServer

    def _send(self, code: int, payload: Any, ctype="application/json"):
        if ctype == "application/json":
            data = json.dumps(payload).encode("utf-8")
        else:
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _validate_request_site(self) -> None:
        """Reject DNS rebinding and cross-origin browser requests."""
        host_headers = self.headers.get_all("Host", [])
        if len(host_headers) != 1:
            raise RequestValidationError("exactly one Host header is required")
        host, port = parse_http_authority(host_headers[0])
        allowed = getattr(
            self.srv,
            "allowed_hosts",
            frozenset({"127.0.0.1", "::1", "localhost"}),
        )
        server_port = self.server.server_port
        if host not in allowed or (port is not None and port != server_port):
            raise RequestValidationError("request Host is not allowed")

        origin_headers = self.headers.get_all("Origin", [])
        if len(origin_headers) > 1:
            raise RequestValidationError("multiple Origin headers are invalid")
        if not origin_headers:
            return
        try:
            origin = urlsplit(origin_headers[0])
            origin_host, origin_port = parse_http_authority(origin.netloc)
        except ValueError:
            raise RequestValidationError("request Origin is not allowed") from None
        if (
                origin.scheme.lower() != "http"
                or origin.username is not None
                or origin.password is not None
                or origin.path
                or origin.query
                or origin.fragment
                or origin_host != host
                or origin_host not in allowed
                or (origin_port if origin_port is not None else 80)
                != server_port):
            raise RequestValidationError("request Origin is not allowed")

    def _require_verify_token(self) -> None:
        values = self.headers.get_all(VERIFY_TOKEN_HEADER, [])
        expected = getattr(self.srv, "verify_token", "")
        if (
                len(values) != 1
                or not isinstance(expected, str)
                or not expected
                or not expected.isascii()
                or not values[0].isascii()
                or not secrets.compare_digest(values[0], expected)):
            raise RequestValidationError("invalid verification token")

    def _body(self) -> Dict[str, Any]:
        if self.headers.get("Transfer-Encoding") is not None:
            raise RequestValidationError(
                "Transfer-Encoding is unsupported; send Content-Length")
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            raise RequestValidationError("missing Content-Length")
        if len(lengths) != 1:
            raise RequestValidationError("invalid Content-Length")
        raw_length = lengths[0]
        if raw_length.startswith("-") and raw_length[1:].isdecimal():
            raise RequestValidationError("Content-Length must not be negative")
        if not raw_length.isascii() or not raw_length.isdecimal():
            raise RequestValidationError("invalid Content-Length")
        # Normalize leading zeroes, then compare bounded decimal strings before
        # calling int(). Python deliberately rejects extremely long decimal
        # conversions; allowing an attacker-controlled 5000-digit header to
        # reach int() would otherwise disconnect the request without a reply.
        normalized_length = raw_length.lstrip("0") or "0"
        body_limit_text = str(MAX_REQUEST_BODY_BYTES)
        if (
                len(normalized_length) > len(body_limit_text)
                or (
                    len(normalized_length) == len(body_limit_text)
                    and normalized_length > body_limit_text
                )):
            raise RequestTooLargeError(
                "request body must not exceed server byte limit "
                f"({MAX_REQUEST_BODY_BYTES})")
        length = int(normalized_length)
        if length == 0:
            return {}
        raw_body = self.rfile.read(length)
        if len(raw_body) != length:
            raise RequestValidationError("incomplete request body")
        body = json.loads(raw_body.decode("utf-8"))
        if not isinstance(body, dict):
            raise TypeError("JSON request body must be an object")
        return body

    def do_GET(self):
        try:
            self._validate_request_site()
        except RequestValidationError as exc:
            self._send(403, {"error": str(exc)})
            return
        if self.path in ("/", "/index.html"):
            page = PAGE.replace(
                "%EXAMPLE%", json.dumps(EXAMPLE_INSTRUCTION)
            ).replace(
                "%VERIFY_TOKEN%", json.dumps(self.srv.verify_token)
            )
            self._send(200, page, ctype="text/html; charset=utf-8")
        elif self.path == "/health":
            self._send(200, self.srv.health())
        elif self.path == "/favicon.ico":
            self._send(204, b"", ctype="application/octet-stream")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            self._validate_request_site()
        except RequestValidationError as exc:
            self._send(403, {"error": str(exc)})
            return
        content_types = self.headers.get_all("Content-Type", [])
        if (
                len(content_types) != 1
                or self.headers.get_content_type() != "application/json"):
            self._send(
                415,
                {"error": "Content-Type must be application/json"},
            )
            return
        if self.path == "/verify":
            try:
                self._require_verify_token()
            except RequestValidationError as exc:
                self._send(403, {"error": str(exc)})
                return
        try:
            body = self._body()
        except TimeoutError:
            self.close_connection = True
            self._send(408, {"error": "request body timed out"})
            return
        except RequestTooLargeError as exc:
            self._send(413, {"error": str(exc)})
            return
        except RequestValidationError as exc:
            self._send(400, {"error": str(exc)})
            return
        except TypeError as exc:
            self._send(400, {"error": str(exc)})
            return
        except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                RecursionError,
                ValueError,
        ) as exc:
            self._send(400, {"error": f"bad JSON: {exc}"})
            return
        try:
            if self.path == "/generate":
                vocab_size = getattr(
                    getattr(self.srv, "tokenizer", None), "vocab_size", None)
                request = validate_generation_request(
                    body,
                    max_top_k=(
                        vocab_size if isinstance(vocab_size, int) else None),
                    max_new_tokens_limit=getattr(
                        self.srv,
                        "max_new_tokens_limit",
                        ABSOLUTE_MAX_NEW_TOKENS,
                    ),
                    max_instruction_bytes=getattr(
                        self.srv,
                        "max_instruction_bytes",
                        MAX_INSTRUCTION_BYTES,
                    ),
                )
                result = self.srv.generate(**request)
                self._send(200, result)
            elif self.path == "/verify":
                code = body.get("code", "")
                testbench = body.get("testbench", "")
                if not isinstance(code, str):
                    self._send(400, {"error": "'code' must be a string"})
                    return
                if not isinstance(testbench, str) or not testbench.strip():
                    self._send(
                        400,
                        {"error": "missing 'testbench' (non-empty string)"},
                    )
                    return
                valid_utf8_size(code, "code")
                valid_utf8_size(testbench, "testbench")
                self._send(200, self.srv.verify(code, testbench))
            else:
                self._send(404, {"error": "not found"})
        except RequestTooLargeError as exc:
            self._send(413, {"error": str(exc)})
        except RequestValidationError as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - report to client, keep serving
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):  # quieter default logging
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument(
        "--num-heads", type=int, default=None,
        help="Attention heads. Defaults to checkpoint run_config metadata; "
             "required when no metadata sidecar exists.")
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--rope-theta", type=float, default=None)
    p.add_argument("--d-ff", type=int, default=None)
    mla_group = p.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    p.set_defaults(use_mla=None)
    moe_group = p.add_mutually_exclusive_group()
    moe_group.add_argument("--use-moe", dest="use_moe", action="store_true")
    moe_group.add_argument("--no-use-moe", dest="use_moe", action="store_false")
    p.set_defaults(use_moe=None)
    p.add_argument("--num-experts", type=int, default=None)
    p.add_argument("--moe-top-k", type=int, default=None)
    p.add_argument("--moe-aux-coef", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=768,
                   help="Default generation budget (per-request override supported).")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address. Default localhost-only; do not expose without reason.")
    p.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Additional exact Host-header name. Required at least once for "
             "a wildcard bind; repeat for multiple names.",
    )
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is present.")
    return p


def main() -> int:
    args = build_parser().parse_args()
    print(f"Loading {args.checkpoint} ...", flush=True)
    srv = ModelServer(args)
    Handler.srv = srv
    h = srv.health()
    print(f"Ready: {h['params']:,} params on {h['device']}, "
          f"verify={'on' if h['verify_enabled'] else 'off'}", flush=True)
    with ThreadingHTTPServer((args.host, args.port), Handler) as httpd:
        url = f"http://{args.host}:{httpd.server_port}"
        print(
            f"{VERIFY_TOKEN_HEADER}: {srv.verify_token} "
            "(required by POST /verify)",
            flush=True,
        )
        print(f"Serving strict-C tinyModel at {url}  (Ctrl-C to stop)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")
            httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
