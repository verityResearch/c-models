#!/usr/bin/env python3
"""Reproduce the pinned LoRA-reorder converter from a llama.cpp b10950 tree (D-20261002-03).

Copies convert_lora_to_gguf.py and conversion/ from --llama into --out, verifies the base sha256s,
applies lora_reorder.patch, verifies the patched sha256s. Fails closed on any mismatch. The patch
makes _reorder_v_heads permute the matching LoRA factor (B rows for output-dim reorders, A columns
for the input-dim out_proj reorder); the plain-tensor path is unchanged. It also makes the converter
emit a separate Q8_0 expert adapter (expert-lora.gguf) when the checkpoint has expert_lora.safetensors;
that code lives in expert_lora_gguf.py, copied next to the converter and pinned too.

    python3 scripts/vendor/llama_cpp_b10950_lora_reorder/apply.py --llama <llama.cpp-b10950> --out <dir>
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERT_LORA_GGUF_SHA = "a6ad3f9cfd51db772900a7dde04ba237515ee426398c7713934d39f687e7799e"
PINS = {
    "convert_lora_to_gguf.py": ("3c5f109f3d7a5ef530ea388d8e994512df6f544ce1aa8b2e39be446223637b93",
                                "7513d3f0798fa3d6f3ad7d3c2ebca2a499daaea461e2bc9fc33f6e1054538d28"),
    "conversion/qwen.py": ("b783f53598e1a65cb0ef7fbe0d0f52da472e2784f63acf13a5aea00f623cfaa6",
                           "a732434465b03ec3b2332d3ace97975187ac3dcf2e52443d8a16bade9457add2"),
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llama", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    for name, (base, _) in PINS.items():
        if sha(a.llama / name) != base:
            raise SystemExit(f"{name}: base sha256 mismatch (need llama.cpp b10950)")
    a.out.mkdir(parents=True)
    shutil.copy2(a.llama / "convert_lora_to_gguf.py", a.out / "convert_lora_to_gguf.py")
    shutil.copytree(a.llama / "conversion", a.out / "conversion")
    subprocess.run(["patch", "-p1", "-s", "-d", str(a.out), "-i", str(HERE / "lora_reorder.patch")], check=True)
    shutil.copy2(HERE / "expert_lora_gguf.py", a.out / "expert_lora_gguf.py")
    bad = [n for n, (_, patched) in PINS.items() if sha(a.out / n) != patched]
    if sha(a.out / "expert_lora_gguf.py") != EXPERT_LORA_GGUF_SHA:
        bad.append("expert_lora_gguf.py")
    if bad:
        raise SystemExit(f"patched sha256 mismatch: {bad}")
    (a.out / "PINNED").write_text("".join(f"{n} {p}\n" for n, (_, p) in PINS.items())
                                  + f"expert_lora_gguf.py {EXPERT_LORA_GGUF_SHA}\n")
    print("ok", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
