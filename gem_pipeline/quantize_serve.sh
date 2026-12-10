#!/usr/bin/env bash
# Export a trained gem MoE checkpoint to GGUF and quantize it across the serving ladder.
#
# Quant ladder (pick by model size + target):
#   MXFP4_MOE  (~4.25 bpw)  DEFAULT to ~few-B: Q4-class speed, FP4-float quality (best at
#                            4-bit), native FP4 on Blackwell GPUs.
#   Q8_0       (8.0 bpw)    high-fidelity reference.
#   IQ2_S      (2.5 bpw)    "2.51-bit"-class i-quant, built with an importance matrix
#                            (imatrix). The path for the GIANT regime (the 40B goal):
#                            squeezes a big MoE into RAM and speeds CPU decode. Ruins a
#                            small model's quality, but we build+TEST it here on the pilot
#                            so the chain is proven before the 40B scale.
#
# Usage: quantize_serve.sh <checkpoint.pt> <out_dir> [moe_top_k] [calib_text_file]
#   Pass a calib_text_file (plain text in the model's domain) to also build the imatrix
#   and the IQ2_S (2.51-bit) GGUF. Omit it to do only MXFP4 + Q8_0.
set -euo pipefail
CKPT="${1:?checkpoint.pt}"; OUT="${2:?out_dir}"; TOPK="${3:-2}"; CALIB="${4:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="${LLAMA_BIN:-${HOME:-/home/user}/llama.cpp/build-local/bin}"
if [ -z "${PY:-}" ]; then
    if [ -x "$REPO/.venv/bin/python" ]; then
        PY="$REPO/.venv/bin/python"
    else
        PY="$(command -v python3 || true)"
    fi
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
    echo "[export] ERROR: no Python interpreter found. Set PY=/path/to/python or create $REPO/.venv." >&2
    exit 1
fi
if [ ! -x "$LLAMA/llama-quantize" ]; then
    echo "[quant] ERROR: llama-quantize not executable at $LLAMA/llama-quantize. Set LLAMA_BIN=/path/to/llama.cpp/build/bin or build llama.cpp locally." >&2
    exit 1
fi
mkdir -p "$OUT"

echo "[export] $CKPT -> $OUT/model-f32.gguf (arch=llama MoE)"
"$PY" "$REPO/gem_pipeline/export_gguf.py" --checkpoint "$CKPT" \
    --out "$OUT/model-f32.gguf" --moe-top-k "$TOPK" --target llama.cpp

echo "[quant] MXFP4_MOE (default serving) + Q8_0 (reference)"
"$LLAMA/llama-quantize" "$OUT/model-f32.gguf" "$OUT/model-mxfp4.gguf" MXFP4_MOE
"$LLAMA/llama-quantize" "$OUT/model-f32.gguf" "$OUT/model-q8_0.gguf"  Q8_0

# 2.51-bit / IQ2_S path -- built in + tested whenever a calibration file is supplied.
if [ -n "$CALIB" ] && [ -x "$LLAMA/llama-imatrix" ]; then
    echo "[iq2] imatrix from $CALIB -> $OUT/imatrix.dat"
    "$LLAMA/llama-imatrix" -m "$OUT/model-f32.gguf" -f "$CALIB" -o "$OUT/imatrix.dat" --chunks 32
    echo "[iq2] IQ2_S (2.51-bit, imatrix-guided) -> $OUT/model-iq2s.gguf"
    "$LLAMA/llama-quantize" --imatrix "$OUT/imatrix.dat" \
        "$OUT/model-f32.gguf" "$OUT/model-iq2s.gguf" IQ2_S
    echo "[iq2] done (expect poor quality on a SMALL model -- this validates the CHAIN for 40B)"
elif [ -n "$CALIB" ]; then
    echo "[iq2] SKIPPED: llama-imatrix not built at $LLAMA"
fi

echo "[done] quants in $OUT. Serve (Xeon: + --numa distribute; Blackwell GPU: native FP4):"
for q in mxfp4 q8_0 iq2s; do
    if [ -f "$OUT/model-$q.gguf" ]; then
        echo "  $LLAMA/llama-cli -m $OUT/model-$q.gguf -p 'int f(void){' -n 128"
    fi
done
