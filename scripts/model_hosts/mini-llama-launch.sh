#!/bin/bash
# Serve one llama.cpp model for slate on mini's wired en0 address (D-20261002-46). Usage: llama-launch.sh embed|coder
set -u
A=$HOME/.local/share/localAgent
BIN=$A/runtime/llama.cpp-b10950-macos-arm64/llama-b10950/llama-server
for i in $(seq 1 60); do IP=$(ipconfig getifaddr en0 2>/dev/null); [ -n "$IP" ] && break; sleep 5; done
[ -n "${IP:-}" ] || { echo "en0 has no address" >&2; exit 1; }
case "$1" in
  embed) exec $BIN --model $A/models/nomic-embed-text-v2-moe-q8_0.gguf --alias nomic-embed-text-v2 --host $IP --port 18083 \
           --api-key-file $HOME/.config/modelwire/mini-embed.key --embeddings --ctx-size 2048 --parallel 1 --n-gpu-layers 999 ;;
  coder) exec $BIN --model $A/models/mellum4b/Mellum-4b-base-Q6_K.gguf --alias mellum-4b --host $IP --port 18086 \
           --api-key-file $HOME/.config/modelwire/mini-coder.key --ctx-size 8192 --parallel 1 --n-gpu-layers 999 --flash-attn on --cache-type-k q8_0 ;;
  *) echo "usage: $0 embed|coder" >&2; exit 2 ;;
esac
