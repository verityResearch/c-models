#!/usr/bin/env bash
# Run scripts/verify_c_working.py on a tier root inside the derived trace image: no network, memory/pid limits, all
# capabilities dropped (gdb ptrace works unprivileged), the row C never runs on the host.   usage: run_sandboxed.sh <tier root>
set -eu
ROOT=$(cd "$1" && pwd); HERE=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cp -r "$ROOT" "$W/tier"; cp "$HERE/verify_c_working.py" "$W/"; chmod -R a+rwX "$W"
docker run --rm --network none --memory 2g --pids-limit 256 --cap-drop ALL --security-opt no-new-privileges \
  -v "$W":/w "${TRACE_IMAGE:-cmodels-strict-c-trace:gdb}" bash -c "cd /w && python3 verify_c_working.py tier"
