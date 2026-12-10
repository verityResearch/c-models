#!/usr/bin/env bash
# Per-line oracle on a tier root in the derived trace image, in parallel, with per-row results (D-20261002-115).
#   usage: run_oracle_parallel.sh <tier root> <results.json> [procs]     (DOCKER_HOST selects the docker daemon)
set -eu
ROOT=$(cd "$1" && pwd); RES=$(realpath "$2"); PROCS=${3:-8}; HERE=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cp -r "$ROOT" "$W/tier"; cp "$HERE/verify_c_working.py" "$W/"; chmod -R a+rwX "$W"
docker run --rm --network none --memory 8g --pids-limit 2048 --cap-drop ALL --security-opt no-new-privileges \
  -v "$W":/w "${TRACE_IMAGE:-cmodels-strict-c-trace:gdb}" bash -c "cd /w && python3 verify_c_working.py tier --procs $PROCS --results results.json" || true   # exit 1 only means some rows were rejected: the results file says which
cp "$W/results.json" "$RES"
