#!/usr/bin/env bash
# Resume an existing Claude session and send one message.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: $(basename "$0") <session-id> <message...>" >&2; exit 2; }
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
if [[ -z "${CLAUDE_BIN:-}" ]]; then CLAUDE_BIN=$(command -v claude 2>/dev/null || true); [[ -x "$CLAUDE_BIN" ]] || CLAUDE_BIN="$REPO_ROOT/../../../claude"; fi
[[ -x "$CLAUDE_BIN" ]] || { echo "Claude binary not found; set CLAUDE_BIN" >&2; exit 1; }
session=$1; shift
exec "$CLAUDE_BIN" --resume "$session" --print --no-session-persistence "$*"
