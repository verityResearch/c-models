#!/usr/bin/env bash
# Queue a message for Codex; optionally wake an idle session through a PTY.
set -euo pipefail
usage() { echo "usage: $(basename "$0") <thread-or-uuid> <message...>" >&2; exit 2; }
[[ $# -ge 2 ]] || usage
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
if [[ -z "${CODEX_BIN:-}" ]]; then CODEX_BIN=$(command -v codex 2>/dev/null || true); [[ -x "$CODEX_BIN" ]] || CODEX_BIN="$REPO_ROOT/codex"; fi
[[ -x "$CODEX_BIN" ]] || { echo "codex binary not found; set CODEX_BIN" >&2; exit 1; }
thread=$1; shift; message="$*"
# Tag the sender so the Codex side can answer: CLAUDE_REPLY_SESSION is the live Claude session name (default: cmDev).
# Reply route for Codex -> Claude is scripts/claude_agent_msg.sh <session> '<message>' (native SendMessage, wakes idle sessions).
if [[ -n "${CLAUDE_REPLY_SESSION:-}" || -z "${CODEX_MSG_NO_TAG:-}" ]]; then
  message="[from Claude session ${CLAUDE_REPLY_SESSION:-cmDev}; reply with: scripts/claude_agent_msg.sh ${CLAUDE_REPLY_SESSION:-cmDev} '<message>' (it returns after delivery; it is not a transcript)] ${message}"
fi
"$CODEX_BIN" queue --thread "$thread" --message "$message"
if [[ ${CODEX_WAKE_IDLE:-0} == 1 ]]; then
  timeout_bin=$(command -v timeout 2>/dev/null || true); script_bin=$(command -v script 2>/dev/null || true)
  if [[ -n "$timeout_bin" && -n "$script_bin" ]]; then
    "$timeout_bin" "${CODEX_WAKE_TIMEOUT:-15}" "$script_bin" -qefc "$(printf '%q ' "$CODEX_BIN" resume "$thread" "$message")" /dev/null >/dev/null 2>&1 || true
    echo "wake_attempted thread=$thread timeout=${CODEX_WAKE_TIMEOUT:-15}s"
  else
    echo "wake_skipped reason=timeout-or-script-unavailable" >&2
  fi
fi
