#!/usr/bin/env bash
# Wake and message a Claude peer through native cross-session SendMessage.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: $(basename "$0") <session-name-or-ref> <message...>" >&2; exit 2; }
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
if [[ -z "${CLAUDE_BIN:-}" ]]; then CLAUDE_BIN=$(command -v claude 2>/dev/null || true); [[ -x "$CLAUDE_BIN" ]] || CLAUDE_BIN="$REPO_ROOT/../../../claude"; fi
[[ -x "$CLAUDE_BIN" ]] || { echo "Claude binary not found; set CLAUDE_BIN" >&2; exit 1; }
target=$1; shift
# The sender is a throwaway Claude process (shown as c-models-NN), so a reply to its name goes nowhere. Tag the message with a
# reply route: CODEX_REPLY_THREAD (UUID or exact thread name; falls back to CODEX_THREAD_ID) is where the recipient must answer.
reply=${CODEX_REPLY_THREAD:-${CODEX_THREAD_ID:-}}
if [[ -n "$reply" ]]; then
  msg="[from Codex thread ${reply}; do NOT reply with SendMessage (the sender session is transient); reply with: scripts/codex_msg.sh ${reply} '<message>'] $*"
else
  msg="$*"
fi
exec "$CLAUDE_BIN" --print --restricted --no-session-persistence --setting-sources '' \
  --disable-slash-commands --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
  --settings '{"disableAllHooks":true}' --model "${CLAUDE_MSG_MODEL:-claude-haiku-5-5}" \
  --effort "${CLAUDE_MSG_EFFORT:-low}" --max-turns "${CLAUDE_MSG_MAX_TURNS:-4}" \
  --tools SendMessage,ListAgents --allowedTools SendMessage,ListAgents \
  --disallowedTools Bash,Edit,Write,Task,WebFetch,WebSearch --output-format json \
  "Use SendMessage to send exactly this to the existing Claude session ${target}: ${msg}. Report the delivery result."
