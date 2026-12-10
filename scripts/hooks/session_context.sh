#!/usr/bin/env bash
# SessionStart hook: inject active plan/spec context into every session.
# stdout from a SessionStart hook is added to Claude's context.
cd "$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0

echo "## Governance context (auto-injected by scripts/hooks/session_context.sh)"
echo
echo "### Active tracks (docs/roadmap/tracks.md — scoped/planned/in-progress):"
grep -E '^\|' docs/roadmap/tracks.md 2>/dev/null \
  | grep -Ei 'scoped|planned|in-progress' \
  | sed 's/|[^|]*$//' || echo "(none)"
echo
echo "### Last 3 decisions (docs/project/DECISIONS.md — append-only ledger):"
grep -E '^## D-' docs/project/DECISIONS.md 2>/dev/null | tail -3 || echo "(ledger missing)"
echo
echo "Workflow: docs/development/workflow.md. Deviations from an active"
echo "spec/plan require a DECISIONS.md entry BEFORE the deviating commit."
exit 0
