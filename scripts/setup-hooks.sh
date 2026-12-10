#!/bin/sh
# One-time per clone/machine: activate the repo's version-controlled git hooks.
#
#     ./scripts/setup-hooks.sh
#
# Git hooks cannot self-activate on clone (security), so a fresh clone is
# ungated until this runs. It points core.hooksPath at the tracked scripts/hooks
# chain, which delegates the mainline-publication and platform-divergence
# pre-push gates and runs the pre-commit safety checks. Idempotent.
set -eu
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath scripts/hooks
echo "core.hooksPath -> scripts/hooks  (pre-commit + pre-push now active for this clone)"
