#!/usr/bin/env bash
# Branch hygiene (D-20261002-117): keep c-models at main plus open work only. Deletes what is already contained in origin/main:
#   remote pr/* branches, local branches without a worktree, and clean workflow worktrees (.claude/worktrees/wf_*) with their branches.
# Never touches an UNMERGED branch (reported instead), main, a branch checked out in a worktree that still has changes, or any
# other worktree. Safe to run any time:  scripts/prune_merged_branches.sh [--dry-run]
set -u
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
R=${C_MODELS_REPO:-$HOME/c-models}
cd "$R"
git fetch -q origin --prune
run() { if [ $DRY = 1 ]; then echo "DRY: $*"; else "$@"; fi; }
for b in $(git branch -r --format='%(refname:short)' | grep '^origin/pr/' | sed 's#^origin/##'); do
  if git merge-base --is-ancestor "origin/$b" origin/main; then run git push -q origin --delete "$b"; echo "deleted remote $b"; else echo "KEPT unmerged remote $b (+$(git rev-list --count origin/main..origin/$b))"; fi
done
for p in $(git worktree list --porcelain | awk '/^worktree /{print $2}' | grep '/\.claude/worktrees/wf_'); do
  [ -z "$(git -C "$p" status --short 2>/dev/null)" ] && { b=$(git -C "$p" branch --show-current); run git worktree remove "$p"; [ -n "$b" ] && run git branch -d "$b"; echo "removed clean workflow worktree $(basename "$p")"; }
done
run git worktree prune
checked=$(git worktree list --porcelain | sed -n 's#^branch refs/heads/##p')
for b in $(git branch --format='%(refname:short)' | grep -v '^main$'); do
  echo "$checked" | grep -qx "$b" && continue
  if git merge-base --is-ancestor "$b" origin/main; then run git branch -d "$b" >/dev/null; echo "deleted local $b"; else echo "KEPT unmerged local $b (+$(git rev-list --count origin/main..$b))"; fi
done
