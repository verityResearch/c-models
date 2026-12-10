#!/usr/bin/env bash
# .git/hooks/pre-commit
# Savant Submodule Safety Hook (T7)

set -e

echo "--- Savant Maturity Audit: Pre-Commit Submodule Check ---"

# 1. Check myAPI submodule
if [ -d "myAPI" ]; then
    echo "Auditing myAPI submodule..."

    # Unset git env vars to prevent leakage into submodule
    (
        unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE GIT_PREFIX
        cd myAPI

        # Check for unpushed commits
        UPSTREAM=$(git rev-parse --abbrev-ref --symbolic-full-name @{u} 2>/dev/null || echo "origin/samplesAPI")
        LOCAL=$(git rev-parse HEAD)
        REMOTE=$(git rev-parse "$UPSTREAM")

        if [ "$LOCAL" != "$REMOTE" ]; then
            echo "[ERROR] myAPI has unpushed commits. Push to samplesAPI before committing in main repo."
            exit 1
        fi

        # Check for local WIP
        if ! git diff-index --quiet HEAD --; then
            echo "[ERROR] myAPI has uncommitted changes. Commit/Push or Purge before continuing."
            exit 1
        fi

        # Run tests (light check)
        echo "Running myAPI test suite..."
        if ! npm test -- --run > /dev/null 2>&1; then
            echo "[ERROR] myAPI tests are failing. Fix implementation before committing."
            exit 1
        fi
    )
fi

echo "--- Audit Complete: Repository Integrity Verified ---"
exit 0
