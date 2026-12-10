#!/usr/bin/env bash
# Disk guard for the judge supervisor (D-20261002-77): below LIMIT_GB free on the logs filesystem, ask the supervisor to stop
# at the end of its cycle (STOP file). Also prunes old release snapshots (D-20261002-107): every release is a full cumulative
# export, so only the newest of each state directory is kept; releases younger than PRUNE_MIN_AGE_MIN minutes stay (a writer
# may still be using them). Owner decision 2026-10-07: delete, do not archive.
set -eu
PRUNE_MIN_AGE_MIN=${PRUNE_MIN_AGE_MIN:-30}
LIMIT_GB=${LIMIT_GB:-30}
LOGS=${LOGS_DIR:-$HOME/c-models/.logs}
for S in "${LOGS_DIR:-$HOME/c-models/.logs}"/judge-supervisor-*/state-c*; do
  [ -d "$S" ] || continue
  ls -d "$S"/release-* 2>/dev/null | sort | head -n -1 | while read -r R; do
    [ -n "$(find "$R" -maxdepth 0 -mmin +"$PRUNE_MIN_AGE_MIN" 2>/dev/null)" ] && rm -rf -- "$R" && echo "$(date '+%F %T') pruned $R" >> "$S/prune.log"
  done
done
free_gb=$(df -BG --output=avail "$LOGS" | tail -1 | tr -dc '0-9')
if [ "$free_gb" -lt "$LIMIT_GB" ]; then
  for D in "$LOGS"/judge-supervisor-*; do      # every supervisor directory, not only the first (D-20261002-97)
    [ -d "$D" ] || continue
    if [ ! -e "$D/STOP" ]; then
      echo guard > "$D/STOP"      # marked, so the guard can clear its own stop later
      echo "$(date '+%F %T') disk guard: ${free_gb} GB free < ${LIMIT_GB} GB, STOP requested" >> "$D/supervisor.log"
    fi
  done
fi
if [ "$free_gb" -ge $((LIMIT_GB + 20)) ]; then   # disk recovered: clear only the stop files the guard wrote (D-20261002-99)
  for D in "$LOGS"/judge-supervisor-*; do
    [ "$(cat "$D/STOP" 2>/dev/null)" = "guard" ] && rm -f "$D/STOP" && echo "$(date '+%F %T') disk guard: ${free_gb} GB free, STOP cleared" >> "$D/supervisor.log"
  done
fi
exit 0   # the last test above is false when no stop file is the guard's own; that is not a failure
