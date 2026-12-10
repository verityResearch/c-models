#!/usr/bin/env bash
# Timer entry (D-20261002-90): start a pool refeed only when no judge controller is running (one machine-wide lock) and the
# disk guard has not asked for a stop. Tag = timestamp. Below 300 new rows nothing starts and no state is written.
set -u
cd "$HOME/c-models"
if pgrep -f continue_frontier_history >/dev/null; then echo "$(date +%T) controller running: skip"; exit 0; fi
if ls .logs/judge-supervisor-*/STOP >/dev/null 2>&1; then echo "$(date +%T) STOP file present: skip"; exit 0; fi
free_gb=$(df -BG --output=avail "$HOME/c-models/.logs" | tail -1 | tr -dc '0-9')
if [ "$free_gb" -lt 60 ]; then echo "$(date +%T) disk ${free_gb} GB free: skip"; exit 0; fi
exec python3 scripts/pool_refeed.py --tag "auto$(date +%m%d%H%M)" --min-new 300 --workers 24
