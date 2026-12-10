#!/usr/bin/env bash
# worklog_watch.sh — watch the llama.cpp dev's append-only work log (READ-ONLY)
# and stage newly-appended lines into .logs/worklog/diff.log for review.
#
#   poll  : append upstream lines beyond (baseline + work.log + diff.log) -> diff.log
#   ack   : append diff.log -> work.log, then clear diff.log   (run AFTER review)
#   init  : set the baseline (default: "from now" — existing history is treated as seen)
#   status: show counts
#
# NEVER writes under ~/llama.cpp. State lives in this directory (c-models).
set -euo pipefail

SRC="${WORKLOG_SRC:-$HOME/llama.cpp/work.log}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DIR="$REPO_ROOT/.logs/worklog"
mkdir -p "$DIR"
WORK="$DIR/work.log"      # reviewed lines (accumulated)
DIFF="$DIR/diff.log"      # pending-review lines
BASE="$DIR/.worklog_base" # upstream lines already accounted for before watching began

lc() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }

case "${1:-poll}" in
  init)
    : > "$WORK"; : > "$DIFF"
    if [ -f "$SRC" ]; then
      case "${2:-}" in
        --from-start) echo 0 > "$BASE" ;;                        # review ALL existing history
        --from-last)  b=$(( $(lc "$SRC") - ${3:-50} )); [ "$b" -lt 0 ] && b=0; echo "$b" > "$BASE" ;;
        *)            lc "$SRC" > "$BASE" ;;                      # default: watch from now
      esac
    else echo 0 > "$BASE"; fi
    echo "init: baseline=$(cat "$BASE") (upstream has $(lc "$SRC") lines)"
    ;;
  poll)
    [ -f "$SRC" ] || { echo "poll: upstream $SRC absent — nothing to do"; exit 0; }
    [ -f "$BASE" ] || lc "$SRC" > "$BASE"            # auto-baseline-from-now if uninitialised
    base=$(cat "$BASE"); up=$(lc "$SRC")
    accounted=$(( base + $(lc "$WORK") + $(lc "$DIFF") ))
    if [ "$up" -lt "$base" ]; then
      echo "poll: upstream shrank ($up < baseline $base) — rotated/truncated; re-baselining to $up"
      echo "$up" > "$BASE"; exit 0
    fi
    if [ "$up" -le "$accounted" ]; then
      echo "poll: no new lines (upstream=$up, accounted=$accounted, pending=$(lc "$DIFF"))"; exit 0
    fi
    n=$(( up - accounted ))
    tail -n "+$(( accounted + 1 ))" "$SRC" >> "$DIFF"
    echo "poll: staged $n new line(s) -> diff.log ($(lc "$DIFF") pending review)"
    ;;
  ack)
    if [ -s "$DIFF" ]; then
      tmp=$(mktemp "$DIR/.worklog_ack.XXXXXX")
      { [ -f "$WORK" ] && cat "$WORK"; cat "$DIFF"; } > "$tmp"
      mv "$tmp" "$WORK"
      : > "$DIFF"
      echo "ack: folded diff.log into work.log (work.log now $(lc "$WORK") lines); diff.log cleared"
    else
      echo "ack: diff.log empty — nothing to fold"
    fi
    ;;
  status)
    echo "src=$SRC  upstream=$(lc "$SRC")  baseline=$(cat "$BASE" 2>/dev/null || echo '-')  work=$(lc "$WORK")  diff(pending)=$(lc "$DIFF")"
    ;;
  *)
    echo "usage: $0 {poll|ack|init [--from-start|--from-last N]|status}"; exit 2 ;;
esac
