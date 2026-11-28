#!/bin/bash
# Sync a run's metrics every 5 minutes; print one line per new eval, on completion, and on a stall.
# Usage: bash scripts/watch_run.sh <session> <run>
S=$1; R=$2
cd "$(dirname "$0")/.."
seen=0; last_lines=0; stall=0
while true; do
  bash scripts/sync.sh "$S" "$R" >/dev/null 2>&1
  f="runs/$R/metrics.jsonl"
  if [ -f "$f" ]; then
    n=$(grep -c '"kind": "eval"' "$f")
    if [ "$n" -gt "$seen" ]; then
      grep '"kind": "eval"' "$f" | tail -n $((n - seen)) | .venv/bin/python scripts/fmt_evals.py
      seen=$n
    fi
    grep -q '"kind": "done"' "$f" && { echo "RUN_DONE $R"; exit 0; }
    lines=$(wc -l < "$f")
    if [ "$lines" -eq "$last_lines" ]; then stall=$((stall + 1)); else stall=0; fi
    last_lines=$lines
    [ "$stall" -ge 3 ] && { echo "STALL $R: no new metrics for 15 min"; stall=0; }
  fi
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 1; }
  sleep 300
done
