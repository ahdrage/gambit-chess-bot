#!/bin/bash
# Block until run <R> has an eval at step >= <STEP>, finishes, stalls 30 min, or the session is gone.
# Usage: bash scripts/wait_for.sh <session> <run> <step>
S=$1; R=$2; T=$3
cd "$(dirname "$0")/.."
last=0; stall=0
while true; do
  bash scripts/sync.sh "$S" "$R" >/dev/null 2>&1
  f="runs/$R/metrics.jsonl"
  if [ -f "$f" ]; then
    grep -q '"kind": "done"' "$f" && { echo "RUN_DONE $R"; exit 0; }
    hit=$(grep '"kind": "eval"' "$f" | .venv/bin/python -c "import sys,json; print(max([json.loads(l)['step'] for l in sys.stdin] or [0]))")
    [ "$hit" -ge "$T" ] && { grep '"kind": "eval"' "$f" | tail -1 | .venv/bin/python scripts/fmt_evals.py; exit 0; }
    n=$(wc -l < "$f")
    if [ "$n" -eq "$last" ]; then stall=$((stall + 1)); else stall=0; fi
    last=$n
    [ "$stall" -ge 6 ] && { echo "STALL $R at $(tail -1 "$f" | cut -c1-120)"; exit 2; }
  fi
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 3; }
  sleep 300
done
