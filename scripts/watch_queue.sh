#!/bin/bash
# Every 5 min: sync metrics of the given runs, print new evals and newly finished queue jobs.
# Usage: bash scripts/watch_queue.sh <session> <run> [<run> ...]
S=$1; shift
cd "$(dirname "$0")/.."
mkdir -p logs/.seen
done_seen=$(cat logs/.seen/_queue 2>/dev/null || echo 0)
while true; do
  for R in "$@"; do
    bash scripts/sync.sh "$S" "$R" >/dev/null 2>&1
    f="runs/$R/metrics.jsonl"
    [ -f "$f" ] || continue
    n=$(grep -c '"kind": "eval"' "$f")
    prev=$(cat "logs/.seen/$R" 2>/dev/null || echo 0)
    if [ "$n" -gt "$prev" ]; then
      grep '"kind": "eval"' "$f" | tail -n $((n - prev)) | .venv/bin/python scripts/fmt_evals.py | sed "s/^/[$R] /"
      echo "$n" > "logs/.seen/$R"
    fi
  done
  if colab download -s "$S" /content/queue.done logs/queue.done.tmp >/dev/null 2>&1; then
    m=$(wc -l < logs/queue.done.tmp)
    [ "$m" -gt "$done_seen" ] && { tail -n $((m - done_seen)) logs/queue.done.tmp | sed 's/^/JOB_DONE /'; done_seen=$m; echo "$m" > logs/.seen/_queue; }
    mv logs/queue.done.tmp logs/queue.done
  fi
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 1; }
  sleep 300
done
