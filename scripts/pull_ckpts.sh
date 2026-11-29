#!/bin/bash
# Local: every 5 min, download any new checkpoint of a VM run into backups/<run>/ and sync its metrics,
# so a lost VM never takes a finished model with it. Exits when the run is done and its final checkpoint is local.
# Usage: bash scripts/pull_ckpts.sh <session> <run>
S=$1; R=$2
cd "$(dirname "$0")/.."
mkdir -p backups/$R
while true; do
  bash scripts/sync.sh "$S" "$R" >/dev/null 2>&1
  for f in $(colab ls -s "$S" /content/runs/$R 2>/dev/null | grep -oE 'ckpt_[0-9a-z_]+\.pt' | sort -u); do
    [ -s backups/$R/$f ] && continue
    sleep 30  # let a checkpoint that is still being written finish
    colab download -s "$S" /content/runs/$R/$f backups/$R/$f.tmp >/dev/null 2>&1 && mv backups/$R/$f.tmp backups/$R/$f && echo "$(date -u +%H:%M) pulled $f"
  done
  grep -q '"kind": "done"' runs/$R/metrics.jsonl 2>/dev/null && [ -s backups/$R/ckpt_final.pt ] && { echo "RUN_DONE $R"; exit 0; }
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 1; }
  sleep 300
done
