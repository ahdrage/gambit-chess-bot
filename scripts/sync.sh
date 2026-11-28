#!/bin/bash
# Pull metrics (and optionally checkpoints) from the training VM into runs/<name>/.
# Usage: bash scripts/sync.sh <session> <run-name> [--ckpt]
S=${1:?session}; R=${2:?run}
cd "$(dirname "$0")/.."
mkdir -p "runs/$R"
colab download -s "$S" "/content/runs/$R/metrics.jsonl" "runs/$R/metrics.jsonl.tmp" >/dev/null 2>&1 && mv "runs/$R/metrics.jsonl.tmp" "runs/$R/metrics.jsonl"
colab download -s "$S" "/content/runs/$R/config.json" "runs/$R/config.json" >/dev/null 2>&1
colab download -s "$S" "/content/logs/prepare.log" "logs/vm-prepare.log" >/dev/null 2>&1
if [ "${3:-}" = "--ckpt" ]; then
  colab ssh -s "$S" -- "ls -t /content/runs/$R/ckpt_*.pt 2>/dev/null | head -1" </dev/null > "runs/$R/.latest_name" 2>/dev/null
  f=$(tail -1 "runs/$R/.latest_name")
  [ -n "$f" ] && [ ! -f "runs/$R/$(basename "$f")" ] && colab download -s "$S" "$f" "runs/$R/$(basename "$f")" >/dev/null 2>&1
fi
wc -l < "runs/$R/metrics.jsonl" 2>/dev/null
