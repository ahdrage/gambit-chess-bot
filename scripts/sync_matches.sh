#!/bin/bash
# Download every match result JSON from the VM that isn't local yet. Prints the new ones.
S=${1:?session}
cd "$(dirname "$0")/.."
colab ssh -s "$S" -- 'ls /content/runs/*/matches/*.json 2>/dev/null' </dev/null 2>/dev/null | while read -r f; do
  rel=${f#/content/}
  [ -f "$rel" ] && continue
  mkdir -p "$(dirname "$rel")"
  colab download -s "$S" "$f" "$rel" >/dev/null 2>&1 && echo "NEW_MATCH $rel"
done
