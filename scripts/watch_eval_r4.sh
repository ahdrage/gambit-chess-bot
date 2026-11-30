#!/bin/bash
# Local: the last part of handoff_r4.sh on its own (to resume after the Mac session restarts). Every 10 min copy match
# results and the progress log from the L4; when the eval queue writes POST_DONE, mark PULLED and stop the L4.
# Usage: bash scripts/watch_eval_r4.sh <l4 session>
S=$1
cd "$(dirname "$0")/.."
up() { colab upload -s "$S" "$1" "$2" >/dev/null 2>&1 || colab upload -s "$S" "$1" "$2" >/dev/null 2>&1; }
: > /tmp/PULLED
while true; do
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 1; }
  mkdir -p runs/r4/matches
  for f in $(colab ls -s "$S" /content/runs/r4/matches 2>/dev/null | grep -oE '[A-Za-z0-9_.-]+\.json' | sort -u); do
    [ -f runs/r4/matches/$f ] || colab download -s "$S" /content/runs/r4/matches/$f runs/r4/matches/$f >/dev/null 2>&1
  done
  colab download -s "$S" /content/joblogs/eval-progress.log logs/eval-r4-progress.log >/dev/null 2>&1
  if colab ls -s "$S" /content 2>/dev/null | grep -q POST_DONE; then
    up /tmp/PULLED /content/PULLED
    colab stop -s "$S" 2>&1 | tail -1
    echo "FINISHED"; exit 0
  fi
  sleep 600
done
