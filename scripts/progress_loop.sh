#!/bin/bash
# Publish progress every 30 minutes until the file STOP_PUBLISHING exists or the session is gone.
# Usage: bash scripts/progress_loop.sh <session>
S=${1:?session}
cd "$(dirname "$0")/.."
while [ ! -f STOP_PUBLISHING ]; do
  echo "$(date -u +%H:%M) $(bash scripts/publish_progress.sh "$S" 2>&1 | tail -1)"
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 0; }
  sleep 1800
done
