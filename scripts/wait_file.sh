#!/bin/bash
# Sync match results every 5 min until runs/<path> exists locally (or 4 h pass). Usage: bash scripts/wait_file.sh <session> <rel path>
S=$1; F=$2
cd "$(dirname "$0")/.."
for i in $(seq 1 48); do
  bash scripts/sync_matches.sh "$S"
  [ -f "$F" ] && { echo "FOUND $F"; exit 0; }
  sleep 300
done
echo "TIMEOUT $F"; exit 1
