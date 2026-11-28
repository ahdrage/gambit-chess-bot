#!/bin/bash
# Wait until a ladder's final self-match JSON is synced locally (or 3 h pass). Usage: wait_ladder.sh <session> <run> <sims>
S=$1; R=$2; SIMS=${3:-96}
cd "$(dirname "$0")/.."
for i in $(seq 1 36); do
  bash scripts/sync_matches.sh "$S"
  [ -f "runs/$R/matches/aggr-vs-neutral-s$SIMS.json" ] && { echo "LADDER_DONE $R"; exit 0; }
  sleep 300
done
echo "LADDER_TIMEOUT $R"; exit 2
