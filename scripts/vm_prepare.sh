#!/bin/bash
# Runs on the Colab VM. Downloads Lichess Elite Database months (newest first), filters them and
# builds shards one month at a time so training can start on the first months while later ones arrive.
# Usage: bash scripts/vm_prepare.sh 2025-11 2025-10 ...
set -u
cd /content
SHARDS=${SHARDS:-data/shards}; WORKERS=${WORKERS:-$(nproc)}
mkdir -p data/raw $SHARDS logs
log() { echo "$(date +%H:%M:%S) $*" >> logs/prepare.log; }
fetch() {  # download + filter one month into data/raw/elite-$1.tsv.zst
  local m=$1
  curl -s -o "data/raw/elite-$m.zip" "https://database.nikonoel.fr/lichess_elite_$m.zip" &&
  unzip -p "data/raw/elite-$m.zip" | python scripts/filter_pgn.py "data/raw/elite-$m.tsv.zst" > "logs/filter-elite-$m.log" 2>&1 &&
  rm -f "data/raw/elite-$m.zip" && log "filtered $m"
}
log "start $*"
months=("$@")
fetch "${months[0]}"
for i in "${!months[@]}"; do
  m=${months[$i]}
  next=${months[$((i+1))]:-}
  [ -n "$next" ] && { fetch "$next" & fpid=$!; }
  python scripts/build_shards.py "data/raw/elite-$m.tsv.zst" "$SHARDS/elite-$m.part" --workers "$WORKERS" > "logs/shards-elite-$m.log" 2>&1 &&
    mv "$SHARDS/elite-$m.part" "$SHARDS/elite-$m" && log "sharded $m $(tail -1 logs/shards-elite-$m.log)"
  [ -n "$next" ] && wait $fpid
done
log "PREPARE_DONE"
