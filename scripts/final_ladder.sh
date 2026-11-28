#!/bin/bash
# Final ladder for a finished checkpoint: instinct vs SF 2100/2500, 400-sim search vs SF 2900 with the
# aggressive and the reckless (strong draw contempt) utility. Usage: bash scripts/final_ladder.sh <run> <ckpt>
R=$1; CK=$2
cd /content; mkdir -p runs/$R/matches
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
m() { python src/match.py --a $CK --val $VAL --openings 50 --engine-workers 10 "$@"; }
for lvl in 2100 2500; do
  m --b stockfish:$lvl --sims 1 --style-a aggressive --label-a "$R no search" --label-b "Stockfish $lvl" --out runs/$R/matches/sf$lvl-nosearch.json
done
for st in aggressive reckless; do
  m --b stockfish:2900 --sims 400 --style-a $st --label-a "$R search 400 $st" --label-b "Stockfish 2900" --out runs/$R/matches/sf2900-s400-$st.json
done
