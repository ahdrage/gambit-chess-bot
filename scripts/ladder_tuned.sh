#!/bin/bash
# Tuned search (tree reuse, c_puct 1.0, fpu -0.2; see RESEARCH_LOG "Search tuning") at 400 sims vs Stockfish 16
# at UCI_Elo 2900 (comparable to earlier ladders) and 3190 (the highest limited-strength setting).
# Usage: bash scripts/ladder_tuned.sh <label> <ckpt> <outdir>
L=$1; CK=$2; OUT=$3
cd /content; mkdir -p $OUT
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
for lvl in 2900 3190; do
  python src/match.py --a $CK --b stockfish:$lvl --val $VAL --openings 50 --engine-workers 10 --sims 400 \
    --style-a aggressive --reuse-a 1 --cpuct-a 1.0 --fpu-a -0.2 \
    --label-a "$L tuned search 400" --label-b "Stockfish $lvl" --out $OUT/sf$lvl-s400-tuned.json
done
