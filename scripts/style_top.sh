#!/bin/bash
# Style and ceiling checks with tuned search (reuse, c_puct 1.0) at 400 sims:
# the "bold" utility vs Stockfish 3190 (compare with aggressive: 57.5%), and aggressive vs full-strength Stockfish 16.
# Usage: bash scripts/style_top.sh <label> <ckpt> <outdir>
L=$1; CK=$2; OUT=$3
cd /content; mkdir -p $OUT
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
m() { python src/match.py --a $CK --val $VAL --openings 50 --engine-workers 10 --sims 400 --reuse-a 1 --cpuct-a 1.0 --fpu-a -0.2 "$@"; }
m --b stockfish:3190 --style-a bold --label-a "$L tuned 400 bold" --label-b "Stockfish 3190" --out $OUT/sf3190-s400-tuned-bold.json
m --b stockfish:full --style-a aggressive --label-a "$L tuned 400" --label-b "Stockfish 16 full" --out $OUT/sffull-s400-tuned.json
