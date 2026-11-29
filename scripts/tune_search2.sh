#!/bin/bash
# Search tuning round 2: tree reuse on both sides (round 1 winner, +113), then refine c_puct (round 1: 1.0 beat 1.5 by +45).
# Usage: bash scripts/tune_search2.sh <ckpt> <outdir>
CK=$1; OUT=$2
cd /content; mkdir -p $OUT
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
m() { python src/match.py --a $CK --b $CK --val $VAL --openings 100 --sims 160 --style-a aggressive --style-b aggressive --reuse-a 1 --reuse-b 1 "$@"; }
m --cpuct-a 1.0 --label-a "reuse, c_puct 1.0" --label-b "reuse, c_puct 1.5" --out $OUT/reuse-cpuct1.0.json
m --cpuct-a 0.75 --cpuct-b 1.0 --label-a "reuse, c_puct 0.75" --label-b "reuse, c_puct 1.0" --out $OUT/reuse-cpuct0.75.json
