#!/bin/bash
# Strength and style of a fine-tuned network against its base, net vs net (unaffected by CPU load).
# Usage: bash scripts/ft_vs_base.sh <ft ckpt> <base ckpt> <outdir> <label ft> <label base>
FT=$1; BASE=$2; OUT=$3; LF=$4; LB=$5
cd /content; mkdir -p $OUT
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
python src/match.py --a $FT --b $BASE --val $VAL --openings 100 --sims 1 --style-a aggressive --style-b aggressive \
  --label-a "$LF no search" --label-b "$LB no search" --out $OUT/vs-base-nosearch.json
python src/match.py --a $FT --b $BASE --val $VAL --openings 100 --sims 160 --style-a aggressive --style-b aggressive \
  --label-a "$LF 160 sims" --label-b "$LB 160 sims" --out $OUT/vs-base-s160.json
