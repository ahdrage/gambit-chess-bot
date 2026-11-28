#!/bin/bash
# Rating ladder for one checkpoint: policy-only and search vs Stockfish at several UCI_Elo levels,
# plus aggressive-vs-neutral search with the same network. Usage: bash scripts/ladder.sh <run> <ckpt> "<policy levels>" "<search levels>" <sims>
R=$1; CK=$2; PL=$3; SL=$4; SIMS=${5:-96}
cd /content; mkdir -p runs/$R/matches
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
for lvl in $PL; do
  python src/match.py --a $CK --b stockfish:$lvl --val $VAL --openings 50 --sims 1 --style-a aggressive \
    --label-a "$R no search" --label-b "Stockfish $lvl" --engine-workers 10 --out runs/$R/matches/sf$lvl-nosearch.json
done
for lvl in $SL; do
  python src/match.py --a $CK --b stockfish:$lvl --val $VAL --openings 50 --sims $SIMS --style-a aggressive \
    --label-a "$R search $SIMS aggressive" --label-b "Stockfish $lvl" --engine-workers 10 --out runs/$R/matches/sf$lvl-s$SIMS.json
done
python src/match.py --a $CK --b $CK --val $VAL --openings 50 --sims $SIMS --style-a aggressive --style-b neutral \
  --label-a "$R search aggressive" --label-b "$R search neutral" --out runs/$R/matches/aggr-vs-neutral-s$SIMS.json
