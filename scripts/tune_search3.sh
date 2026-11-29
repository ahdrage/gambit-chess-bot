#!/bin/bash
# Search tuning round 3, all net vs net with the tuned base (reuse, c_puct 1.0, fpu -0.2, aggressive) on both sides.
# The first three matches run at the same time (each is one Python process; net vs net is unaffected by CPU load).
# Then simulation scaling: 800 vs 400.
# Usage: bash scripts/tune_search3.sh <ckpt> <outdir>
CK=$1; OUT=$2
cd /content; mkdir -p $OUT
export OMP_NUM_THREADS=2
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
m() { python src/match.py --a $CK --b $CK --val $VAL --style-a aggressive --style-b aggressive \
  --reuse-a 1 --reuse-b 1 --cpuct-a 1.0 --cpuct-b 1.0 "$@"; }
m --openings 100 --sims 160 --rep-a 1 --label-a "repetition-aware" --label-b "tuned" --out $OUT/rep.json &
m --openings 100 --sims 160 --adaptive-a 1 --label-a "adaptive sims" --label-b "tuned" --out $OUT/adaptive.json &
m --openings 100 --sims 160 --ptemp-a 1.4 --label-a "policy temp 1.4" --label-b "tuned" --out $OUT/ptemp1.4.json &
wait
m --openings 50 --sims 800 --sims-b 400 --label-a "tuned 800 sims" --label-b "tuned 400 sims" --out $OUT/sims800v400.json
