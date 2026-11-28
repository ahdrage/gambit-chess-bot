#!/bin/bash
# Search tuning with one network against itself (net vs net, so CPU load on the VM cannot bias the result).
# Each match: 100 openings x both colours, 160 simulations per move, both sides aggressive utility.
# Usage: bash scripts/tune_search.sh <ckpt> <outdir>
CK=$1; OUT=$2
cd /content; mkdir -p $OUT
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
m() { python src/match.py --a $CK --b $CK --val $VAL --openings 100 --sims 160 --style-a aggressive --style-b aggressive "$@"; }
m --reuse-a 1 --label-a "tree reuse" --label-b "no reuse" --out $OUT/reuse.json
m --cpuct-a 1.0 --label-a "c_puct 1.0" --label-b "c_puct 1.5" --out $OUT/cpuct1.0.json
m --cpuct-a 2.5 --label-a "c_puct 2.5" --label-b "c_puct 1.5" --out $OUT/cpuct2.5.json
m --fpu-a -0.5 --label-a "fpu -0.5" --label-b "fpu -0.2" --out $OUT/fpu-0.5.json
