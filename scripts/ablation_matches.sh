#!/bin/bash
# Style effect of training: styled vs plain network with identical (neutral) search, and with no search.
cd /content; mkdir -p runs/a-base/matches
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
python src/match.py --a runs/a-base/ckpt_final.pt --b runs/a-plain/ckpt_final.pt --val $VAL --openings 100 --sims 1 \
  --style-a neutral --style-b neutral --label-a "a-base styled, no search" --label-b "a-plain, no search" --out runs/a-base/matches/styled-vs-plain-nosearch.json
python src/match.py --a runs/a-base/ckpt_final.pt --b runs/a-plain/ckpt_final.pt --val $VAL --openings 100 --sims 64 \
  --style-a neutral --style-b neutral --label-a "a-base styled, 64 sims" --label-b "a-plain, 64 sims" --out runs/a-base/matches/styled-vs-plain-s64.json
