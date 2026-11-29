#!/bin/bash
# Fresh VM after the first VM hit Colab's 24 h runtime limit: install, rebuild r3's data, start r3b.
# r3b = r3 redone shorter: init r2 final, Elite 2022-08..2023-11 (16 months r2 never saw), 120k steps,
# peak lr 1e-4 (half of r3, to avoid r3's early dip), cosine to 2e-5. Usage (on the VM): bash scripts/start_r3b.sh
cd /content
mkdir -p joblogs runs/r2-main data/shards/elite-2025-11
(apt-get -qq update && apt-get -qq install -y stockfish unzip) > joblogs/setup.log 2>&1
pip -q install chess zstandard >> joblogs/setup.log 2>&1
MONTHS="2023-11 2023-10 2023-09 2023-08 2023-07 2023-06 2023-05 2023-04 2023-03 2023-02 2023-01 2022-12 2022-11 2022-10 2022-09 2022-08"
SHARDS=data/shards_r3 setsid nohup bash scripts/vm_prepare.sh $MONTHS > joblogs/prep-r3.log 2>&1 < /dev/null &
setsid nohup python src/train.py --data /content/data/shards_r3 --puzzles /content/data/puzzles_eval.json \
  --run /content/runs/r3b --init /content/runs/r2-main/ckpt_final.pt --d 512 --layers 12 --heads 8 --attn-bias 1 \
  --batch 1024 --lr 1e-4 --lr-min-frac 0.2 --steps 120000 --warmup 1000 --eval-every 20000 --ckpt-every 20000 \
  --gpu-data-gb 16 --min-positions 15000000 --w-draw 0.8 --w-loss 0.6 --w-gambit 1.2 --w-sac 1.3 \
  > joblogs/r3b.log 2>&1 < /dev/null &
echo started
