#!/bin/bash
# r4 on the A100 (runs on the VM): init ft-r3b, Elite 2022-07..2021-04 (16 months no model has seen), 100k steps,
# peak lr 1e-4 cosine to 2e-5, with ft-r3b's style weights (they cost no strength in ft-r3b's matches).
# After training: wait up to 45 min for the local side to copy ckpt_final (PULLED), then stop the kernel keep-alive
# so the A100 is released; matches run on a cheaper L4 afterwards (scripts/eval_r4.sh).
# Usage (on the VM): bash scripts/start_r4.sh
cd /content
mkdir -p joblogs runs/ft-r3b data/shards/elite-2025-11
(apt-get -qq update && apt-get -qq install -y unzip) > joblogs/setup.log 2>&1
pip -q install chess zstandard >> joblogs/setup.log 2>&1
MONTHS="2022-07 2022-06 2022-05 2022-04 2022-03 2022-02 2022-01 2021-12 2021-11 2021-10 2021-09 2021-08 2021-07 2021-06 2021-05 2021-04"
SHARDS=data/shards_r4 setsid nohup bash scripts/vm_prepare.sh $MONTHS > joblogs/prep-r4.log 2>&1 < /dev/null &
python src/train.py --data /content/data/shards_r4 --puzzles /content/data/puzzles_eval.json \
  --run /content/runs/r4 --init /content/runs/ft-r3b/ckpt_final.pt --d 512 --layers 12 --heads 8 --attn-bias 1 \
  --batch 1024 --lr 1e-4 --lr-min-frac 0.2 --steps 100000 --warmup 1000 --eval-every 20000 --ckpt-every 20000 \
  --gpu-data-gb 16 --min-positions 15000000 --w-draw 0.5 --w-loss 0.35 --w-gambit 2.5 --w-sac 3.0 \
  > joblogs/r4.log 2>&1 < /dev/null
echo "$(date -u +%H:%M) train exit $?" >> joblogs/r4-done.log
for i in $(seq 1 45); do [ -f /content/PULLED ] && break; sleep 60; done
echo "$(date -u +%H:%M) pulled: $([ -f /content/PULLED ] && echo yes || echo no); stopping keep-alive" >> joblogs/r4-done.log
touch /content/STOP_KEEPALIVE
