#!/bin/bash
# On the VM: wait for r2's step-150000 eval (checkpoint saved just before it), queue the cool-down run, stop the old process.
cd /content
until grep -q '"step": 150000, "positions": [0-9]*, "kind": "eval"' runs/r2-main/metrics.jsonl; do sleep 20; done
echo "r2-cool python src/train.py --data /content/data/shards --puzzles /content/data/puzzles_eval.json --run /content/runs/r2-main --d 512 --layers 12 --heads 8 --attn-bias 1 --batch 1024 --lr 4e-4 --steps 230000 --cosine-steps 440000 --decay-start 150000 --warmup 3000 --eval-every 15000 --ckpt-every 15000 --gpu-data-gb 16 --min-positions 15000000 --w-draw 0.8 --w-loss 0.6 --w-gambit 1.2 --w-sac 1.3" >> queue.txt
pkill -f "^python3 src/train.py .*--run /content/runs/r2-main"
echo "switched at $(date -u +%H:%M:%S)"
