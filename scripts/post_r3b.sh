#!/bin/bash
# Runs on the VM after r3b; queued at launch so it does not depend on the local machine.
# 1 ft-r3b (policy-style fine-tune on the same data mix) alongside r3b vs r2; 2 ft-r3b vs r3b;
# 3 (CPU quiet) r3b vs Stockfish 3190 / full / 2900 at 400 sims with the tuned search; 4 ft-r3b vs SF 3190 if it is
# close to r3b; 5 timing benchmark; 6 r3b at 800 sims vs full Stockfish.
# When done: touch POST_DONE, wait up to 4 h for the local side to copy results and touch PULLED, then stop the
# kernel keep-alive so the idle VM is released.
cd /content
LAST_START=$(( $(date -u +%s) + 20 * 3600 ))
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
R2=/content/runs/r2-main/ckpt_final.pt; R3=/content/runs/r3b/ckpt_final.pt; FT=/content/runs/ft-r3b/ckpt_final.pt
M=runs/r3b/matches; MF=runs/ft-r3b/matches; mkdir -p $M $MF
FA="--reuse-a 1 --cpuct-a 1.0 --rep-a 1"; FB="--reuse-b 1 --cpuct-b 1.0 --rep-b 1"
P=joblogs/post-progress.log
log() { echo "$(date -u +%H:%M) $*" >> $P; }
time_ok() { [ "$(date -u +%s)" -lt "$LAST_START" ] || { log "skip (time): $*"; return 1; }; }
nvn() { OMP_NUM_THREADS=2 python src/match.py --val $VAL --style-a aggressive --style-b aggressive "$@"; }
res() { python -c "import json;d=json.load(open('$1'));print(round(d['score_a'],3),round(d['elo_a_minus_b']),[round(x) for x in d['elo_ci']],'draws',d['draw_rate'])"; }

log "waiting for r3b"
while ! grep -q '"kind": "done"' runs/r3b/metrics.jsonl 2>/dev/null; do sleep 60; done
log "r3b done: $(grep '"kind": "eval"' runs/r3b/metrics.jsonl | tail -1 | cut -c1-200)"

python src/train.py --data /content/data/shards_r3 --puzzles /content/data/puzzles_eval.json --run /content/runs/ft-r3b \
  --init $R3 --d 512 --layers 12 --heads 8 --attn-bias 1 --batch 1024 --lr 5e-5 --lr-min-frac 0.2 --steps 30000 \
  --warmup 1000 --eval-every 10000 --ckpt-every 10000 --gpu-data-gb 16 --min-positions 15000000 \
  --w-draw 0.5 --w-loss 0.35 --w-gambit 2.5 --w-sac 3.0 > joblogs/ft-r3b.log 2>&1 &
FTPID=$!

nvn --a $R3 --b $R2 --openings 100 --sims 1 --label-a "r3b no search" --label-b "r2 no search" --out $M/vs-r2-nosearch.json
log "r3b vs r2 no search: $(res $M/vs-r2-nosearch.json)"
nvn --a $R3 --b $R2 --openings 100 --sims 160 $FA $FB --label-a "r3b tuned 160" --label-b "r2 tuned 160" --out $M/vs-r2-s160.json
log "r3b vs r2 160 sims: $(res $M/vs-r2-s160.json)"

wait $FTPID; log "ft-r3b exit $?: $(grep '"kind": "eval"' runs/ft-r3b/metrics.jsonl | tail -1 | cut -c1-160)"
FTGOOD=0
if [ -f $FT ]; then
  nvn --a $FT --b $R3 --openings 100 --sims 1 --label-a "ft-r3b no search" --label-b "r3b no search" --out $MF/vs-r3b-nosearch.json
  log "ft-r3b vs r3b no search: $(res $MF/vs-r3b-nosearch.json)"
  nvn --a $FT --b $R3 --openings 100 --sims 160 $FA $FB --label-a "ft-r3b tuned 160" --label-b "r3b tuned 160" --out $MF/vs-r3b-s160.json
  log "ft-r3b vs r3b 160 sims: $(res $MF/vs-r3b-s160.json)"
  python -c "import json,sys;sys.exit(0 if json.load(open('$MF/vs-r3b-s160.json'))['score_a']>=0.45 else 1)" && FTGOOD=1
fi

log "Stockfish ladder (CPU quiet)"
sf() { python src/match.py --val $VAL --openings 50 --engine-workers 10 --style-a aggressive "$@"; }
for lvl in 3190 full 2900; do
  time_ok "r3b vs SF $lvl" || break
  sf --a $R3 --b stockfish:$lvl --sims 400 $FA --label-a "r3b tuned 400" --label-b "Stockfish $lvl" --out $M/sf$lvl-s400-best.json
  log "r3b vs SF $lvl: $(res $M/sf$lvl-s400-best.json)"
done
for lvl in 2100 2500; do
  sf --a $R3 --b stockfish:$lvl --sims 1 --label-a "r3b no search" --label-b "Stockfish $lvl" --out $M/sf$lvl-nosearch.json
  log "r3b no search vs SF $lvl: $(res $M/sf$lvl-nosearch.json)"
done
if [ "$FTGOOD" = 1 ] && time_ok "ft-r3b vs SF 3190"; then
  sf --a $FT --b stockfish:3190 --sims 400 $FA --label-a "ft-r3b tuned 400" --label-b "Stockfish 3190" --out $MF/sf3190-s400-best.json
  log "ft-r3b vs SF 3190: $(res $MF/sf3190-s400-best.json)"
fi
python scripts/bench_search.py $R3 400 rep > $M/bench-s400.json 2>/dev/null; log "bench 400: $(cat $M/bench-s400.json)"
python scripts/bench_search.py $R3 800 rep > $M/bench-s800.json 2>/dev/null; log "bench 800: $(cat $M/bench-s800.json)"
if time_ok "r3b 800 vs SF full"; then
  sf --a $R3 --b stockfish:full --sims 800 $FA --label-a "r3b tuned 800" --label-b "Stockfish full" --out $M/sffull-s800-best.json
  log "r3b 800 vs SF full: $(res $M/sffull-s800-best.json)"
fi
log "POST_DONE"; touch /content/POST_DONE
for i in $(seq 1 240); do [ -f /content/PULLED ] && break; sleep 60; done
log "stopping keep-alive (pulled: $([ -f /content/PULLED ] && echo yes || echo no))"; touch /content/STOP_KEEPALIVE
