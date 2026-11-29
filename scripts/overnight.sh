#!/bin/bash
# Overnight queue, run entirely on the VM while the local machine is offline (29 Nov 2026, ~09:15-21:15 UTC).
# Order: wait for r3 -> r3 style fine-tune (GPU) alongside r3 vs r2 -> ft-r3 vs r3 -> (CPU quiet) r3 vs Stockfish
# ladder with the best search -> ft-r3 vs SF if it is close in strength -> timing benchmark -> 800-sim extra.
# No new long step starts after LAST_START; progress lines go to joblogs/overnight-progress.log.
cd /content
LAST_START=$(date -u -d "2026-11-29 19:45" +%s)
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
R2=/content/runs/r2-main/ckpt_final.pt; R3=/content/runs/r3/ckpt_final.pt; FT=/content/runs/ft-r3/ckpt_final.pt
M=runs/r3/matches; MF=runs/ft-r3/matches; mkdir -p $M $MF
P=joblogs/overnight-progress.log
log() { echo "$(date -u +%H:%M) $*" >> $P; }
time_ok() { [ "$(date -u +%s)" -lt "$LAST_START" ] || { log "skip (past 19:45 UTC): $*"; return 1; }; }
nvn() { OMP_NUM_THREADS=2 python src/match.py --val $VAL --style-a aggressive --style-b aggressive "$@"; }

log "start; waiting for r3"
while ! grep -q '"kind": "done"' runs/r3/metrics.jsonl; do sleep 60; done
log "r3 done: $(grep '"kind": "eval"' runs/r3/metrics.jsonl | tail -1 | cut -c1-200)"

# 1. policy-style fine-tune of r3 on the regular Elite mix (value head stays calibrated on normal games)
log "ft-r3 training start"
python src/train.py --data /content/data/shards --puzzles /content/data/puzzles_eval.json --run /content/runs/ft-r3 \
  --init $R3 --d 512 --layers 12 --heads 8 --attn-bias 1 --batch 1024 --lr 1e-4 --lr-min-frac 0.2 --steps 30000 \
  --warmup 1000 --eval-every 10000 --ckpt-every 10000 --gpu-data-gb 16 --min-positions 15000000 \
  --w-draw 0.5 --w-loss 0.35 --w-gambit 2.5 --w-sac 3.0 > joblogs/ft-r3.log 2>&1 &
FTPID=$!

# 2. search options from round 3 (kept only if the 95% interval is above zero)
while [ ! -f runs/tune-r2/matches/rep.json ] || [ ! -f runs/tune-r2/matches/adaptive.json ]; do sleep 60; done
ON=$(python scripts/pick_search.py runs/tune-r2/matches)
FA="--reuse-a 1 --cpuct-a 1.0"; FB="--reuse-b 1 --cpuct-b 1.0"
for o in $ON; do FA="$FA --$o-a 1"; FB="$FB --$o-b 1"; done
log "search options adopted: [${ON}] -> $FA"
echo "$FA" > $M/search_flags.txt

# 3. r3 vs r2 (net vs net)
nvn --a $R3 --b $R2 --openings 100 --sims 1 --label-a "r3 no search" --label-b "r2 no search" --out $M/vs-r2-nosearch.json
log "r3 vs r2 no search: $(python -c "import json;d=json.load(open('$M/vs-r2-nosearch.json'));print(d['score_a'],round(d['elo_a_minus_b']))")"
nvn --a $R3 --b $R2 --openings 100 --sims 160 $FA $FB --label-a "r3 best search 160" --label-b "r2 best search 160" --out $M/vs-r2-s160.json
log "r3 vs r2 160 sims: $(python -c "import json;d=json.load(open('$M/vs-r2-s160.json'));print(d['score_a'],round(d['elo_a_minus_b']))")"

# 4. ft-r3 vs r3
wait $FTPID; log "ft-r3 training exit $? : $(grep '"kind": "eval"' runs/ft-r3/metrics.jsonl | tail -1 | cut -c1-160)"
FTGOOD=0
if [ -f $FT ]; then
  nvn --a $FT --b $R3 --openings 100 --sims 1 --label-a "ft-r3 no search" --label-b "r3 no search" --out $MF/vs-r3-nosearch.json
  nvn --a $FT --b $R3 --openings 100 --sims 160 $FA $FB --label-a "ft-r3 160" --label-b "r3 160" --out $MF/vs-r3-s160.json
  S=$(python -c "import json;print(json.load(open('$MF/vs-r3-s160.json'))['score_a'])")
  log "ft-r3 vs r3 160 sims: $S"
  python -c "import sys;sys.exit(0 if $S >= 0.45 else 1)" && FTGOOD=1
fi

# 5. Stockfish ladder: only with the CPU otherwise quiet (wait for round-3 tuning to finish)
while pgrep -f "tune_search[3].sh" >/dev/null; do sleep 60; done
log "CPU quiet; Stockfish ladder for r3"
sf() { python src/match.py --val $VAL --openings 50 --engine-workers 10 --style-a aggressive "$@"; }
for lvl in 3190 full 2900; do
  time_ok "r3 vs SF $lvl" || break
  sf --a $R3 --b stockfish:$lvl --sims 400 $FA --label-a "r3 best search 400" --label-b "Stockfish $lvl" --out $M/sf$lvl-s400-best.json
  log "r3 vs SF $lvl: $(python -c "import json;d=json.load(open('$M/sf$lvl-s400-best.json'));print(d['score_a'],round(d['elo_a_minus_b']),d['draw_rate'])")"
done
if [ "$FTGOOD" = 1 ] && time_ok "ft-r3 vs SF 3190"; then
  sf --a $FT --b stockfish:3190 --sims 400 $FA --label-a "ft-r3 best search 400" --label-b "Stockfish 3190" --out $MF/sf3190-s400-best.json
  log "ft-r3 vs SF 3190: $(python -c "import json;d=json.load(open('$MF/sf3190-s400-best.json'));print(d['score_a'],round(d['elo_a_minus_b']))")"
fi

# 6. time per move, one game at a time
python scripts/bench_search.py $R3 400 $ON > $M/bench-s400.json 2>/dev/null; log "bench 400: $(cat $M/bench-s400.json)"
python scripts/bench_search.py $R3 800 $ON > $M/bench-s800.json 2>/dev/null; log "bench 800: $(cat $M/bench-s800.json)"

# 7. extra: r3 at 800 sims vs full Stockfish, if 800 beat 400 clearly on r2
if [ -f runs/tune-r2/matches/sims800v400.json ] && python -c "import json,sys;sys.exit(0 if json.load(open('runs/tune-r2/matches/sims800v400.json'))['elo_a_minus_b']>=30 else 1)" && time_ok "r3 800 vs SF full"; then
  sf --a $R3 --b stockfish:full --sims 800 $FA --label-a "r3 best search 800" --label-b "Stockfish full" --out $M/sffull-s800-best.json
  log "r3 800 vs SF full: $(python -c "import json;d=json.load(open('$M/sffull-s800-best.json'));print(d['score_a'],round(d['elo_a_minus_b']))")"
fi
# 8. fill the remaining time: 200 games vs SF 3190 for a tighter interval (starts only before 19:00 UTC, ~100 min)
if [ "$(date -u +%s)" -lt "$(date -u -d "2026-11-29 19:00" +%s)" ]; then
  sf --a $R3 --b stockfish:3190 --openings 100 --sims 400 $FA --label-a "r3 best search 400" --label-b "Stockfish 3190" --out $M/sf3190-s400-best-200g.json
  log "r3 vs SF 3190, 200 games: $(python -c "import json;d=json.load(open('$M/sf3190-s400-best-200g.json'));print(d['score_a'],round(d['elo_a_minus_b']),[round(x) for x in d['elo_ci']])")"
fi
log "overnight queue finished"
