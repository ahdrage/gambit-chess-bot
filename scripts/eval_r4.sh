#!/bin/bash
# r4 evaluation on an L4 (runs on the VM; cheaper than the A100 for CPU-bound Stockfish matches).
# Most important first: r4 vs r3b and vs ft-r3b (search), Stockfish 3190 / 2900 / full at 400 sims, no-search points,
# then 800 sims vs full Stockfish. No new match starts more than 6.5 h after the start (budget cap).
# Usage (on the VM, with r4, r3b and ft-r3b checkpoints in runs/*/ckpt_final.pt): bash scripts/eval_r4.sh
cd /content
LAST_START=$(( $(date -u +%s) + 13 * 1800 ))
VAL=$(ls data/shards/elite-2025-11/val_*.npy.zst | head -1)
R4=runs/r4/ckpt_final.pt; R3=runs/r3b/ckpt_final.pt; FT=runs/ft-r3b/ckpt_final.pt
M=runs/r4/matches; mkdir -p $M parts_swa
FA="--reuse-a 1 --cpuct-a 1.0 --rep-a 1"; FB="--reuse-b 1 --cpuct-b 1.0 --rep-b 1"
W=$(( $(nproc) - 2 )); [ $W -lt 4 ] && W=4
P=joblogs/eval-progress.log
log() { echo "$(date -u +%H:%M) $*" >> $P; }
time_ok() { [ "$(date -u +%s)" -lt "$LAST_START" ] || { log "skip (time): $*"; return 1; }; }
nvn() { OMP_NUM_THREADS=2 python src/match.py --val $VAL --style-a aggressive --style-b aggressive "$@"; }
sf() { python src/match.py --val $VAL --openings 50 --engine-workers $W --style-a aggressive "$@"; }
res() { python -c "import json;d=json.load(open('$1'));print(round(d['score_a'],3),round(d['elo_a_minus_b']),[round(x) for x in d['elo_ci']],'draws',d['draw_rate'])"; }
log "start: $(nproc) CPUs, $W engine workers, $(nvidia-smi --query-gpu=name --format=csv,noheader)"

nvn --a $R4 --b $R3 --openings 100 --sims 160 $FA $FB --label-a "r4 tuned 160" --label-b "r3b tuned 160" --out $M/vs-r3b-s160.json
log "r4 vs r3b 160 sims: $(res $M/vs-r3b-s160.json)"
nvn --a $R4 --b $R3 --openings 100 --sims 1 --label-a "r4 no search" --label-b "r3b no search" --out $M/vs-r3b-nosearch.json
log "r4 vs r3b no search: $(res $M/vs-r3b-nosearch.json)"
time_ok "r4 vs ft-r3b" && { nvn --a $R4 --b $FT --openings 100 --sims 160 $FA $FB --label-a "r4 tuned 160" --label-b "ft-r3b tuned 160" --out $M/vs-ft-r3b-s160.json
  log "r4 vs ft-r3b 160 sims: $(res $M/vs-ft-r3b-s160.json)"; }
for lvl in 3190 2900 full; do
  time_ok "r4 vs SF $lvl" || break
  sf --a $R4 --b stockfish:$lvl --sims 400 $FA --label-a "r4 tuned 400" --label-b "Stockfish $lvl" --out $M/sf$lvl-s400-best.json
  log "r4 vs SF $lvl: $(res $M/sf$lvl-s400-best.json)"
done
for lvl in 2100 2500; do
  sf --a $R4 --b stockfish:$lvl --sims 1 --label-a "r4 no search" --label-b "Stockfish $lvl" --out $M/sf$lvl-nosearch.json
  log "r4 no search vs SF $lvl: $(res $M/sf$lvl-nosearch.json)"
done
# checkpoint averaging: r4-swa (mean of r4 at 60k, 80k, 100k) is built on the Mac and uploaded in chunks while the
# queue runs (scripts/ship_swa_r4.sh); parts_swa/READY holds its SHA-256.
for i in $(seq 1 60); do [ -f parts_swa/READY ] && break; sleep 60; done
if [ -f parts_swa/READY ] && time_ok "r4-swa vs r4"; then
  SWA=runs/r4/ckpt_swa.pt
  cat parts_swa/swa.part.* > $SWA
  if sha256sum $SWA | grep -q "^$(cat parts_swa/READY)"; then
    nvn --a $SWA --b $R4 --openings 100 --sims 160 $FA $FB --label-a "r4-swa tuned 160" --label-b "r4 tuned 160" --out $M/swa-vs-r4-s160.json
    log "r4-swa vs r4 160 sims: $(res $M/swa-vs-r4-s160.json)"
  else log "r4-swa checksum mismatch, skipped"; fi
else log "r4-swa not available, skipped"; fi
python scripts/bench_search.py $R4 400 rep > $M/bench-s400-l4.json 2>/dev/null; log "bench 400 (L4): $(cat $M/bench-s400-l4.json)"
if time_ok "r4 800 vs SF full"; then
  sf --a $R4 --b stockfish:full --sims 800 $FA --label-a "r4 tuned 800" --label-b "Stockfish full" --out $M/sffull-s800-best.json
  log "r4 800 vs SF full: $(res $M/sffull-s800-best.json)"
fi
log "POST_DONE"; touch /content/POST_DONE
for i in $(seq 1 60); do [ -f /content/PULLED ] && break; sleep 60; done
log "stopping keep-alive (pulled: $([ -f /content/PULLED ] && echo yes || echo no))"; touch /content/STOP_KEEPALIVE
