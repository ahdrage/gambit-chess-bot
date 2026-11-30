#!/bin/bash
# Local: when r4's final checkpoint is on this machine, release the A100, start an L4, upload r4 there (in chunks:
# the upload API rejects 156 MB files), fetch r3b and ft-r3b from their releases, run scripts/eval_r4.sh, then
# copy the results back and stop the L4. Usage: bash scripts/handoff_r4.sh <a100 session> <l4 session>
A=$1; S=$2
cd "$(dirname "$0")/.."
up() { colab upload -s "$S" "$1" "$2" >/dev/null 2>&1 || colab upload -s "$S" "$1" "$2" >/dev/null 2>&1 || { echo "UPLOAD_FAIL $1"; exit 1; }; }
until grep -q '"kind": "done"' runs/r4/metrics.jsonl 2>/dev/null && [ -s backups/r4/ckpt_final.pt ]; do sleep 300; done
: > /tmp/PULLED; colab upload -s "$A" /tmp/PULLED /content/PULLED >/dev/null 2>&1
bash scripts/sync.sh "$A" r4 >/dev/null 2>&1
colab download -s "$A" /content/joblogs/r4.log logs/r4-train.log >/dev/null 2>&1
colab stop -s "$A" 2>&1 | tail -1
echo "$(date -u +%H:%M) A100 released"
for i in $(seq 1 90); do
  colab new -s "$S" --gpu L4 >/dev/null 2>&1
  colab sessions 2>/dev/null | grep -q "^\[$S\]" && break
  [ "$i" -eq 90 ] && { echo "NO_L4"; exit 1; }
  sleep 120
done
echo "$(date -u +%H:%M) got L4 on try $i"
T=$(mktemp -d /tmp/r4e.XXXX)
tar czf $T/repo.tgz src scripts data/puzzles_eval.json
split -b 40m backups/r4/ckpt_final.pt $T/r4.part.
SHA=$(shasum -a 256 backups/r4/ckpt_final.pt | cut -d' ' -f1)
up $T/repo.tgz /content/repo.tgz
colab ssh -s "$S" -- "cd /content && tar xzf repo.tgz && mkdir -p runs/r4 runs/r3b runs/ft-r3b parts data/shards/elite-2025-11 joblogs" </dev/null >/dev/null 2>&1
pkill -f "colab_cli.cli ssh --proxy-mode -s $S" 2>/dev/null
up scratch_val/val_0000.npy.zst /content/data/shards/elite-2025-11/val_0000.npy.zst
for f in $T/r4.part.*; do up "$f" /content/parts/$(basename "$f"); done
GH=https://github.com/ahdrage/gambit-chess-bot/releases/download
bash scripts/vm_bg.sh "$S" start-eval "cat parts/r4.part.* > runs/r4/ckpt_final.pt && sha256sum runs/r4/ckpt_final.pt | grep -q ^$SHA && curl -sL -o runs/r3b/ckpt_final.pt $GH/r3b/gambit-r3b.pt && sha256sum runs/r3b/ckpt_final.pt | grep -q ^9b3632dc3f1740f61ca007281b21bf50529cb13c61602784f5dc54cf4ce259fa && curl -sL -o runs/ft-r3b/ckpt_final.pt $GH/ft-r3b/gambit-ft-r3b.pt && sha256sum runs/ft-r3b/ckpt_final.pt | grep -q ^ddb7e64891cd3157e0242aeb343e276ae898f02d710c106d630dbe9c2584d60c && (apt-get -qq update && apt-get -qq install -y stockfish) > joblogs/setup.log 2>&1 && pip -q install chess zstandard >> joblogs/setup.log 2>&1 && bash scripts/eval_r4.sh" >/dev/null
nohup colab exec -s "$S" -f scripts/kernel_keepalive.py --timeout 90000 > logs/keepalive-l4.log 2>&1 &
echo "$(date -u +%H:%M) eval launched"
while true; do
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 1; }
  mkdir -p runs/r4/matches
  for f in $(colab ls -s "$S" /content/runs/r4/matches 2>/dev/null | grep -oE '[A-Za-z0-9_.-]+\.json' | sort -u); do
    [ -f runs/r4/matches/$f ] || colab download -s "$S" /content/runs/r4/matches/$f runs/r4/matches/$f >/dev/null 2>&1
  done
  colab download -s "$S" /content/joblogs/eval-progress.log logs/eval-r4-progress.log >/dev/null 2>&1
  if colab ls -s "$S" /content 2>/dev/null | grep -q POST_DONE; then
    up /tmp/PULLED /content/PULLED
    colab stop -s "$S" 2>&1 | tail -1
    echo "FINISHED"; exit 0
  fi
  sleep 600
done
