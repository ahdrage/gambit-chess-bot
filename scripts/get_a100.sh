#!/bin/bash
# Ask for an A100 every 2 minutes (up to <tries>); on success upload what r3b needs and start it.
# Usage: bash scripts/get_a100.sh <session> <tries>
S=$1; N=${2:-60}
cd "$(dirname "$0")/.."
for i in $(seq 1 $N); do
  colab new -s "$S" --gpu A100 >/dev/null 2>&1
  colab sessions 2>/dev/null | grep -q "^\[$S\]" && break
  [ "$i" -eq "$N" ] && { echo "NO_A100 after $N tries"; exit 1; }
  sleep 120
done
echo "$(date -u +%H:%M) got A100 on try $i"
T=$(mktemp -d /tmp/r3b.XXXX)
tar czf $T/repo.tgz src scripts data/puzzles_eval.json
colab upload -s "$S" $T/repo.tgz /content/repo.tgz >/dev/null 2>&1 || { echo UPLOAD_FAIL repo; exit 1; }
colab ssh -s "$S" -- "cd /content && tar xzf repo.tgz && mkdir -p runs/r2-main data/shards/elite-2025-11 joblogs" </dev/null >/dev/null 2>&1
pkill -f "colab_cli.cli ssh --proxy-mode -s $S" 2>/dev/null
colab upload -s "$S" scratch_val/val_0000.npy.zst /content/data/shards/elite-2025-11/val_0000.npy.zst >/dev/null 2>&1 || { echo UPLOAD_FAIL val; exit 1; }
colab upload -s "$S" backups/r2-main/ckpt_final.pt /content/runs/r2-main/ckpt_final.pt >/dev/null 2>&1 || { echo UPLOAD_FAIL r2; exit 1; }
bash scripts/vm_bg.sh "$S" start-r3b 'bash scripts/start_r3b.sh' >/dev/null
echo "$(date -u +%H:%M) r3b launched"
