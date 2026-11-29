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
# the upload API rejects a 156 MB file: fetch r2 from the public release on the VM, then check its hash
bash scripts/vm_bg.sh "$S" start-r3b 'curl -sL -o runs/r2-main/ckpt_final.pt https://github.com/ahdrage/gambit-chess-bot/releases/download/r2-final/gambit-r2-final.pt && sha256sum runs/r2-main/ckpt_final.pt | grep -q ^9275ca55f45b4abf2ac7ec1d0105e5158ce32f4e7b18d5a084713ad29bfc9051 && bash scripts/start_r3b.sh' >/dev/null
# keep the kernel busy so the runtime is not reclaimed as idle while the local machine sleeps
nohup colab exec -s "$S" -f scripts/kernel_keepalive.py --timeout 90000 > logs/keepalive.log 2>&1 &
echo "$(date -u +%H:%M) r3b launched"
