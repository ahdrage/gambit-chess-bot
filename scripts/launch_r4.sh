#!/bin/bash
# Local: get an A100 (retry every 2 min, up to <tries>), upload what r4 needs, fetch ft-r3b from its release on the VM,
# start r4 and the kernel keep-alive. Usage: bash scripts/launch_r4.sh <session> <tries>
S=$1; N=${2:-90}
cd "$(dirname "$0")/.."
for i in $(seq 1 $N); do
  colab new -s "$S" --gpu A100 >/dev/null 2>&1
  colab sessions 2>/dev/null | grep -q "^\[$S\]" && break
  [ "$i" -eq "$N" ] && { echo "NO_A100 after $N tries"; exit 1; }
  sleep 120
done
echo "$(date -u +%H:%M) got A100 on try $i"
T=$(mktemp -d /tmp/r4.XXXX)
tar czf $T/repo.tgz src scripts data/puzzles_eval.json
colab upload -s "$S" $T/repo.tgz /content/repo.tgz >/dev/null 2>&1 || { echo UPLOAD_FAIL repo; exit 1; }
colab ssh -s "$S" -- "cd /content && tar xzf repo.tgz && mkdir -p runs/ft-r3b data/shards/elite-2025-11 joblogs" </dev/null >/dev/null 2>&1
pkill -f "colab_cli.cli ssh --proxy-mode -s $S" 2>/dev/null
colab upload -s "$S" scratch_val/val_0000.npy.zst /content/data/shards/elite-2025-11/val_0000.npy.zst >/dev/null 2>&1 || { echo UPLOAD_FAIL val; exit 1; }
bash scripts/vm_bg.sh "$S" start-r4 'curl -sL -o runs/ft-r3b/ckpt_final.pt https://github.com/ahdrage/gambit-chess-bot/releases/download/ft-r3b/gambit-ft-r3b.pt && sha256sum runs/ft-r3b/ckpt_final.pt | grep -q ^ddb7e64891cd3157e0242aeb343e276ae898f02d710c106d630dbe9c2584d60c && bash scripts/start_r4.sh' >/dev/null
nohup colab exec -s "$S" -f scripts/kernel_keepalive.py --timeout 90000 > logs/keepalive.log 2>&1 &
echo "$(date -u +%H:%M) r4 launched"
