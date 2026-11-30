#!/bin/bash
# Local: once r4 is done and the L4 eval VM exists, average r4's last two named checkpoints (80k and
# the final 100k; train.py keeps a named checkpoint only every 40k steps, so there is no 60k), upload the
# result to the L4 in 40 MB chunks, then write parts_swa/READY with its SHA-256 (scripts/eval_r4.sh waits for it).
# Usage: bash scripts/ship_swa_r4.sh <l4 session>
S=$1
cd "$(dirname "$0")/.."
B=backups/r4
until [ -s $B/ckpt_80000.pt ] && [ -s $B/ckpt_final.pt ]; do sleep 300; done
.venv/bin/python scripts/avg_ckpts.py $B/ckpt_swa.pt $B/ckpt_80000.pt $B/ckpt_final.pt || { echo AVG_FAIL; exit 1; }
until colab ls -s "$S" /content/joblogs 2>/dev/null | grep -q eval-progress; do sleep 120; done
T=$(mktemp -d /tmp/swa.XXXX)
split -b 40m $B/ckpt_swa.pt $T/swa.part.
for f in $T/swa.part.*; do
  colab upload -s "$S" "$f" /content/parts_swa/$(basename "$f") >/dev/null 2>&1 || colab upload -s "$S" "$f" /content/parts_swa/$(basename "$f") >/dev/null 2>&1 || { echo "UPLOAD_FAIL $f"; exit 1; }
done
shasum -a 256 $B/ckpt_swa.pt | cut -d' ' -f1 > $T/READY
colab upload -s "$S" $T/READY /content/parts_swa/READY >/dev/null 2>&1 && echo "$(date -u +%H:%M) r4-swa shipped"
