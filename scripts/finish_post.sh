#!/bin/bash
# Local: wait for the VM's post_r3b queue to finish (POST_DONE), then copy every result and the fine-tune checkpoint,
# publish, tell the VM (PULLED, which stops its keep-alive) and stop the session. Uses colab ls/download only
# (no ssh, so it never competes for the single ssh slot). Usage: bash scripts/finish_post.sh <session>
S=$1
cd "$(dirname "$0")/.."
pull_dir() {  # remote dir, local dir: download *.json not yet local
  mkdir -p "$2"
  for f in $(colab ls -s "$S" "$1" 2>/dev/null | grep -oE '[A-Za-z0-9_.-]+\.json' | sort -u); do
    [ -f "$2/$f" ] || colab download -s "$S" "$1/$f" "$2/$f" >/dev/null 2>&1
  done
}
while true; do
  colab sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION_GONE $S"; exit 1; }
  if colab ls -s "$S" /content 2>/dev/null | grep -q POST_DONE; then
    for r in r3b ft-r3b; do bash scripts/sync.sh "$S" $r >/dev/null 2>&1; pull_dir /content/runs/$r/matches runs/$r/matches; done
    mkdir -p backups/ft-r3b
    [ -s backups/ft-r3b/ckpt_final.pt ] || colab download -s "$S" /content/runs/ft-r3b/ckpt_final.pt backups/ft-r3b/ckpt_final.pt >/dev/null 2>&1
    colab download -s "$S" /content/joblogs/post-progress.log logs/post-progress.log >/dev/null 2>&1
    ls runs/r3b/matches runs/ft-r3b/matches
    if [ -s backups/r3b/ckpt_final.pt ]; then
      : > /tmp/PULLED; colab upload -s "$S" /tmp/PULLED /content/PULLED >/dev/null 2>&1
      colab stop -s "$S" 2>&1 | tail -1
      echo "FINISHED"; exit 0
    fi
  fi
  sleep 600
done
