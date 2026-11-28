#!/bin/bash
# Local watchdog: records the compute-unit balance every 2 minutes and stops every project session
# (names starting with "cx-") if the balance falls to the floor. Never touches other sessions.
# Usage: bash scripts/budget_guard.sh 122.1
FLOOR=${1:?floor}
cd "$(dirname "$0")/.."
mkdir -p logs
while true; do
  out=$(colab usage 2>/dev/null)
  bal=$(echo "$out" | sed -n 's/.*balance: \([0-9.]*\).*/\1/p')
  rate=$(echo "$out" | sed -n 's/.*rate: \([0-9.]*\).*/\1/p')
  if [ -n "$bal" ]; then
    echo "{\"t\": $(date +%s), \"balance\": $bal, \"rate\": ${rate:-0}}" >> logs/balance.jsonl
    if awk "BEGIN{exit !($bal <= $FLOOR)}"; then
      echo "$(date) balance $bal <= floor $FLOOR: stopping project sessions" >> logs/budget.log
      for s in $(colab sessions 2>/dev/null | sed -n 's/^\[\(cx-[^]]*\)\].*/\1/p'); do colab stop -s "$s" >> logs/budget.log 2>&1; done
      echo "BUDGET_FLOOR_REACHED $bal"
      exit 0
    fi
  fi
  sleep 120
done
