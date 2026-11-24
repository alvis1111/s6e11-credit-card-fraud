#!/usr/bin/env bash
# Poll goodpjw's 0.95536 kernel until it finishes, then download its output.
# Kaggle API needs the proxy bypass; the kernel was RUNNING at 2026-11-21 00:33 UTC.
set -u
export NO_PROXY='*' no_proxy='*'
K="C:/Users/GEM07/AppData/Local/Programs/Python/Python313/Scripts/kaggle.exe"
REF="goodpjw2008/s6e11-board-model-realmlp-lb-0-95536"
DIR="C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud/experiments/2026-11-20_second_slot_095536"
mkdir -p "$DIR/data" "$DIR/logs"
LOG="$DIR/logs/watch.log"

for i in $(seq 1 36); do
  st=$("$K" kernels status "$REF" 2>&1 | tail -1)
  echo "$(date -u +%FT%TZ) poll $i: $st" >> "$LOG"
  if echo "$st" | grep -q "COMPLETE"; then
    "$K" kernels output "$REF" -p "$DIR/data" >> "$LOG" 2>&1
    echo "$(date -u +%FT%TZ) downloaded:" >> "$LOG"
    ls -la "$DIR/data" >> "$LOG"
    exit 0
  fi
  if echo "$st" | grep -qi "ERROR\|CANCEL"; then
    echo "$(date -u +%FT%TZ) terminal state, stop" >> "$LOG"
    exit 2
  fi
  sleep 600
done
echo "$(date -u +%FT%TZ) gave up after 6h" >> "$LOG"
exit 3
