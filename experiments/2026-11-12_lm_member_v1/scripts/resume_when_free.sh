#!/usr/bin/env bash
# Wait for another process (default: the squares-in-squares GPU job, PID 8444) to exit,
# then resume the fold-0 LM training from its per-epoch checkpoint.
# Usage: resume_when_free.sh [pid]
set -u
PID="${1:-8444}"
cd "$(dirname "$0")" || exit 1
LOG=../logs/nat1_resume.log
echo "[$(date '+%F %T')] waiting for PID $PID to release the GPU" >> "$LOG"
while powershell.exe -NoProfile -Command "if (Get-Process -Id $PID -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"; do
  sleep 60
done
echo "[$(date '+%F %T')] GPU free; resuming training from checkpoint" >> "$LOG"
export NATURAL=1 TAG=nat1 BATCH=32 EPOCHS=8 SEED=2026 K_OOF=10 K_TEST=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" lm_member.py run --folds 0 >> ../logs/nat1_train.log 2>&1
rc=$?
echo "[$(date '+%F %T')] training exited rc=$rc" >> "$LOG"
exit $rc
