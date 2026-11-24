#!/usr/bin/env bash
# Train fold 1 of the natural-text LM, but only once the GPU is actually idle.
# Same configuration as fold 0 (NATURAL, 8 epochs, bs 32, seed 2026) so the two folds
# are comparable; TAG=nat1 keeps oof_0/oof_1 in one directory.
set -u
cd "$(dirname "$0")" || exit 1
LOG=../logs/nat1_fold1.log
EV=../logs/nat1_fold1_launch.log
echo "[$(date '+%F %T')] waiting for an idle GPU" >> "$EV"
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${used:-9999}" -lt 600 ]; then break; fi
  sleep 60
done
echo "[$(date '+%F %T')] GPU idle (${used} MiB); starting fold 1" >> "$EV"
export NATURAL=1 TAG=nat1 BATCH=32 EPOCHS=8 SEED=2026 K_OOF=10 K_TEST=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" lm_member.py run --folds 1 >> "$LOG" 2>&1
rc=$?
echo "[$(date '+%F %T')] fold 1 exited rc=$rc" >> "$EV"
exit $rc
