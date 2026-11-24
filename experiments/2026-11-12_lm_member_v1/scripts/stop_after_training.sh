#!/usr/bin/env bash
# Stop the fold-1 training process as soon as the last epoch is saved, so that the
# ~2.6 h scoring phase does not run tonight. The checkpoint (ckpt/nat1/fold_1.pt) is
# written atomically at the end of each epoch, so once the log says the last epoch is
# done the weights on disk are complete; scoring can be resumed later with
#   NATURAL=1 TAG=nat1 python rescore_fold.py --fold 1
set -u
cd "$(dirname "$0")" || exit 1
LOG=../logs/nat1_fold1.log
EV=../logs/nat1_fold1_stop.log
TARGET="fold_1: epoch 8/8 done"
echo "[$(date '+%F %T')] armed: will stop after '$TARGET'" >> "$EV"
while ! grep -q "$TARGET" "$LOG" 2>/dev/null; do
  sleep 30
done
echo "[$(date '+%F %T')] last epoch saved; stopping the process before scoring" >> "$EV"
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*lm_member.py run --folds 1*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" >> "$EV" 2>&1
echo "[$(date '+%F %T')] stop issued" >> "$EV"
