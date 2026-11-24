#!/usr/bin/env bash
# Stop the fold-1 training process after a chosen epoch, keeping the checkpoint.
# The training loop saves {model, opt, epoch} atomically at the end of every epoch
# *before* logging "epoch N/M done", so once that line appears the weights are on disk.
#
# usage: stop_after_epoch.sh [epoch_number] [log_name] [fold_pattern]
set -u
EPOCH="${1:-6}"
LOG="${2:-../logs/nat1_fold1.log}"
NAME="${3:-fold_1}"
cd "$(dirname "$0")" || exit 1
EV=../logs/nat1_fold1_stop.log
TARGET="${NAME}: epoch ${EPOCH}/8 done"
echo "[$(date '+%F %T')] armed: will stop after '$TARGET'" >> "$EV"
while ! grep -q "$TARGET" "$LOG" 2>/dev/null; do
  sleep 20
done
echo "[$(date '+%F %T')] epoch ${EPOCH} saved; stopping the process" >> "$EV"
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*lm_member.py run --folds 1*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" >> "$EV" 2>&1
echo "[$(date '+%F %T')] stop issued" >> "$EV"
