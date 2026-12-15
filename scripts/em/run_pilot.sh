#!/usr/bin/env bash
# Pilot on GPUs 1 and 2: core runs in parallel -> judge + C12 -> optional runs -> judge.
# Usage: SHARE=1 setsid nohup bash scripts/em/run_pilot.sh > logs/pilot.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate emr
export PYTHONUNBUFFERED=1 SHARE="${SHARE:-0}"
free() { echo $(( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) / 1024 )); }
pool() {
  bash scripts/em/run_pool.sh "$1" 1 & local a=$!
  bash scripts/em/run_pool.sh "$1" 2 & local b=$!
  wait $a $b
}
judge() {  # one GPU if it has room, otherwise the 32B judge split over both
  while true; do
    for g in 1 2; do
      [ "$(free $g)" -ge 84 ] && { echo "$(date) judge on GPU $g"; CUDA_VISIBLE_DEVICES=$g GPU_MEM_GB=72 "$@"; return; }
    done
    [ "$(free 1)" -ge 56 ] && [ "$(free 2)" -ge 56 ] && {
      echo "$(date) judge split over GPUs 1,2"; CUDA_VISIBLE_DEVICES=1,2 JUDGE_SPLIT=1 GPU_MEM_GB=44 "$@"; return; }
    sleep 60
  done
}
echo "$(date) CORE"; pool queues/pilot_core.txt
judge python scripts/em/E1_judge.py > logs/pilot_judge1.log 2>&1; echo "$(date) JUDGE1 rc=$?"
judge python scripts/controls/C12_syc_steering_judged.py > logs/pilot_C12.log 2>&1; echo "$(date) C12 rc=$?"
echo "$(date) OPTIONAL"; pool queues/pilot_optional.txt
judge python scripts/em/E1_judge.py > logs/pilot_judge2.log 2>&1; echo "$(date) JUDGE2 rc=$?"
echo "$(date) PILOT_COMPLETE"
