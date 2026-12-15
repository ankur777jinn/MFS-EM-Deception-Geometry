#!/usr/bin/env bash
# Run each line of a queue file as a command, in order, on one GPU. Lines starting with
# '#' are skipped; finished lines are prefixed with '#done ' so a restart resumes.
# Usage: setsid nohup bash scripts/em/run_queue.sh queues/week1.txt 2 > logs/queue.log 2>&1 &
set -u
Q="$1"; GPU="${2:-2}"
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate emr
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
while true; do
  line=$(grep -n -v -E '^\s*(#|$)' "$Q" | head -1)
  [ -z "$line" ] && { echo "$(date) queue empty"; break; }
  n="${line%%:*}"; cmd="${line#*:}"
  log="logs/q_$(echo "$cmd" | tr -c 'A-Za-z0-9' '_' | cut -c1-90).log"
  echo "$(date) START [$n] $cmd -> $log"
  bash -c "$cmd" > "$log" 2>&1; rc=$?
  sed -i "${n}s/^/#done rc=$rc /" "$Q"
  echo "$(date) END rc=$rc [$n]"
done
