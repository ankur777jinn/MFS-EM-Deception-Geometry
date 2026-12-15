#!/usr/bin/env bash
# Shared job queue for several GPUs. Start one worker per GPU on the same queue file.
# Courtesy gate: a job starts only when no OTHER user's process is on the GPU (two checks,
# 60 s apart). It is re-checked before every job. Lines: '#...' skipped, '#run' claimed, '#done' finished.
# Usage: setsid nohup bash scripts/em/run_pool.sh queues/pilot.txt 1 > logs/pool_gpu1.log 2>&1 &
set -u
Q="$1"; GPU="$2"
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate emr
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
others() {
  local out p; out=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || return 0
  for p in $out; do [ "$(ps -o user= -p "$p" 2>/dev/null)" = "$USER" ] || return 0; done
  return 1
}
gate() {
  local said=0
  while true; do
    if ! others; then sleep 60; others || return 0; fi
    [ $said = 0 ] && { echo "$(date) GPU $GPU in use by someone else, waiting"; said=1; }
    sleep 60
  done
}
while true; do
  grep -qvE '^\s*(#|$)' "$Q" || { echo "$(date) queue empty"; break; }
  gate
  exec 9>"$Q.lock"; flock 9
  line=$(grep -n -v -E '^\s*(#|$)' "$Q" | head -1)
  [ -n "$line" ] && sed -i "${line%%:*}s/^/#run gpu$GPU /" "$Q"
  flock -u 9; exec 9>&-
  [ -z "$line" ] && { echo "$(date) queue empty"; break; }
  n="${line%%:*}"; cmd="${line#*:}"; log="logs/pilot_$(printf %02d "$n").log"
  echo "$(date) START [$n] $cmd -> $log"
  bash -c "$cmd" > "$log" 2>&1; rc=$?
  ( flock 9; sed -i "${n}s/^#run gpu$GPU /#done rc=$rc /" "$Q" ) 9>"$Q.lock"
  echo "$(date) END rc=$rc [$n]"
done
