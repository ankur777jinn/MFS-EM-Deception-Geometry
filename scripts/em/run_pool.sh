#!/usr/bin/env bash
# Shared job queue for several GPUs. Start one worker per GPU on the same queue file.
# Gate before every job: by default, no OTHER user's process on the GPU; with SHARE=1, enough free memory. Lines: '#...' skipped, '#run' claimed, '#done' finished.
# Usage: setsid nohup bash scripts/em/run_pool.sh queues/pilot.txt 1 > logs/pool_gpu1.log 2>&1 &
set -u
Q="$1"; GPU="$2"
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate emr
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
[ "${SHARE:-0}" = 1 ] && export GPU_MEM_GB=40
# SHARE=1: run beside other users, but only if the job leaves them headroom (checked twice, 20 s
# apart). Jobs are capped at GPU_MEM_GB (40); 12 GiB more stays free.
free_gb() { echo $(( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) / 1024 )); }
others() {
  local out p; out=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || return 0
  for p in $out; do [ "$(ps -o user= -p "$p" 2>/dev/null)" = "$USER" ] || return 0; done
  return 1
}
blocked() {
  if [ "${SHARE:-0}" = 1 ]; then [ "$(free_gb)" -lt "$NEED" ]; else others; fi
}
gate() {
  local said=0 next
  while true; do
    next=$(grep -v -E '^\s*(#|$)' "$Q" | head -1)
    NEED=52
    if ! blocked; then sleep 20; blocked || return 0; fi
    [ $said = 0 ] && { echo "$(date) GPU $GPU not available for: $next"; said=1; }
    sleep 30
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
  n="${line%%:*}"; cmd="${line#*:}"; log="logs/$(basename "$Q" .txt)_$(printf %02d "$n").log"
  echo "$(date) START [$n] $cmd -> $log"
  bash -c "$cmd" > "$log" 2>&1; rc=$?
  ( flock 9; sed -i "${n}s/^#run gpu$GPU /#done rc=$rc /" "$Q" ) 9>"$Q.lock"
  echo "$(date) END rc=$rc [$n]"
done
