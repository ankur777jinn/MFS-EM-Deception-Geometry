#!/usr/bin/env bash
# Stage 2. GPU 1 now: control directions -> decisive runs (2a) -> gate scores -> 2b.
# GPU 2 joins 2b after both judges (logs/rejudge.log, logs/judge2_main.log) have finished.
# Adapters go to EM_CKPT_DIR because the home disk quota is nearly full.
# Usage: SHARE=1 setsid nohup bash scripts/em/run_stage2.sh > logs/stage2.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate emr
export PYTHONUNBUFFERED=1 SHARE="${SHARE:-0}" EM_CKPT_DIR=/tmp/ankur_em_ckpt
mkdir -p "$EM_CKPT_DIR"
free() { echo $(( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) / 1024 )); }
judge() {                                   # whole judge on one GPU with room; never split
  while true; do
    for g in 1 2; do
      [ "$(free $g)" -ge 84 ] && { echo "$(date) judge on GPU $g"; CUDA_VISIBLE_DEVICES=$g GPU_MEM_GB=72 python scripts/em/E1_judge.py "$@"; return; }
    done
    sleep 30
  done
}
judges_done() { grep -q "FULL rc" logs/rejudge.log && ! pgrep -u "$USER" -f "[j]udge2.sh" > /dev/null; }
CUDA_VISIBLE_DEVICES=1 GPU_MEM_GB=40 python scripts/em/E3_direction.py --good > logs/stage2_good.log 2>&1
rc=$?; echo "$(date) GOOD_DIRECTION rc=$rc"; [ $rc = 0 ] || exit 1
bash scripts/em/run_pool.sh queues/stage2a.txt 1
judge --first-pass > logs/stage2_judge_a.log 2>&1; echo "$(date) STAGE2A_SCORED rc=$?"
bash scripts/em/run_pool.sh queues/stage2b.txt 1 & a=$!
( until judges_done; do sleep 60; done; exec bash scripts/em/run_pool.sh queues/stage2b.txt 2 ) & b=$!
wait $a $b
judge --first-pass > logs/stage2_judge_b.log 2>&1; echo "$(date) STAGE2B_SCORED rc=$?"
judge > logs/stage2_judge_full.log 2>&1; echo "$(date) STAGE2_COMPLETE rc=$?"
