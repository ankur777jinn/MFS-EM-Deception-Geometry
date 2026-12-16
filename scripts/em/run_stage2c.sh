#!/usr/bin/env bash
# Off-topic control, after all stage 2 scoring. SHARE=1 setsid nohup bash scripts/em/run_stage2c.sh > logs/stage2c.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate emr
export PYTHONUNBUFFERED=1 SHARE="${SHARE:-0}" EM_CKPT_DIR=/tmp/ankur_em_ckpt
until grep -q STAGE2_COMPLETE logs/stage2.log && ! pgrep -u "$USER" -f "[E]1_judge.py" > /dev/null; do sleep 20; done
bash scripts/em/run_pool.sh queues/stage2c.txt 1 & a=$!
bash scripts/em/run_pool.sh queues/stage2c.txt 2 & b=$!
wait $a $b
free() { echo $(( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) / 1024 )); }
g=""; while [ -z "$g" ]; do for x in 1 2; do [ "$(free $x)" -ge 86 ] && { g=$x; break; }; done; [ -z "$g" ] && sleep 30; done
CUDA_VISIBLE_DEVICES=$g GPU_MEM_GB=84 python scripts/em/E1_judge.py > logs/stage2c_judge.log 2>&1; rc=$?
echo "$(date) STAGE2C_COMPLETE rc=$rc"
