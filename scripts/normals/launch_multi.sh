#!/bin/bash
# Shard the normals run across several GPUs, with multiple worker processes per
# GPU. Each worker holds its own pipeline copy (~4.2 GiB resident, ~17 GiB peak),
# so an H200 fits several comfortably.
#
#   bash scripts/normals/launch_multi.sh 26 30 "4 5 6 7" 4
set -e

START_GROUP="${1:-26}"
END_GROUP="${2:-30}"
GPUS="${3:-4 5 6 7}"
PER_GPU="${4:-4}"

ROOT="${DATAGEN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON="${NORMALS_PYTHON:-/scratch/sethu/envs/normals/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/sethu/hf_cache}"

LOG_DIR="$ROOT/logs/normals"
mkdir -p "$LOG_DIR"

read -ra GPU_ARR <<< "$GPUS"
NUM_SHARDS=$(( ${#GPU_ARR[@]} * PER_GPU ))

echo "groups $START_GROUP-$END_GROUP | GPUs: ${GPU_ARR[*]} | $PER_GPU/GPU | $NUM_SHARDS shards"
echo "logs: $LOG_DIR"

PID_FILE="$LOG_DIR/workers.pid"
: > "$PID_FILE"

shard=0
for gpu in "${GPU_ARR[@]}"; do
    for ((w = 0; w < PER_GPU; w++)); do
        log="$LOG_DIR/gpu${gpu}_w${w}_shard${shard}.log"
        # setsid puts each worker in its own session so it survives the parent
        # shell going away — nohup alone only blocks SIGHUP, and a signal sent
        # to the whole process group would still take the workers down.
        CUDA_VISIBLE_DEVICES="$gpu" setsid nohup "$PYTHON" "$ROOT/scripts/normals/run_normals.py" \
            --start_group "$START_GROUP" --end_group "$END_GROUP" \
            --shard_id "$shard" --num_shards "$NUM_SHARDS" \
            > "$log" 2>&1 < /dev/null &
        echo "$!" >> "$PID_FILE"
        echo "  shard $shard -> gpu $gpu  (pid $!)  $log"
        shard=$((shard + 1))
    done
done

# Deliberately no `wait` — the launcher exits immediately and the detached
# workers keep running. Stop them with: kill $(cat logs/normals/workers.pid)
echo "$NUM_SHARDS workers detached. pids: $PID_FILE"
