#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=4-00:00:00
#SBATCH --job-name=flow50k
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/full_%j.log
# 2 GPUs x 4 workers = 8 shards (4/GPU measured as the throughput plateau;
# 6 gives nothing back). fp32 + TF32. Resumable: finished outputs are skipped
# and tmp files are shard-scoped, so a restart never clobbers work in flight.
D=/mnt/data/sethu/data/datagen
PY=/mnt/data/sethu/envs/memfof/bin/python
OUT=$D/spatial_vid_processed/flow
PER_GPU=4
cd $D
mkdir -p $OUT
echo "start $(date)  clips=$(wc -l < $D/logs/flow/all_50k.txt)  shards=$((PER_GPU*2))"
shard=0
for gpu in 0 1; do
  for ((w=0; w<PER_GPU; w++)); do
    CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/flow/batch_fast.py \
      --list $D/logs/flow/all_50k.txt --out_dir $OUT \
      --device cuda --threads 4 --preset veryfast \
      --process_length -1 --mirror_groups --quiet \
      --shard_id $shard --num_shards $((PER_GPU*2)) \
      > $D/logs/flow/full_gpu${gpu}_w${w}.log 2>&1 &
    shard=$((shard+1))
  done
done
wait
echo "end $(date)  videos=$(find $OUT -name '*.mp4' ! -name '*.tmp.mp4' | wc -l)"
