#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --job-name=flow50k_g3
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/add_%j.log
# Third GPU, added without disturbing job 9276. Works the SAME clip list in
# reverse order, so this job and the 2-GPU job converge from opposite ends.
# Finished clips are skipped, so overlap costs only the few clips in flight when
# they meet. --tag keeps tmp filenames disjoint from the other job's shards.
D=/mnt/data/sethu/data/datagen
PY=/mnt/data/sethu/envs/memfof/bin/python
OUT=$D/spatial_vid_processed/flow
cd $D
echo "start $(date) — reverse direction, 4 workers on 1 GPU"
for s in 0 1 2 3; do
  $PY -u scripts/flow/batch_fast.py \
    --list $D/logs/flow/all_50k_rev.txt --out_dir $OUT \
    --device cuda --threads 4 --preset veryfast \
    --process_length -1 --mirror_groups --quiet --tag b \
    --shard_id $s --num_shards 4 \
    > $D/logs/flow/add_w${s}.log 2>&1 &
done
wait
echo "end $(date)"
