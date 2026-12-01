#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=36
#SBATCH --mem=384G
#SBATCH --time=5-00:00:00
#SBATCH --job-name=norm75k
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/normals/full_%j.log
# Groups 36-50 (75,000 clips). 3 GPUs x 2 workers = 6 shards.
# 2/GPU is the ceiling: peak VRAM is ~42-61 GB per worker on a 140 GB card.
# time_step_size=10 restores cross-window conditioning (the 14==14 default
# silently disabled it); vae.decoder is torch.compile'd (1.57x, verified to
# 0.02 deg of eager). Resumable: existing outputs skipped, tmp is shard-scoped.
D=/mnt/data/sethu/data/datagen
PY=/mnt/data/sethu/envs/normals/bin/python
cd $D
export DATAGEN_ROOT=$D HF_HOME=/mnt/data/sethu/cache/hf
mkdir -p $D/logs/normals
echo "start $(date)  groups 36-50  6 shards on 3 GPUs"
shard=0
for gpu in 0 1 2; do
  for w in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/normals/run_normals_fast.py \
      --start_group 36 --end_group 50 \
      --time_step_size 10 --decode_chunk_size 32 \
      --shard_id $shard --num_shards 6 \
      > $D/logs/normals/full_gpu${gpu}_w${w}.log 2>&1 &
    shard=$((shard+1))
  done
done
wait
echo "end $(date)  videos=$(find $D/spatial_vid_processed/normals -name '*.mp4' ! -name '*.tmp.mp4' | wc -l)"
