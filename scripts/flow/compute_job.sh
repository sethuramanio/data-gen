#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --job-name=flowraw
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/raw_%j.log
cd /mnt/data/sethu/data/datagen
exec /mnt/data/sethu/envs/memfof/bin/python -u scripts/flow/compute_flow.py \
  --video_path spatial_vid_extracted/group_0026/0028ef36-903e-5064-b6e3-ae03e86cca31.mp4 \
  --out_dir test_output
