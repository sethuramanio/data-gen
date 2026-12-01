#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=flow20b
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/batch20b_%j.log
cd /mnt/data/sethu/data/datagen
exec /mnt/data/sethu/envs/memfof/bin/python -u scripts/flow/batch_video.py \
  --list  /mnt/data/sethu/data/datagen/logs/flow/sel20b.txt \
  --out_dir /mnt/data/sethu/data/datagen/test_output/batch20b \
  --device cuda --threads 8 --side_by_side
