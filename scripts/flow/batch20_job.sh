#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --job-name=flow20
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/batch20_%j.log
cd /mnt/data/sethu/data/datagen
exec /mnt/data/sethu/envs/memfof/bin/python -u scripts/flow/batch20.py \
  --list /tmp/sel20.txt --device cuda --threads 16
