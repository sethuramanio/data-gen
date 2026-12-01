#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --job-name=flowstab
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/stab_%j.log
cd /mnt/data/sethu/data/datagen
exec /mnt/data/sethu/envs/memfof/bin/python -u scripts/flow/diag_stab.py
