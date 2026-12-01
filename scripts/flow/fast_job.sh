#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=flowfast
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/fast_%j.log
cd /mnt/data/sethu/data/datagen
D=/mnt/data/sethu/data/datagen
echo "########## fp32 ##########"
/mnt/data/sethu/envs/memfof/bin/python -u scripts/flow/batch_fast.py \
  --list $D/logs/flow/sel20b.txt --out_dir $D/test_output/fast_fp32 \
  --device cuda --threads 8 --side_by_side --preset veryfast
echo; echo "########## fp16 ##########"
/mnt/data/sethu/envs/memfof/bin/python -u scripts/flow/batch_fast.py \
  --list $D/logs/flow/sel20b.txt --out_dir $D/test_output/fast_fp16 \
  --device cuda --threads 8 --side_by_side --preset veryfast --fp16
