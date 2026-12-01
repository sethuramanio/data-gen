#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:50:00
#SBATCH --job-name=tune2
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/tune2_%j.log
D=/mnt/data/sethu/data/datagen; PY=/mnt/data/sethu/envs/memfof/bin/python
cd $D
for W in 2 3 4 6; do
  rm -rf $D/test_output/tune2; mkdir -p $D/test_output/tune2
  T0=$(date +%s.%N)
  for ((s=0;s<W;s++)); do
    $PY -u scripts/flow/batch_fast.py --list $D/logs/flow/sel20b.txt \
      --out_dir $D/test_output/tune2 --device cuda --threads 4 --side_by_side \
      --preset veryfast --shard_id $s --num_shards $W --quiet 2>&1 | grep -E "peak VRAM" &
  done
  wait
  T1=$(date +%s.%N)
  echo "WORKERS=$W fp32+TF32  wall=$(echo "$T1-$T0"|bc)s  videos=$(ls $D/test_output/tune2/*.mp4|wc -l)"
done
rm -rf $D/test_output/tune2
