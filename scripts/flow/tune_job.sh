#!/bin/bash
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --job-name=flowtune
#SBATCH --output=/mnt/data/sethu/data/datagen/logs/flow/tune_%j.log
D=/mnt/data/sethu/data/datagen
PY=/mnt/data/sethu/envs/memfof/bin/python
cd $D
for W in 1 2 3 4; do
  rm -rf $D/test_output/tune; mkdir -p $D/test_output/tune
  echo "########## $W worker(s) on 1 GPU ##########"
  T0=$(date +%s.%N)
  for ((s=0;s<W;s++)); do
    $PY -u scripts/flow/batch_fast.py --list $D/logs/flow/sel20b.txt \
      --out_dir $D/test_output/tune --device cuda --threads 6 --side_by_side \
      --preset veryfast --fp16 --shard_id $s --num_shards $W --quiet &
  done
  wait
  T1=$(date +%s.%N)
  echo "WORKERS=$W  wall=$(echo "$T1-$T0"|bc)s  videos=$(ls $D/test_output/tune/*.mp4|wc -l)"
  echo
done
rm -rf $D/test_output/tune
