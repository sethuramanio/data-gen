#!/bin/bash
set -e

REPO_DIR="/data/plan_lab/data-gen/models/NormalCrafter"
CONDA_ENV="normals"

if [ ! -d "$REPO_DIR" ]; then
    git clone https://github.com/Binyr/NormalCrafter.git "$REPO_DIR"
fi

conda run -n "$CONDA_ENV" pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 --force-reinstall

conda run -n "$CONDA_ENV" pip install \
    "diffusers==0.29.1" \
    "transformers==4.41.2" \
    "accelerate==0.30.1" \
    "decord==0.6.0" \
    "mediapy" \
    "xformers" \
    "opencv-python"

echo "Done. Test with:"
echo "  conda run -n $CONDA_ENV python scripts/normals/run_normals.py --video_path <path_to_video.mp4>"
echo "Batch run:"
echo "  conda run -n $CONDA_ENV python scripts/normals/run_normals.py --start_group 1 --end_group 10"
