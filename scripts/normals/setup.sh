#!/bin/bash
set -e

ROOT="${DATAGEN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REPO_DIR="$ROOT/models/NormalCrafter"
CONDA_ENV="REN"

if [ ! -d "$REPO_DIR" ]; then
    git clone https://github.com/Binyr/NormalCrafter.git "$REPO_DIR"
fi

conda run -n "$CONDA_ENV" pip install \
    "diffusers==0.29.1" \
    "transformers==4.41.2" \
    "accelerate==0.30.1" \
    "decord==0.6.0" \
    "mediapy" \
    "xformers"

echo "Done. Test with:"
echo "  conda run -n $CONDA_ENV python scripts/normals/run_normals.py --video_path <path_to_video.mp4>"
echo "Batch run:"
echo "  conda run -n $CONDA_ENV python scripts/normals/run_normals.py --start_group 1 --end_group 10"
