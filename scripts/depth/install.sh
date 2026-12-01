#!/bin/bash
set -e

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

pip install \
    numpy \
    opencv-python \
    pillow \
    decord \
    einops \
    easydict \
    tqdm \
    matplotlib \
    huggingface_hub

ROOT="${DATAGEN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REPO_DIR="$ROOT/models/VideoDepthAnything"
CHECKPOINT_DIR="$REPO_DIR/checkpoints"

if [ ! -d "$REPO_DIR" ]; then
    git clone https://github.com/DepthAnything/Video-Depth-Anything.git "$REPO_DIR"
fi

mkdir -p "$CHECKPOINT_DIR"

CHECKPOINT_DIR="$CHECKPOINT_DIR" python3 - <<'EOF'
import os
from huggingface_hub import hf_hub_download

checkpoint_dir = os.environ["CHECKPOINT_DIR"]
path = hf_hub_download(
    repo_id="depth-anything/Video-Depth-Anything-Large",
    filename="video_depth_anything_vitl.pth",
    local_dir=checkpoint_dir,
)
print(f"Downloaded: {path}")
EOF

echo "Done. Test with:"
echo "  python scripts/depth/run_depth.py --video_path <path> --profile"
