#!/bin/bash
set -e

REPO_DIR="/shared/rsaas/st34/plan_lab/models/VideoDepthAnything"
CHECKPOINT_DIR="$REPO_DIR/checkpoints"

if [ ! -d "$REPO_DIR" ]; then
    git clone https://github.com/DepthAnything/Video-Depth-Anything.git "$REPO_DIR"
fi

mkdir -p "$CHECKPOINT_DIR"

pip install einops easydict

python3 - <<'EOF'
from huggingface_hub import hf_hub_download
import shutil, os

checkpoint_dir = "/shared/rsaas/st34/plan_lab/models/VideoDepthAnything/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

path = hf_hub_download(
    repo_id="depth-anything/Video-Depth-Anything-Large",
    filename="video_depth_anything_vitl.pth",
    local_dir=checkpoint_dir,
)
print(f"Downloaded: {path}")
EOF

echo "Setup complete."
echo "Test:  python scripts/depth/run_depth.py --video_path <path> --profile"
echo "Batch: python scripts/depth/run_depth.py --start_group 1 --end_group 10"
