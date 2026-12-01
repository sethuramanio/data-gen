#!/bin/bash
set -e

ROOT="${DATAGEN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REPO_DIR="$ROOT/models/DVD"
CKPT_DIR="$REPO_DIR/ckpt"

if [ ! -d "$REPO_DIR" ]; then
    git clone https://github.com/EnVision-Research/DVD.git "$REPO_DIR"
fi

pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

pip install \
    cupy-cuda12x==13.6.0 \
    transformers==4.57.6 \
    controlnet-aux==0.0.7 \
    imageio \
    "imageio[ffmpeg]" \
    safetensors \
    einops \
    diffusers==0.36.0 \
    sentencepiece \
    protobuf \
    modelscope \
    ftfy \
    pynvml \
    pandas==2.3.3 \
    accelerate==1.9.0 \
    natsort \
    omegaconf==2.3.0 \
    tabulate==0.9.0 \
    peft==0.18.1 \
    matplotlib==3.10.8 \
    h5py==3.16.0 \
    deepspeed==0.18.0 \
    spaces==0.47.0 \
    gradio==5.49.0 \
    "gradio-client==1.13.3" \
    decord \
    opencv-python \
    tqdm

cd "$REPO_DIR" && pip install -e . --no-deps

mkdir -p "$CKPT_DIR"
hf download FayeHongfeiZhang/DVD --local-dir "$CKPT_DIR"

echo "Setup complete."
echo "Test:  python scripts/depth_temp/run_depth_temp.py --video_path <path> --profile"
echo "Batch: python scripts/depth_temp/run_depth_temp.py --start_group 1 --end_group 10"
