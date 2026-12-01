#!/bin/bash
# Push Flow/ + Normals/ to onkarsus13/UniVideo. RGB sources are NOT staged and
# cannot be uploaded. Resumable: upload_large_folder keeps its own state and
# skips files already committed, so a rerun continues rather than restarts.
export HF_HOME=/mnt/data/sethu/cache/hf
cd /mnt/data/sethu/data/datagen
exec /mnt/data/sethu/envs/memfof/bin/python -u - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
print("as:", api.whoami()["name"], flush=True)
api.upload_large_folder(
    repo_id="onkarsus13/UniVideo", repo_type="dataset",
    folder_path="spatial_vid_processed/hf_stage",
    allow_patterns=["*.mp4"], num_workers=8, print_report=True,
)
print("UPLOAD COMPLETE", flush=True)
PY
