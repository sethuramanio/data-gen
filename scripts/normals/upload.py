import os
from pathlib import Path
from huggingface_hub import HfApi

REPO_ID = "onkarsus13/UniVideo"
HF_TOKEN = os.environ["HF_TOKEN"]
LOCAL_DIR = Path("/data/plan_lab/data-gen/spatial_vid_processed/normals")
REPO_DIR = "Normals"

api = HfApi(token=HF_TOKEN)

api.create_repo(
    repo_id=REPO_ID,
    repo_type="dataset",
    exist_ok=True,
)

groups = sorted(LOCAL_DIR.glob("group_*"))
print(f"Found {len(groups)} groups to upload.")

for group_dir in groups:
    repo_path = f"{REPO_DIR}/{group_dir.name}"
    print(f"Uploading {group_dir.name} → {repo_path} ...", flush=True)
    api.upload_folder(
        folder_path=str(group_dir),
        path_in_repo=repo_path,
        repo_id=REPO_ID,
        repo_type="dataset",
    )
    print(f"  Done: {group_dir.name}", flush=True)

print("All groups uploaded.")
