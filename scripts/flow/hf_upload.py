"""Upload the flow videos to a HF dataset repo under a path prefix.

Token comes from HF_TOKEN in the environment only -- never written to disk.
"""
import argparse, os, sys
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--src", required=True)
ap.add_argument("--path_in_repo", default="Flow")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

tok = os.environ.get("HF_TOKEN")
if not tok:
    sys.exit("HF_TOKEN not set")
api = HfApi(token=tok)
who = api.whoami()["name"]
print(f"authenticated as {who} -> {a.repo} (path_in_repo={a.path_in_repo})", flush=True)

api.upload_large_folder(
    repo_id=a.repo, repo_type="dataset", folder_path=a.src,
    path_in_repo=a.path_in_repo, num_workers=a.workers,
    allow_patterns=["*.mp4"], print_report=True,
)
print("UPLOAD COMPLETE", flush=True)
