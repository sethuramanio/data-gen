from pathlib import Path

NORMALS_DIR = Path("/data/plan_lab/data-gen/spatial_vid_processed/normals")

npy_files = sorted(NORMALS_DIR.rglob("*.npy"))
print(f"Found {len(npy_files)} .npy files to delete.")

for f in npy_files:
    f.unlink()

print("Done.")
