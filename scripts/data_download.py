import argparse
import os
import requests
from multiprocessing import Pool
from tqdm import tqdm

def download_one(args):
    i, out_dir, token = args
    base = "https://huggingface.co/datasets/SpatialVID/SpatialVID/resolve/main/videos"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    name = f"group_{i:04d}.tar.gz"
    url = f"{base}/{name}"
    path = os.path.join(out_dir, name)
    with requests.get(url, headers=headers, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=name, position=i, leave=True) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--out_dir", type=str, default="downloads")
    parser.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [(i, args.out_dir, args.token) for i in range(args.start, args.end + 1)]

    with Pool(processes=args.workers) as pool:
        pool.map(download_one, jobs)

if __name__ == "__main__":
    main()