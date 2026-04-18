import argparse
import os
import tarfile
from multiprocessing import Pool

def extract_one(args):
    src, out_dir = args
    with tarfile.open(src, "r:gz") as tar:
        tar.extractall(path=out_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = [os.path.join(args.input_dir, f) for f in os.listdir(args.input_dir) if f.endswith(".tar.gz")]
    jobs = [(f, args.output_dir) for f in files]

    with Pool(processes=args.workers) as pool:
        pool.map(extract_one, jobs)

if __name__ == "__main__":
    main()