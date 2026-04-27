import argparse
import os
import tarfile
from multiprocessing import Pool

def extract_one(args):
    src, out_dir = args
    try:
        with tarfile.open(src, "r:gz") as tar:
            tar.extractall(path=out_dir, filter="data")
        return (src, None)
    except (EOFError, tarfile.TarError, OSError) as e:
        return (src, str(e))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(args.input_dir) if f.endswith(".tar.gz"))
    jobs = [(os.path.join(args.input_dir, f), args.output_dir) for f in files]

    with Pool(processes=args.workers) as pool:
        results = pool.map(extract_one, jobs)

    failed = [(src, err) for src, err in results if err is not None]
    if failed:
        print(f"\n{len(failed)} file(s) failed to extract (corrupt/truncated):")
        for src, err in failed:
            print(f"  {os.path.basename(src)}: {err}")
        print("\nRe-download these files and retry.")
    else:
        print(f"All {len(jobs)} archives extracted successfully.")

if __name__ == "__main__":
    main()
