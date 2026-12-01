"""Download SpatialVID groups, extract, verify, then delete the archive.

Per group: download (resumable) -> extract -> verify -> unlink the .tar.gz.
The archive is only removed after the extracted clip count is confirmed, so a
failed or partial extract always leaves the source in place. Groups run in a
small pool, which bounds peak archive space at workers x ~13 GB rather than
holding all of them at once.
"""
import argparse, os, sys, tarfile, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_download import download_one, BASE

MIN_CLIPS = 4000   # groups are nominally 5000; refuse to delete if far short


def extract(src, out_dir, strip=2):
    n = 0
    with tarfile.open(src, "r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if len(parts) <= strip:
                continue
            m.name = "/".join(parts[strip:])
            target = os.path.join(out_dir, m.name)
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tar.extract(m, out_dir, filter="data")
            n += 1
    return n


def handle(job):
    i, zip_dir, out_dir, token, retries, timeout, slot, keep = job
    name = f"group_{i:04d}"
    tgz = os.path.join(zip_dir, f"{name}.tar.gz")
    gdir = os.path.join(out_dir, name)
    t0 = time.time()

    have = len([f for f in os.listdir(gdir) if f.endswith(".mp4")]) if os.path.isdir(gdir) else 0
    if have >= MIN_CLIPS:
        if not keep and os.path.exists(tgz):
            os.unlink(tgz)
        return name, "skipped", f"already extracted ({have} clips)"

    r = download_one((i, zip_dir, token, retries, timeout, slot, BASE))
    if r[1] == "error":
        return name, "error", f"download: {r[2]}"
    dl = time.time()

    try:
        members = extract(tgz, out_dir)
    except Exception as e:
        return name, "error", f"extract: {type(e).__name__}: {e} (archive kept)"

    got = len([f for f in os.listdir(gdir) if f.endswith(".mp4")]) if os.path.isdir(gdir) else 0
    if got < MIN_CLIPS:
        return name, "error", f"only {got} clips after extract (archive kept)"

    gb = os.path.getsize(tgz) / 1e9
    if not keep:
        os.unlink(tgz)
    return name, "ok", (f"{got} clips, {members} members, {gb:.1f} GB archive "
                        f"{'kept' if keep else 'deleted'}, "
                        f"dl {dl-t0:.0f}s extract {time.time()-dl:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--zip_dir", default="spatial_vid")
    ap.add_argument("--out_dir", default="spatial_vid_extracted")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--keep_archives", action="store_true")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    a = ap.parse_args()
    if not a.token:
        sys.exit("no token: set HF_TOKEN or pass --token")

    os.makedirs(a.zip_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(i, a.zip_dir, a.out_dir, a.token, a.retries, a.timeout,
             n % a.workers, a.keep_archives)
            for n, i in enumerate(range(a.start, a.end + 1))]

    res = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(handle, jobs):
            res.append(r)
            print(f"{r[1].upper():8} {r[0]}  {r[2]}", flush=True)

    bad = [r for r in res if r[1] == "error"]
    print("=" * 70)
    print(f"{len(res)-len(bad)}/{len(res)} groups complete")
    for r in bad:
        print(f"  FAILED {r[0]}: {r[2]}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
