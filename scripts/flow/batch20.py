"""Compute flow for a list of clips, derive ONE global colour scale across all
of them, then render. Global rad_max is what makes colours comparable between
clips; per-clip auto-scaling makes the same hue mean a 20x different speed."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_flow import read_frames, compute_flow
from render_flow import colorize, tsmooth, flicker, FFmpegWriter
from memfof import MEMFOF

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out_dir", default="test_output/batch20")
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=28)
ap.add_argument("--max_res", type=int, default=1280)
ap.add_argument("--process_length", type=int, default=90)
ap.add_argument("--gamma", type=float, default=0.35)
ap.add_argument("--ffmpeg", default="/home/sethu/miniconda3/bin/ffmpeg")
a = ap.parse_args()

torch.set_num_threads(a.threads)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
paths = [l.strip() for l in open(a.list) if l.strip()]
model = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().to(a.device)

# ---- pass 1: compute + persist raw flow, collect stats ----
stats = []
for i, p in enumerate(paths):
    stem = Path(p).stem
    npy = out / f"{stem}.npy"
    if npy.exists():
        F = np.load(npy).astype(np.float32)
    else:
        t0 = time.perf_counter()
        frames, fps = read_frames(p, a.process_length, 15, a.max_res)
        F = compute_flow(model, frames, a.device)
        np.save(npy, F.astype(np.float16))
        np.save(out / f"{stem}_rgb.npy", frames[:len(F)])
        print(f"[{i+1}/{len(paths)}] {stem[:12]} {len(F)}f {time.perf_counter()-t0:.0f}s", flush=True)
    mag = np.linalg.norm(F, axis=-1)
    d2 = np.linalg.norm(np.diff(F, n=2, axis=0), axis=-1)
    slow = mag[:-2] < np.percentile(mag, 40)
    stats.append({"stem": stem, "src": p, "n": int(len(F)),
                  "med": float(np.median(mag)), "p99": float(np.percentile(mag, 99)),
                  "mean": float(mag.mean()), "max": float(mag.max()),
                  "noise": float(np.percentile(d2[slow], 90))})
    del F

# ---- global colour scale: p99 pooled across clips ----
GLOBAL_RAD = float(np.percentile([s["p99"] for s in stats], 75))
json.dump({"global_rad_max": GLOBAL_RAD, "gamma": a.gamma, "clips": stats},
          open(out / "stats.json", "w"), indent=1)
print(f"\nGLOBAL rad_max = {GLOBAL_RAD:.2f} px  (p75 of per-clip p99)")
print(f"per-clip p99 range {min(s['p99'] for s in stats):.1f} .. {max(s['p99'] for s in stats):.1f} px\n")

# ---- pass 2: render with global scale, per-clip adaptive smoothing ----
print(f"{'clip':14s} {'med':>6s} {'p99':>7s} {'noise':>6s} {'k':>2s} {'flicker':>8s}")
for s in stats:
    F = np.load(out / f"{s['stem']}.npy").astype(np.float32)
    RGB = np.load(out / f"{s['stem']}_rgb.npy")
    # smoothing width from THIS clip's measured noise, not a constant
    k = 1 if s["noise"] < 0.4 else (3 if s["noise"] < 1.5 else 5)
    Fd = tsmooth(F, k)
    H, W = F.shape[1:3]
    with FFmpegWriter(str(out / f"{s['stem']}_rgb_flow.mp4"), W*2, H, 15, a.ffmpeg) as w:
        for rgb, f in zip(RGB, Fd):
            w.write(np.hstack([rgb, colorize(f, GLOBAL_RAD, a.gamma, 0.0)]))
    C = np.stack([colorize(f, GLOBAL_RAD, a.gamma, 0.0) for f in Fd[:40]])
    s["tsmooth"] = k; s["flicker"] = flicker(C)
    print(f"{s['stem'][:14]:14s} {s['med']:6.2f} {s['p99']:7.2f} {s['noise']:6.2f} {k:2d} {s['flicker']:8.2f}", flush=True)
    del F, RGB, Fd, C
json.dump({"global_rad_max": GLOBAL_RAD, "gamma": a.gamma, "clips": stats},
          open(out / "stats.json", "w"), indent=1)
print("\ndone ->", out)
