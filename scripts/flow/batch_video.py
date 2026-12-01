"""Flow -> video only. No raw flow persisted; single inference pass per clip.

Uses a fixed global rad_max (derived once from a calibration batch) so colours
mean the same speed across clips. Profiles every stage.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_flow import read_frames, compute_flow
from render_flow import colorize, tsmooth, FFmpegWriter
from memfof import MEMFOF

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--max_res", type=int, default=1280)
ap.add_argument("--process_length", type=int, default=90)
ap.add_argument("--gamma", type=float, default=0.35)
ap.add_argument("--rad_max", type=float, default=69.25, help="global colour scale (px/frame)")
ap.add_argument("--side_by_side", action="store_true")
ap.add_argument("--ffmpeg", default="/home/sethu/miniconda3/bin/ffmpeg")
a = ap.parse_args()

torch.set_num_threads(a.threads)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
paths = [l.strip() for l in open(a.list) if l.strip()]

t_load0 = time.perf_counter()
model = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().to(a.device)
if a.device == "cuda": torch.cuda.synchronize()
T_LOAD = time.perf_counter() - t_load0
print(f"model load {T_LOAD:.1f}s  device={a.device}\n", flush=True)

agg = {"read":0.0,"infer":0.0,"color":0.0,"encode":0.0,"frames":0,"clips":0}
rows = []
WALL0 = time.perf_counter()
print(f"{'#':>3s} {'clip':14s} {'frames':>6s} {'read':>6s} {'infer':>7s} {'ms/f':>6s} {'color':>6s} {'enc':>6s} {'total':>7s}")
for i, p in enumerate(paths):
    stem = Path(p).stem
    tmp = out / f"{stem}.tmp.mp4"; final = out / f"{stem}.mp4"
    if final.exists(): continue
    c0 = time.perf_counter()

    t0 = time.perf_counter()
    frames, fps = read_frames(p, a.process_length, 15, a.max_res)
    t_read = time.perf_counter() - t0

    t0 = time.perf_counter()
    F = compute_flow(model, frames, a.device)
    if a.device == "cuda": torch.cuda.synchronize()
    t_infer = time.perf_counter() - t0

    n = len(F); H, W = F.shape[1:3]
    mag = np.linalg.norm(F, axis=-1)
    d2 = np.linalg.norm(np.diff(F, n=2, axis=0), axis=-1)
    noise = float(np.percentile(d2[mag[:-2] < np.percentile(mag,40)], 90)) if n > 2 else 0.0
    k = 1 if noise < 0.4 else (3 if noise < 1.5 else 5)

    t0 = time.perf_counter()
    Fd = tsmooth(F, k)
    C = [colorize(f, a.rad_max, a.gamma, 0.0) for f in Fd]
    t_color = time.perf_counter() - t0

    t0 = time.perf_counter()
    ow = W*2 if a.side_by_side else W
    with FFmpegWriter(str(tmp), ow, H, 15, a.ffmpeg) as w:
        for rgb, c in zip(frames, C):
            w.write(np.hstack([rgb, c]) if a.side_by_side else c)
    tmp.rename(final)
    t_enc = time.perf_counter() - t0

    tot = time.perf_counter() - c0
    for kk, v in (("read",t_read),("infer",t_infer),("color",t_color),("encode",t_enc)): agg[kk]+=v
    agg["frames"]+=n; agg["clips"]+=1
    rows.append({"stem":stem,"n":n,"p99":float(np.percentile(mag,99)),"noise":noise,"k":k,
                 "read":t_read,"infer":t_infer,"color":t_color,"encode":t_enc,"total":tot})
    print(f"{i+1:3d} {stem[:14]:14s} {n:6d} {t_read:6.2f} {t_infer:7.2f} "
          f"{t_infer/n*1000:6.1f} {t_color:6.2f} {t_enc:6.2f} {tot:7.2f}", flush=True)
    del F, Fd, C, frames
    if a.device == "cuda": torch.cuda.empty_cache()

WALL = time.perf_counter() - WALL0
f, c = agg["frames"], agg["clips"]
print(f"\n{'='*68}\nPROFILE  {c} clips, {f} frames, wall {WALL:.1f}s (+{T_LOAD:.1f}s model load)")
print(f"{'stage':10s} {'total s':>9s} {'% wall':>7s} {'ms/frame':>9s} {'s/clip':>8s}")
for k2 in ("read","infer","color","encode"):
    print(f"{k2:10s} {agg[k2]:9.1f} {agg[k2]/WALL*100:6.1f}% {agg[k2]/f*1000:9.1f} {agg[k2]/c:8.2f}")
acc = sum(agg[k2] for k2 in ("read","infer","color","encode"))
print(f"{'other':10s} {WALL-acc:9.1f} {(WALL-acc)/WALL*100:6.1f}%")
print(f"{'TOTAL':10s} {WALL:9.1f} {'100.0%':>7s} {WALL/f*1000:9.1f} {WALL/c:8.2f}")
if a.device == "cuda":
    print(f"peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print(f"\nEXTRAPOLATION to 50k clips (mean 159 frames/clip):")
per_clip_full = WALL/c * (159/(f/c))
print(f"  {per_clip_full:.1f} s/clip -> {50000*per_clip_full/3600:.0f} GPU-hours "
      f"= {50000*per_clip_full/3600/24:.1f} GPU-days")
print(f"  on 4 GPUs: {50000*per_clip_full/3600/4/24:.2f} days")
print(json.dumps({"wall":WALL,"agg":agg,"rows":rows}), file=sys.stderr)
