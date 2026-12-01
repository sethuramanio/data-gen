"""Optimized flow -> video. Videos are the only output.

Everything after decode stays on the GPU: inference, temporal smoothing,
statistics and colorization. Only uint8 RGB crosses to the host (smaller than
the float32 UV it replaces), then straight into ffmpeg.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastviz import GpuColorizer, tsmooth_gpu, read_frames_fast
from render_flow import FFmpegWriter
from memfof import MEMFOF

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--max_res", type=int, default=1280)
ap.add_argument("--process_length", type=int, default=90)
ap.add_argument("--gamma", type=float, default=0.35)
ap.add_argument("--rad_max", type=float, default=69.25)
ap.add_argument("--preset", default="veryfast")
ap.add_argument("--crf", type=int, default=16)
ap.add_argument("--fp16", action="store_true")
ap.add_argument("--side_by_side", action="store_true")
ap.add_argument("--shard_id", type=int, default=0)
ap.add_argument("--num_shards", type=int, default=1)
ap.add_argument("--tag", default="", help="suffix for tmp files so independent jobs never collide")
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--mirror_groups", action="store_true",
                help="write to <out_dir>/<parent dir name>/<stem>.mp4")
ap.add_argument("--ffmpeg", default="/home/sethu/miniconda3/bin/ffmpeg")
a = ap.parse_args()

torch.set_num_threads(a.threads)
torch.backends.cudnn.benchmark = True
# PyTorch defaults matmul TF32 OFF; on an H200 that costs ~1.3x on fp32 inference
# for precision this task does not need (flow is metric in pixels, not 1e-7).
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = a.device
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
paths = [l.strip() for l in open(a.list) if l.strip()][a.shard_id::a.num_shards]

t0 = time.perf_counter()
model = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().to(dev)
colorizer = GpuColorizer(dev)
if dev == "cuda": torch.cuda.synchronize()
T_LOAD = time.perf_counter() - t0
print(f"model load {T_LOAD:.1f}s  device={dev} fp16={a.fp16} preset={a.preset}\n", flush=True)


_QMAX = 1 << 23   # torch.quantile refuses inputs above 2**24; stay clear of it


def _q(t, q):
    """Quantile with a bounded input. Clips whose source fps lands in ~15-22.5
    get stride 1, so a long one keeps every frame and a /4 subsample can still
    exceed torch.quantile's element cap. Decimate deterministically first."""
    f = t.flatten().float()
    if f.numel() > _QMAX:
        f = f[:: (f.numel() + _QMAX - 1) // _QMAX]
    return float(torch.quantile(f, q))


@torch.inference_mode()
def flow_on_gpu(frames, fp16):
    """Streaming 3-frame windows; result stays on device as [T,H,W,2]."""
    T, H, W = frames.shape[:3]
    dst = torch.empty((T - 1, H, W, 2), device=dev, dtype=torch.float32)
    buf, cache = [], [None] * 3
    ctx = torch.autocast("cuda", dtype=torch.float16) if (fp16 and dev == "cuda") else torch.autocast("cuda", enabled=False)
    for t in range(T):
        f = torch.from_numpy(frames[t]).to(dev, non_blocking=True).permute(2, 0, 1).float().unsqueeze(0)
        if t == 0: buf.append(f)
        buf.append(f)
        if len(buf) != 3: continue
        with ctx:
            o = model(torch.stack(buf, dim=1), fmap_cache=cache)
        dst[t - 1] = o["flow"][-1][:, 1].squeeze(0).permute(1, 2, 0).float()
        cache = o["fmap_cache"]; cache.pop(0); cache.append(None)
        buf.pop(0)
    return dst


agg = {"read":0.0,"infer":0.0,"viz":0.0,"encode":0.0,"frames":0,"clips":0}
WALL0 = time.perf_counter()
print(f"{'#':>3s} {'clip':14s} {'frames':>6s} {'read':>6s} {'infer':>7s} {'viz':>6s} {'enc':>6s} {'total':>7s}")
for i, p in enumerate(paths):
    stem = Path(p).stem
    od = out / Path(p).parent.name if a.mirror_groups else out
    od.mkdir(parents=True, exist_ok=True)
    final = od / f"{stem}.mp4"; tmp = od / f"{stem}.s{a.shard_id}{a.tag}.tmp.mp4"
    if final.exists(): continue
    c0 = time.perf_counter()

    t0 = time.perf_counter()
    frames, fps = read_frames_fast(p, a.process_length, 15, a.max_res)
    t_read = time.perf_counter() - t0

    t0 = time.perf_counter()
    F = flow_on_gpu(frames, a.fp16)
    if dev == "cuda": torch.cuda.synchronize()
    t_infer = time.perf_counter() - t0

    # stats + smoothing + colour, all on device
    t0 = time.perf_counter()
    n, H, W = F.shape[:3]
    sub = F[:, ::4, ::4]                          # subsample for the noise estimate
    mag = torch.linalg.vector_norm(sub, dim=-1)
    if n > 2:
        d2 = torch.linalg.vector_norm(sub[2:] - 2*sub[1:-1] + sub[:-2], dim=-1)
        thr = _q(mag, 0.40)
        sel = d2[mag[:-2] < thr]
        noise = _q(sel, 0.90) if sel.numel() else 0.0
    else:
        noise = 0.0
    k = 1 if noise < 0.4 else (3 if noise < 1.5 else 5)
    C = colorizer(tsmooth_gpu(F, k), a.rad_max, a.gamma, 0.0)
    Cc = C.cpu().numpy()
    if dev == "cuda": torch.cuda.synchronize()
    t_viz = time.perf_counter() - t0

    t0 = time.perf_counter()
    ow = W*2 if a.side_by_side else W
    with FFmpegWriter(str(tmp), ow, H, 15, a.ffmpeg, a.crf, a.preset) as w:
        for rgb, c in zip(frames, Cc):
            w.write(np.hstack([rgb, c]) if a.side_by_side else c)
    tmp.rename(final)
    t_enc = time.perf_counter() - t0

    tot = time.perf_counter() - c0
    for kk, v in (("read",t_read),("infer",t_infer),("viz",t_viz),("encode",t_enc)): agg[kk]+=v
    agg["frames"]+=n; agg["clips"]+=1
    if not a.quiet:
        print(f"{i+1:3d} {stem[:14]:14s} {n:6d} {t_read:6.2f} {t_infer:7.2f} {t_viz:6.2f} {t_enc:6.2f} {tot:7.2f}", flush=True)
    del F, C, Cc, frames
    if dev == "cuda": torch.cuda.empty_cache()

WALL = time.perf_counter() - WALL0
f, c = agg["frames"], agg["clips"]
print(f"\n{'='*66}\nPROFILE  {c} clips, {f} frames, wall {WALL:.1f}s (+{T_LOAD:.1f}s load)")
print(f"{'stage':10s} {'total s':>9s} {'% wall':>7s} {'ms/frame':>9s}")
for k2 in ("read","infer","viz","encode"):
    print(f"{k2:10s} {agg[k2]:9.1f} {agg[k2]/WALL*100:6.1f}% {agg[k2]/f*1000:9.1f}")
acc=sum(agg[k2] for k2 in ("read","infer","viz","encode"))
print(f"{'other':10s} {WALL-acc:9.1f} {(WALL-acc)/WALL*100:6.1f}%")
print(f"{'TOTAL':10s} {WALL:9.1f} {'100.0%':>7s} {WALL/f*1000:9.1f}")
if dev=="cuda": print(f"peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
pc = WALL/c*(159/(f/c))
print(f"\n50k clips @159f: {pc:.1f} s/clip -> {50000*pc/3600:.0f} GPU-h "
      f"({50000*pc/3600/24:.1f} d) | 4 GPUs: {50000*pc/3600/4/24:.2f} d")
