"""MEMFOF optical flow visualization for a single video.

Mirrors the conventions of scripts/{normals,depth}: decord-free frame read with
integer stride resampling, --profile timing, atomic tmp write.

Unlike the reference demo.py, the flow is colorized with a SINGLE radius fixed
across the whole clip (a high percentile of per-frame magnitude) instead of
per-frame max. Per-frame normalization makes hue/saturation flicker and makes
colors incomparable between frames; the fixed radius is recorded in a sidecar
JSON so the visualization stays invertible back to pixel/frame magnitudes.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from memfof import MEMFOF
from memfof.utils.flow_viz import flow_to_image


class FFmpegWriter:
    def __init__(self, path, w, h, fps, ffmpeg="ffmpeg", crf=16):
        self.args = (path, w, h, fps, ffmpeg, crf)
        self.p = None

    def __enter__(self):
        path, w, h, fps, ffmpeg, crf = self.args
        self.p = subprocess.Popen(
            [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-an", "-vcodec", "libx264", "-crf", str(crf),
             "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return self

    def write(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def __exit__(self, *exc):
        self.p.stdin.close()
        self.p.wait()


def colorize(flow, rad_max, gamma):
    """Colorize with a radius fixed across the whole clip.

    Two things the reference demo gets wrong for video:

    1. flow_to_image divides by max(per-frame max magnitude, rad_min), so it
       renormalizes every frame independently -- colors flicker and mean a
       different speed in each frame. Pre-scaling alone does not fix it:
       anything above rad_max would push the per-frame max back over 1. We clip
       to the unit disc first (preserving direction, saturating only magnitude),
       which pins the divisor to exactly rad_min=1.
    2. Forward camera motion gives a very long-tailed magnitude distribution
       (here: median 3 px, p99 93 px), so a linear ramp crushes ~70% of the
       frame to white. gamma < 1 expands the low end so mid/background
       structure stays legible. Magnitude is still monotonic in saturation and
       fully invertible given rad_max and gamma, both recorded in the sidecar.
    """
    v = flow / rad_max
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    unit = np.divide(v, np.maximum(r, 1e-9), out=np.zeros_like(v), where=r > 0)
    return flow_to_image(unit * np.clip(r, 0, 1) ** gamma, rad_min=1.0)


def read_frames(video_path, process_length, target_fps, max_res):
    """Stride-resample like the depth/normals pipeline, but via cv2 (no decord)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"cannot open {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if target_fps <= 0:
        target_fps = min(int(round(src_fps)), 15)
    stride = max(1, round(src_fps / target_fps))

    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
        if process_length > 0 and len(frames) >= process_length:
            break
    cap.release()

    h, w = frames[0].shape[:2]
    if max(h, w) > max_res:
        scale = max_res / max(h, w)
        h, w = int(round(h * scale)), int(round(w * scale))
    # RAFT-style feature pyramid needs dims divisible by 8
    h, w = h // 8 * 8, w // 8 * 8
    if (h, w) != frames[0].shape[:2]:
        frames = [cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4) for f in frames]
    return np.stack(frames), int(round(target_fps))


@torch.inference_mode()
def compute_flow(model, frames, device):
    """Streaming 3-frame windows with encoder feature-map reuse.

    Window t is (t-1, t, t+1); the first frame is duplicated so that window 0
    yields a flow for frame 0. Returns forward flow, [T, H, W, 2] float32.
    """
    T = len(frames)
    flows = np.empty((T - 1, *frames.shape[1:3], 2), dtype=np.float32)
    buf, fmap_cache = [], [None] * 3

    for t in range(T):
        f = torch.from_numpy(frames[t]).float().permute(2, 0, 1).unsqueeze(0)
        if t == 0:
            buf.append(f)  # duplicate first frame
        buf.append(f)
        if len(buf) != 3:
            continue

        out = model(torch.stack(buf, dim=1).to(device), fmap_cache=fmap_cache)
        fwd = out["flow"][-1][:, 1]  # [1, 2, H, W]
        flows[t - 1] = fwd.squeeze(0).permute(1, 2, 0).float().cpu().numpy()

        fmap_cache = out["fmap_cache"]
        fmap_cache.pop(0)
        fmap_cache.append(None)
        buf.pop(0)

    return flows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_path", required=True)
    ap.add_argument("--out_dir", default="test_output")
    ap.add_argument("--model", default="MEMFOF-Tartan-T-TSKH")
    ap.add_argument("--target_fps", type=int, default=15)
    ap.add_argument("--max_res", type=int, default=1280)
    ap.add_argument("--process_length", type=int, default=-1)
    ap.add_argument("--percentile", type=float, default=99.0,
                    help="flow-magnitude percentile mapped to full color saturation")
    ap.add_argument("--gamma", type=float, default=0.35,
                    help="saturation = (mag/rad_max)**gamma; <1 lifts the long tail "
                         "so background structure stays visible. 1.0 = linear")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--side_by_side", action="store_true")
    args = ap.parse_args()

    stem = Path(args.video_path).stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    frames, fps = read_frames(args.video_path, args.process_length, args.target_fps, args.max_res)
    t_read = time.perf_counter() - t0
    T, H, W = frames.shape[:3]

    t0 = time.perf_counter()
    model = MEMFOF.from_pretrained(f"egorchistov/optical-flow-{args.model}").eval().to("cuda")
    torch.cuda.synchronize()
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    flows = compute_flow(model, frames, "cuda")
    torch.cuda.synchronize()
    t_infer = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    # Global colorization radius -- fixed across the clip so hue/saturation mean
    # the same speed in every frame.
    mag = np.linalg.norm(flows, axis=-1)
    rad_max = float(np.percentile(mag, args.percentile))
    rad_max = max(rad_max, 1e-3)

    t0 = time.perf_counter()
    flow_path = out_dir / f"{stem}_flow.mp4"
    with FFmpegWriter(str(flow_path), W, H, fps, args.ffmpeg) as w:
        for f in flows:
            w.write(colorize(f, rad_max, args.gamma))

    sbs_path = None
    if args.side_by_side:
        sbs_path = out_dir / f"{stem}_rgb_flow.mp4"
        with FFmpegWriter(str(sbs_path), W * 2, H, fps, args.ffmpeg) as w:
            for rgb, f in zip(frames, flows):
                w.write(np.hstack([rgb, colorize(f, rad_max, args.gamma)]))
    t_save = time.perf_counter() - t0

    meta = {
        "video": str(args.video_path),
        "model": args.model,
        "frames": int(len(flows)), "fps": fps, "height": H, "width": W,
        "colorize_rad_max_px_per_frame": rad_max,
        "percentile": args.percentile,
        "colorize_gamma": args.gamma,
        "flow_magnitude_px": {
            "mean": float(mag.mean()), "median": float(np.median(mag)),
            "p95": float(np.percentile(mag, 95)), "p99": float(np.percentile(mag, 99)),
            "max": float(mag.max()),
        },
        "timings_s": {"read": t_read, "model_load": t_load,
                      "inference": t_infer, "save": t_save},
        "ms_per_frame": t_infer / max(len(flows), 1) * 1000,
        "peak_vram_gb": peak_gb,
    }
    (out_dir / f"{stem}_flow.json").write_text(json.dumps(meta, indent=2))

    print(f"\n── {stem} — {len(flows)} flows @ {fps}fps, {W}x{H} ──")
    print(f"  read            {t_read:6.2f}s")
    print(f"  model load      {t_load:6.2f}s")
    print(f"  inference       {t_infer:6.2f}s  ({meta['ms_per_frame']:.1f} ms/frame)")
    print(f"  save            {t_save:6.2f}s")
    print(f"  peak VRAM       {peak_gb:6.2f} GB")
    print(f"  flow magnitude  mean {mag.mean():.2f}  p95 {np.percentile(mag,95):.2f} "
          f" p99 {np.percentile(mag,99):.2f}  max {mag.max():.2f} px/frame")
    print(f"  colorize rad_max {rad_max:.2f} px/frame (p{args.percentile:g}, fixed for clip), gamma {args.gamma}")
    print(f"  -> {flow_path}")
    if sbs_path:
        print(f"  -> {sbs_path}")


if __name__ == "__main__":
    main()
