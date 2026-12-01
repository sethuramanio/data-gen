import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATAGEN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "models" / "VideoDepthAnything"))

import argparse
import gc
import time

import cv2
import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

from video_depth_anything.video_depth import VideoDepthAnything

CHECKPOINT_DIR = ROOT / "models" / "VideoDepthAnything" / "checkpoints"
INPUT_ROOT = ROOT / "spatial_vid_extracted"
OUTPUT_ROOT = ROOT / "spatial_vid_processed" / "depth"

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def load_model(encoder: str):
    checkpoint = CHECKPOINT_DIR / f"video_depth_anything_{encoder}.pth"
    model = VideoDepthAnything(**MODEL_CONFIGS[encoder])
    model.load_state_dict(torch.load(str(checkpoint), map_location="cpu"), strict=True)
    return model.to("cuda").eval()


def read_frames(video_path: str, process_length: int, target_fps: int, max_res: int):
    vr = VideoReader(video_path, ctx=cpu(0))
    src_fps = vr.get_avg_fps()
    if target_fps <= 0:
        target_fps = min(int(round(src_fps)), 15)
    stride = max(1, round(src_fps / target_fps))
    frames_idx = list(range(0, len(vr), stride))
    if process_length > 0:
        frames_idx = frames_idx[:process_length]
    raw = vr.get_batch(frames_idx).asnumpy()
    h, w = raw.shape[1:3]
    if max(h, w) > max_res:
        scale = max_res / max(h, w)
        new_h = int(round(h * scale))
        new_w = int(round(w * scale))
        new_h = new_h if new_h % 2 == 0 else new_h + 1
        new_w = new_w if new_w % 2 == 0 else new_w + 1
        raw = np.stack([
            cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            for frame in raw
        ])
    return raw, target_fps


def save_depth_video(depths: np.ndarray, output_path: str, fps: int):
    d_min, d_max = depths.min(), depths.max()
    if d_max > d_min:
        normalized = ((depths - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(depths, dtype=np.uint8)
    h, w = normalized.shape[1:3]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    for frame in normalized:
        writer.write(cv2.applyColorMap(frame, cv2.COLORMAP_TURBO))
    writer.release()


def gpu_time(fn, *args, **kwargs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - t0


def process_video(
    model,
    video_path: str,
    output_path: str,
    input_size: int,
    max_res: int,
    process_length: int,
    target_fps: int,
    profile: bool = False,
) -> bool:
    t0 = time.perf_counter()
    frames, fps = read_frames(video_path, process_length, target_fps, max_res)
    t_read = time.perf_counter() - t0

    if len(frames) == 0:
        return False

    with torch.inference_mode():
        if profile:
            (depths, _), t_infer = gpu_time(
                model.infer_video_depth, frames, fps,
                input_size=input_size, device="cuda", fp32=False,
            )
        else:
            depths, _ = model.infer_video_depth(
                frames, fps, input_size=input_size, device="cuda", fp32=False,
            )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    save_depth_video(depths, output_path, int(fps))
    t_save = time.perf_counter() - t1

    if profile:
        h, w = frames.shape[1:3]
        total = t_read + t_infer + t_save
        print(f"\n── profile: {Path(video_path).name} ({len(frames)} frames @ {fps}fps, {w}x{h}) ──")
        print(f"  frame read + resize  {t_read:6.2f}s")
        print(f"  model inference      {t_infer:6.2f}s   ({t_infer / len(frames) * 1000:.1f}ms/frame)")
        print(f"  save depth video     {t_save:6.2f}s")
        print(f"  ─────────────────────────────")
        print(f"  TOTAL                {total:6.2f}s")

    gc.collect()
    torch.cuda.empty_cache()
    return True


def run_groups(model, start_group: int, end_group: int, **kwargs):
    total_groups = end_group - start_group + 1

    for group_idx, group_id in enumerate(range(start_group, end_group + 1)):
        group_name = f"group_{group_id:04d}"
        input_dir = INPUT_ROOT / group_name
        output_dir = OUTPUT_ROOT / group_name
        output_dir.mkdir(parents=True, exist_ok=True)

        for tmp in output_dir.glob("*.tmp.mp4"):
            tmp.unlink()

        video_paths = sorted(input_dir.glob("*.mp4"))
        total = len(video_paths)
        n_done = sum(1 for v in video_paths if (output_dir / v.name).exists())
        n_failed = 0
        n_processed = 0

        desc = f"[{group_idx + 1}/{total_groups}] {group_name}"
        with tqdm(total=total, initial=n_done, desc=desc, unit="vid", dynamic_ncols=True) as pbar:
            for video_path in video_paths:
                output_path = output_dir / video_path.name
                if output_path.exists():
                    continue

                tmp_path = output_dir / (video_path.stem + ".tmp.mp4")
                pbar.set_postfix_str(video_path.stem[:20], refresh=False)

                try:
                    success = process_video(model, str(video_path), str(tmp_path), **kwargs)
                    if success and tmp_path.exists():
                        tmp_path.rename(output_path)
                        n_processed += 1
                    elif tmp_path.exists():
                        tmp_path.unlink()
                except Exception as e:
                    tqdm.write(f"FAILED {video_path.name}: {e}")
                    if tmp_path.exists():
                        tmp_path.unlink()
                    n_failed += 1

                pbar.update(1)

        tqdm.write(
            f"{group_name} done — processed: {n_processed}, skipped: {n_done}, failed: {n_failed}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--start_group", type=int, default=1)
    parser.add_argument("--end_group", type=int, default=10)
    parser.add_argument("--encoder", type=str, default="vitl", choices=["vits", "vitb", "vitl"])
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--max_res", type=int, default=1280)
    parser.add_argument("--process_length", type=int, default=-1)
    parser.add_argument("--target_fps", type=int, default=15)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    kwargs = dict(
        input_size=args.input_size,
        max_res=args.max_res,
        process_length=args.process_length,
        target_fps=args.target_fps,
        profile=args.profile,
    )

    model = load_model(args.encoder)

    if args.video_path is not None:
        stem = Path(args.video_path).stem
        output_path = args.output_path or f"./test_output/{stem}_depth.mp4"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        success = process_video(model, args.video_path, output_path, **kwargs)
        if not args.profile:
            print(f"Saved: {output_path}" if success else "Failed: no frames")
    else:
        run_groups(model, args.start_group, args.end_group, **kwargs)


if __name__ == "__main__":
    main()
