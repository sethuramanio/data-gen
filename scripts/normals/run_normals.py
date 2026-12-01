import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATAGEN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "models" / "NormalCrafter"))

import argparse
import gc
import time

import cv2
import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image
from tqdm import tqdm
from diffusers import AutoencoderKLTemporalDecoder
from normalcrafter.normal_crafter_ppl import NormalCrafterPipeline
from normalcrafter.unet import DiffusersUNetSpatioTemporalConditionModelNormalCrafter
from normalcrafter.utils import vis_sequence_normal

UNET_PATH = "Yanrui95/NormalCrafter"
PRETRAIN_PATH = "stabilityai/stable-video-diffusion-img2vid-xt"
INPUT_ROOT = ROOT / "spatial_vid_extracted"
OUTPUT_ROOT = ROOT / "spatial_vid_processed" / "normals"


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pipeline():
    unet = DiffusersUNetSpatioTemporalConditionModelNormalCrafter.from_pretrained(
        UNET_PATH, subfolder="unet", low_cpu_mem_usage=True
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(UNET_PATH, subfolder="vae")
    weight_dtype = torch.float16
    unet.to(dtype=weight_dtype)
    vae.to(dtype=weight_dtype)
    pipe = NormalCrafterPipeline.from_pretrained(
        PRETRAIN_PATH,
        unet=unet,
        vae=vae,
        torch_dtype=weight_dtype,
        variant="fp16",
    )
    pipe.to("cuda")
    pipe.vae.config.force_upcast = False
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    return pipe


def read_frames_480p(video_path: str, process_length: int, target_fps: int):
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
    new_w = int(round(w * 480 / h))
    new_w = new_w if new_w % 2 == 0 else new_w + 1
    frames = [
        Image.fromarray(cv2.resize(frame, (new_w, 480), interpolation=cv2.INTER_LANCZOS4))
        for frame in raw
    ]
    return frames, target_fps


def save_normal_video(normals: np.ndarray, output_path: str, fps: int):
    vis = vis_sequence_normal(normals)
    vis = (vis * 255).clip(0, 255).astype(np.uint8)
    h, w = vis.shape[1:3]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    for frame in vis:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def save_rgb_video(frames: list, output_path: str, fps: int):
    w, h = frames[0].size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
    writer.release()


def gpu_time(fn, *args, **kwargs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - t0


def process_video(
    pipe,
    video_path: str,
    output_path: str,
    window_size: int,
    time_step_size: int,
    decode_chunk_size: int,
    process_length: int,
    target_fps: int,
    seed: int,
    profile: bool = False,
    save_rgb: bool = False,
) -> bool:
    t0 = time.perf_counter()
    frames, fps = read_frames_480p(video_path, process_length, target_fps)
    t_read = time.perf_counter() - t0

    if len(frames) < window_size:
        return False

    set_seed(seed)

    if not profile:
        with torch.inference_mode():
            result = pipe(
                frames,
                decode_chunk_size=decode_chunk_size,
                time_step_size=time_step_size,
                window_size=window_size,
            ).frames[0]
    else:
        timings = {"clip": 0.0, "vae_enc": 0.0, "unet": [], "vae_dec": 0.0}
        orig = {
            "enc_img": pipe._encode_image,
            "vae_enc": pipe.ecnode_video_vae,
            "vae_dec": pipe.decode_latents,
            "gen":     pipe.generate,
        }

        def t_enc_img(*a, **kw):
            r, t = gpu_time(orig["enc_img"], *a, **kw)
            timings["clip"] = t
            return r

        def t_vae_enc(*a, **kw):
            r, t = gpu_time(orig["vae_enc"], *a, **kw)
            timings["vae_enc"] = t
            return r

        def t_vae_dec(*a, **kw):
            r, t = gpu_time(orig["vae_dec"], *a, **kw)
            timings["vae_dec"] = t
            return r

        def t_gen(*a, **kw):
            r, t = gpu_time(orig["gen"], *a, **kw)
            timings["unet"].append(t)
            return r

        pipe._encode_image  = t_enc_img
        pipe.ecnode_video_vae = t_vae_enc
        pipe.decode_latents = t_vae_dec
        pipe.generate       = t_gen

        with torch.inference_mode():
            result = pipe(
                frames,
                decode_chunk_size=decode_chunk_size,
                time_step_size=time_step_size,
                window_size=window_size,
            ).frames[0]

        pipe._encode_image    = orig["enc_img"]
        pipe.ecnode_video_vae = orig["vae_enc"]
        pipe.decode_latents   = orig["vae_dec"]
        pipe.generate         = orig["gen"]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    save_normal_video(result, output_path, int(fps))
    t_save_normals = time.perf_counter() - t1

    t_save_rgb = 0.0
    if save_rgb:
        rgb_path = str(Path(output_path).with_name(Path(output_path).stem.replace("_normals", "") + "_rgb.mp4"))
        t2 = time.perf_counter()
        save_rgb_video(frames, rgb_path, int(fps))
        t_save_rgb = time.perf_counter() - t2

    if profile:
        n_win = len(timings["unet"])
        unet_total = sum(timings["unet"])
        unet_per = unet_total / n_win if n_win else 0
        total = t_read + timings["clip"] + timings["vae_enc"] + unet_total + timings["vae_dec"] + t_save_normals + t_save_rgb
        print(f"\n── profile: {Path(video_path).name} ({len(frames)} frames @ {fps}fps, {frames[0].size[0]}x{frames[0].size[1]}) ──")
        print(f"  frame read + resize  {t_read:6.2f}s")
        print(f"  CLIP image encode    {timings['clip']:6.2f}s")
        print(f"  VAE encode (input)   {timings['vae_enc']:6.2f}s")
        print(f"  UNet ({n_win} windows)      {unet_total:6.2f}s   ({unet_per:.2f}s/window)")
        print(f"  VAE decode (output)  {timings['vae_dec']:6.2f}s")
        print(f"  save normals         {t_save_normals:6.2f}s")
        print(f"  save rgb             {t_save_rgb:6.2f}s")
        print(f"  ─────────────────────────────")
        print(f"  TOTAL                {total:6.2f}s")

    gc.collect()
    torch.cuda.empty_cache()
    return True


def run_groups(pipe, start_group: int, end_group: int, shard_id: int = 0,
               num_shards: int = 1, **kwargs):
    total_groups = end_group - start_group + 1

    for group_idx, group_id in enumerate(range(start_group, end_group + 1)):
        group_name = f"group_{group_id:04d}"
        input_dir = INPUT_ROOT / group_name
        output_dir = OUTPUT_ROOT / group_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Only clear this shard's own stale tmp files — a bare *.tmp.mp4 glob
        # would delete work in flight in sibling shards on other GPUs.
        for tmp in output_dir.glob(f"*.s{shard_id}.tmp.mp4"):
            tmp.unlink()

        video_paths = sorted(input_dir.glob("*.mp4"))[shard_id::num_shards]
        total = len(video_paths)
        n_done = sum(1 for v in video_paths if (output_dir / v.name).exists())
        n_failed = 0
        n_processed = 0

        desc = f"[{group_idx + 1}/{total_groups}] {group_name} shard {shard_id}/{num_shards}"
        with tqdm(total=total, initial=n_done, desc=desc, unit="vid", dynamic_ncols=True) as pbar:
            for video_path in video_paths:
                output_path = output_dir / video_path.name
                if output_path.exists():
                    continue

                tmp_path = output_dir / f"{video_path.stem}.s{shard_id}.tmp.mp4"
                pbar.set_postfix_str(video_path.stem[:20], refresh=False)

                try:
                    success = process_video(pipe, str(video_path), str(tmp_path), **kwargs)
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
    parser.add_argument("--window_size", type=int, default=14)
    parser.add_argument("--time_step_size", type=int, default=14)
    parser.add_argument("--decode_chunk_size", type=int, default=14)
    parser.add_argument("--process_length", type=int, default=-1)
    parser.add_argument("--target_fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    kwargs = dict(
        window_size=args.window_size,
        time_step_size=args.time_step_size,
        decode_chunk_size=args.decode_chunk_size,
        process_length=args.process_length,
        target_fps=args.target_fps,
        seed=args.seed,
        profile=args.profile,
    )

    pipe = load_pipeline()

    if args.video_path is not None:
        stem = Path(args.video_path).stem
        output_path = args.output_path or f"./test_output/{stem}_normals.mp4"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        success = process_video(pipe, args.video_path, output_path, save_rgb=True, **kwargs)
        if not args.profile:
            print(f"Saved: {output_path}" if success else "Failed: not enough frames")
    else:
        run_groups(pipe, args.start_group, args.end_group,
                   shard_id=args.shard_id, num_shards=args.num_shards, **kwargs)


if __name__ == "__main__":
    main()
