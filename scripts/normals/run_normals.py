import sys
sys.path.insert(0, "/data/plan_lab/data-gen/models/NormalCrafter")

import argparse
import gc
import os
import time
import multiprocessing as mp
from pathlib import Path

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
INPUT_ROOT = Path("/data/plan_lab/data-gen/spatial_vid_extracted/SpatialVID/videos")
OUTPUT_ROOT = Path("/data/plan_lab/data-gen/spatial_vid_processed/normals")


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
    save_npy: bool = False,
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

    if save_npy:
        np.save(str(Path(output_path).with_suffix(".npy")), result)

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


def worker_fn(gpu_id: int, task_queue: mp.Queue, done_counter, lock, kwargs: dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    pipe = load_pipeline()
    while True:
        item = task_queue.get()
        if item is None:
            break
        video_path, output_path = item
        tmp_path = str(Path(output_path).parent / (Path(output_path).stem + ".tmp.mp4"))
        tmp_npy_path = str(Path(output_path).parent / (Path(output_path).stem + ".tmp.npy"))
        npy_path = str(Path(output_path).with_suffix(".npy"))
        try:
            success = process_video(pipe, video_path, tmp_path, **kwargs)
            if success and Path(tmp_path).exists():
                Path(tmp_path).rename(output_path)
            if success and Path(tmp_npy_path).exists():
                Path(tmp_npy_path).rename(npy_path)
        except Exception as e:
            import traceback
            msg = f"FAILED {Path(video_path).name} (gpu {gpu_id}): {e}\n{traceback.format_exc()}"
            print(msg, flush=True, file=sys.stderr)
            if Path(tmp_path).exists():
                Path(tmp_path).unlink()
            if Path(tmp_npy_path).exists():
                Path(tmp_npy_path).unlink()
        with lock:
            done_counter.value += 1


def run_groups(start_group: int, end_group: int, videos_per_gpu: int = 1, **kwargs):
    tasks = []
    for group_id in range(start_group, end_group + 1):
        group_name = f"group_{group_id:04d}"
        input_dir = INPUT_ROOT / group_name
        output_dir = OUTPUT_ROOT / group_name
        output_dir.mkdir(parents=True, exist_ok=True)
        for tmp in output_dir.glob("*.tmp.mp4"):
            tmp.unlink()
        for tmp in output_dir.glob("*.tmp.npy"):
            tmp.unlink()
        for video_path in sorted(input_dir.glob("*.mp4")):
            output_path = output_dir / video_path.name
            if not output_path.exists():
                tasks.append((str(video_path), str(output_path)))

    if not tasks:
        print("Nothing to process.")
        return

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs found.")
    num_workers = num_gpus * videos_per_gpu
    print(f"{num_gpus} GPU(s) × {videos_per_gpu} worker(s)/GPU = {num_workers} workers, {len(tasks)} videos pending")

    ctx = mp.get_context("spawn")

    task_queue = ctx.Queue()
    for t in tasks:
        task_queue.put(t)
    for _ in range(num_workers):
        task_queue.put(None)  # one sentinel per worker

    done_counter = ctx.Value("i", 0)
    lock = ctx.Lock()
    procs = []
    for i in range(num_workers):
        gpu_id = i % num_gpus
        p = ctx.Process(target=worker_fn, args=(gpu_id, task_queue, done_counter, lock, kwargs))
        p.start()
        procs.append(p)

    with tqdm(total=len(tasks), desc="normals", unit="vid", dynamic_ncols=True) as pbar:
        prev = 0
        while any(p.is_alive() for p in procs):
            cur = done_counter.value
            if cur > prev:
                pbar.update(cur - prev)
                prev = cur
            time.sleep(0.5)
        pbar.update(done_counter.value - prev)

    for p in procs:
        p.join()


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
    parser.add_argument("--save_npy", action="store_true")
    parser.add_argument("--videos_per_gpu", type=int, default=1,
                        help="number of concurrent worker processes per GPU")
    args = parser.parse_args()

    kwargs = dict(
        window_size=args.window_size,
        time_step_size=args.time_step_size,
        decode_chunk_size=args.decode_chunk_size,
        process_length=args.process_length,
        target_fps=args.target_fps,
        seed=args.seed,
        profile=args.profile,
        save_npy=args.save_npy,
    )

    if args.video_path is not None:
        pipe = load_pipeline()
        stem = Path(args.video_path).stem
        output_path = args.output_path or f"./test_output/{stem}_normals.mp4"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        success = process_video(pipe, args.video_path, output_path, save_rgb=True, **kwargs)
        if not args.profile:
            print(f"Saved: {output_path}" if success else "Failed: not enough frames")
    else:
        run_groups(args.start_group, args.end_group, videos_per_gpu=args.videos_per_gpu, **kwargs)


if __name__ == "__main__":
    main()
