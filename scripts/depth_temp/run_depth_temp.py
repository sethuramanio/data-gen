import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*resume_download.*")
warnings.filterwarnings("ignore", message=".*kernel version.*")

sys.path.insert(0, "/data/plan_lab/data-gen/models/DVD") ## TODO: change to dynamic path

import contextlib
import logging
import os

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.file_download").setLevel(logging.ERROR)
logging.getLogger("accelerate").setLevel(logging.ERROR)


@contextlib.contextmanager
def _silence_stdout():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull):
            yield


import argparse
import gc
import time
from pathlib import Path
import torch.multiprocessing as mp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from decord import VideoReader, cpu
from omegaconf import OmegaConf
from safetensors.torch import load_file
from tqdm import tqdm

CKPT_DIR = Path("/data/plan_lab/data-gen/models/DVD/ckpt")
INPUT_ROOT = Path("/data/plan_lab/data-gen/spatial_vid_extracted/SpatialVID/videos") ## TODO: change to dynamic path
OUTPUT_ROOT = Path("/data/plan_lab/data-gen/spatial_vid_processed/depth_temp")


MERGED_DIT_PATH = CKPT_DIR / "model_merged_dit.safetensors"


def _save_merged_weights(dit_model, path):
    """Strip LoRA structure and save only the merged base weights."""
    from safetensors.torch import save_file as _save_file
    merged_sd = {}
    for key, val in dit_model.state_dict().items():
        if ".base_layer." in key:
            # LoRA-wrapped linear: base_layer.weight -> weight
            merged_sd[key.replace(".base_layer.", ".")] = val.contiguous()
        elif "lora_A" in key or "lora_B" in key:
            pass  # discard LoRA matrices, already absorbed into base
        else:
            merged_sd[key] = val.contiguous()
    _save_file(merged_sd, str(path))


def load_model(quiet=False, profile=False):
    from safetensors.torch import save_file as _save_file  # noqa (imported for save path)
    from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
    yaml_args = OmegaConf.load(str(CKPT_DIR / "model_config.yaml"))
    use_merged = MERGED_DIT_PATH.exists()
    ctx = _silence_stdout() if quiet else contextlib.nullcontext()

    t0 = time.perf_counter()
    with ctx:
        accelerator = Accelerator()
        model = WanTrainingModule(
            accelerator=accelerator,
            model_id_with_origin_paths=yaml_args.model_id_with_origin_paths,
            trainable_models=None,
            use_gradient_checkpointing=False,
            lora_rank=yaml_args.lora_rank,
            lora_base_model=None if use_merged else yaml_args.lora_base_model,
            args=yaml_args,
        )
    t_init = time.perf_counter() - t0

    t1 = time.perf_counter()
    if use_merged:
        dit_sd = load_file(str(MERGED_DIT_PATH), device="cpu")
    else:
        state_dict = load_file(str(CKPT_DIR / "model.safetensors"), device="cpu")
        dit_sd = {k.replace("pipe.dit.", ""): v for k, v in state_dict.items() if "pipe.dit." in k}
    model.pipe.dit.load_state_dict(dit_sd, strict=True)
    t_weights = time.perf_counter() - t1

    t_lora = 0.0
    if not use_merged:
        t2 = time.perf_counter()
        model.merge_lora_layer()
        t_lora = time.perf_counter() - t2
        print(f"Saving merged weights to {MERGED_DIT_PATH} (skipped on future runs)...")
        _save_merged_weights(model.pipe.dit, MERGED_DIT_PATH)

    t3 = time.perf_counter()
    model = model.to("cuda")
    torch.cuda.synchronize()
    t_cuda = time.perf_counter() - t3

    if profile:
        total = t_init + t_weights + t_lora + t_cuda
        label = "model load (pre-merged)" if use_merged else "model load (first run — caching)"
        print(f"\n── {label}: {total:.1f}s total ──")
        print(f"  init (accel + pipe)  {t_init:5.1f}s")
        print(f"  load weights         {t_weights:5.1f}s")
        if not use_merged:
            print(f"  merge + save lora    {t_lora:5.1f}s")
        print(f"  move to cuda         {t_cuda:5.1f}s")

    return model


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
        h = int(round(h * scale))
        w = int(round(w * scale))
    h = (h + 15) // 16 * 16
    w = (w + 15) // 16 * 16

    if h != raw.shape[1] or w != raw.shape[2]:
        raw = np.stack([
            cv2.resize(frame, (w, h), interpolation=cv2.INTER_LANCZOS4)
            for frame in raw
        ])

    tensor = torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255.0
    tensor = tensor.unsqueeze(0)
    return tensor, int(round(target_fps))


def pad_time_mod4(video_tensor):
    B, T, C, H, W = video_tensor.shape
    remainder = T % 4
    if remainder != 1:
        pad_len = (4 - remainder + 1) % 4
        pad_frames = video_tensor[:, -1:].repeat(1, pad_len, 1, 1, 1)
        video_tensor = torch.cat([video_tensor, pad_frames], dim=1)
    return video_tensor, T


def get_window_index(T, window_size, overlap):
    if T <= window_size:
        return [(0, T)]
    res = [(0, window_size)]
    start = window_size - overlap
    while start < T:
        end = start + window_size
        if end < T:
            res.append((start, end))
            start += window_size - overlap
        else:
            start = max(0, T - window_size)
            res.append((start, T))
            break
    return res


def compute_scale_and_shift(curr, ref):
    a_00 = np.sum(curr * curr)
    a_01 = np.sum(curr)
    a_11 = curr.size
    b_0 = np.sum(curr * ref)
    b_1 = np.sum(ref)
    det = a_00 * a_11 - a_01 * a_01
    if det != 0:
        scale = (a_11 * b_0 - a_01 * b_1) / det
        shift = (-a_01 * b_0 + a_00 * b_1) / det
    else:
        scale, shift = 1.0, 0.0
    return scale, shift


def generate_depth_sliced(model, input_rgb, window_size, overlap):
    B, T, C, H, W = input_rgb.shape
    windows = get_window_index(T, window_size, overlap)
    depth_res_list = []

    for start, end in tqdm(windows, desc="windows", leave=False):
        slc, origin_T = pad_time_mod4(input_rgb[:, start:end])
        slc_T = slc.shape[1]
        slc_H, slc_W = slc.shape[-2], slc.shape[-1]

        outputs = model.pipe(
            prompt=[""] * B,
            negative_prompt=[""] * B,
            mode=model.args.mode,
            height=slc_H,
            width=slc_W,
            num_frames=slc_T,
            batch_size=B,
            input_image=slc[:, 0],
            extra_images=slc,
            extra_image_frame_index=torch.ones([B, slc_T]).to(model.pipe.device),
            input_video=slc,
            cfg_scale=1,
            seed=0,
            tiled=False,
            denoise_step=model.args.denoise_step,
        )
        depth_res_list.append(outputs["depth"][:, :origin_T])

    depth_aligned = None
    prev_end = None

    for i, ((start, end), d) in enumerate(zip(windows, depth_res_list)):
        if i == 0:
            depth_aligned = d
            prev_end = end
            continue

        real_overlap = prev_end - start
        if real_overlap > 0:
            ref = depth_aligned[:, -real_overlap:]
            cur = d[:, :real_overlap]
            scale, shift = compute_scale_and_shift(cur, ref)
            scale = np.clip(scale, 0.7, 1.5)
            aligned = np.maximum(d * scale + shift, 0)
            alpha = np.linspace(0, 1, real_overlap, dtype=np.float32).reshape(1, real_overlap, 1, 1, 1)
            blended = (1 - alpha) * ref + alpha * aligned[:, :real_overlap]
            depth_aligned = np.concatenate(
                [depth_aligned[:, :-real_overlap], blended, aligned[:, real_overlap:]], axis=1
            )
        else:
            depth_aligned = np.concatenate([depth_aligned, d], axis=1)
        prev_end = end

    return depth_aligned[:, :T]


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
    max_res: int,
    process_length: int,
    target_fps: int,
    window_size: int,
    overlap: int,
    profile: bool = False,
) -> bool:
    t0 = time.perf_counter()
    tensor, fps = read_frames(video_path, process_length, target_fps, max_res)
    t_read = time.perf_counter() - t0

    if tensor.shape[1] == 0:
        return False

    tensor = tensor.cuda()

    with torch.inference_mode():
        if profile:
            depths_batch, t_infer = gpu_time(
                generate_depth_sliced, model, tensor, window_size, overlap
            )
        else:
            depths_batch = generate_depth_sliced(model, tensor, window_size, overlap)

    depths = depths_batch[0, ..., 0]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    save_depth_video(depths, output_path, fps)
    t_save = time.perf_counter() - t1

    if profile:
        T, H, W = depths.shape
        total = t_read + t_infer + t_save
        print(f"\n── profile: {Path(video_path).name} ({T} frames @ {fps}fps, {W}x{H}) ──")
        print(f"  frame read + resize  {t_read:6.2f}s")
        print(f"  model inference      {t_infer:6.2f}s   ({t_infer / T * 1000:.1f}ms/frame)")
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


def _worker(rank, gpu_id, jobs, kwargs):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(29500 + rank)
    model = load_model(quiet=True)
    worker_kwargs = {**kwargs, "profile": False}

    for video_path, output_path, tmp_path in tqdm(jobs, desc=f"GPU{gpu_id}[w{rank}]", position=rank, leave=True):
        if Path(output_path).exists():
            continue
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            success = process_video(model, video_path, tmp_path, **worker_kwargs)
            if success and Path(tmp_path).exists():
                Path(tmp_path).rename(Path(output_path))
        except Exception as e:
            tqdm.write(f"[GPU{gpu_id}] FAILED {Path(video_path).name}: {e}")
            if Path(tmp_path).exists():
                Path(tmp_path).unlink()

    gc.collect()
    torch.cuda.empty_cache()


def run_groups_multi(start_group, end_group, num_gpus, videos_per_gpu, **kwargs):
    all_jobs = []
    for group_id in range(start_group, end_group + 1):
        group_name = f"group_{group_id:04d}"
        input_dir = INPUT_ROOT / group_name
        output_dir = OUTPUT_ROOT / group_name
        output_dir.mkdir(parents=True, exist_ok=True)
        for tmp in output_dir.glob("*.tmp.mp4"):
            tmp.unlink()
        for video_path in sorted(input_dir.glob("*.mp4")):
            output_path = output_dir / video_path.name
            if output_path.exists():
                continue
            tmp_path = output_dir / (video_path.stem + ".tmp.mp4")
            all_jobs.append((str(video_path), str(output_path), str(tmp_path)))

    if not all_jobs:
        print("Nothing to process.")
        return

    num_workers = num_gpus * videos_per_gpu
    chunks = [all_jobs[i::num_workers] for i in range(num_workers)]
    print(f"Spawning {num_workers} worker(s) — {num_gpus} GPU(s) × {videos_per_gpu}/GPU, {len(all_jobs)} videos total")

    ctx = mp.get_context("spawn")
    procs = []
    for rank, chunk in enumerate(chunks):
        gpu_id = rank % num_gpus
        p = ctx.Process(target=_worker, args=(rank, gpu_id, chunk, kwargs))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--start_group", type=int, default=1)
    parser.add_argument("--end_group", type=int, default=10)
    parser.add_argument("--max_res", type=int, default=640)
    parser.add_argument("--process_length", type=int, default=-1)
    parser.add_argument("--target_fps", type=int, default=15)
    parser.add_argument("--window_size", type=int, default=81)
    parser.add_argument("--overlap", type=int, default=21)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="suppress model loading output")
    parser.add_argument("--compile", action="store_true", help="torch.compile the DiT (slow first run, faster batch)")
    parser.add_argument("--num_gpus", type=int, default=torch.cuda.device_count(), help="number of GPUs to use")
    parser.add_argument("--videos_per_gpu", type=int, default=1, help="parallel video workers per GPU (increase only if VRAM allows)")
    args = parser.parse_args()

    kwargs = dict(
        max_res=args.max_res,
        process_length=args.process_length,
        target_fps=args.target_fps,
        window_size=args.window_size,
        overlap=args.overlap,
        profile=args.profile,
    )

    use_multi = args.video_path is None and (args.num_gpus > 1 or args.videos_per_gpu > 1)

    if args.video_path is not None or not use_multi:
        model = load_model(quiet=args.quiet, profile=args.profile)
        if args.compile:
            print("Compiling DiT with torch.compile (first inference will be slow)...")
            import importlib
            dynamo = importlib.import_module("torch._dynamo")
            dynamo.config.suppress_errors = True
            model.pipe.dit = torch.compile(model.pipe.dit, dynamic=True)

    if args.video_path is not None:
        stem = Path(args.video_path).stem
        output_path = args.output_path or f"./test_output/{stem}_depth_dvd.mp4"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        success = process_video(model, args.video_path, output_path, **kwargs)
        if not args.profile:
            print(f"Saved: {output_path}" if success else "Failed: no frames")
    elif use_multi:
        run_groups_multi(args.start_group, args.end_group, args.num_gpus, args.videos_per_gpu, **kwargs)
    else:
        run_groups(model, args.start_group, args.end_group, **kwargs)


if __name__ == "__main__":
    main()
