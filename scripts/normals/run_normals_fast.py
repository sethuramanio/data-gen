"""NormalCrafter surface normals -- optimized batch runner.

Differences from run_normals.py, each measured on an H200:

  torch.compile(vae.decoder)  VAE decode is 43% of the pipeline (14.4s of 33s);
                              compiling it alone is 1.62x end-to-end. Nothing
                              else moved the needle -- bigger decode_chunk_size
                              is +4% at best and crashes at 128, channels_last
                              is inapplicable (rank-5 tensors), and TF32 does
                              nothing because the model is already fp16.

  time_step_size=10           The old default (== window_size) silently disabled
                              NormalCrafter's cross-window conditioning: the
                              pipeline skips to_replace_latents when
                              time_step_size == window_size, so every 14-frame
                              window was denoised independently and seams
                              flickered. 10 restores the 4-frame overlap and the
                              linear merge, at ~40% more windows.

  ffmpeg libx264              replaces cv2 VideoWriter/mp4v (2.9s -> ~1s/clip).

Peak VRAM is ~61 GB, so 2 workers/GPU is the ceiling on a 140 GB card.
"""
import argparse, gc, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("DATAGEN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "models" / "NormalCrafter"))

import cv2, numpy as np, torch
import torch._dynamo   # module level: a local import would shadow `torch` in load_pipeline
from decord import VideoReader, cpu
from PIL import Image
from tqdm import tqdm
from diffusers import AutoencoderKLTemporalDecoder
from normalcrafter.normal_crafter_ppl import NormalCrafterPipeline
from normalcrafter.unet import DiffusersUNetSpatioTemporalConditionModelNormalCrafter
from normalcrafter.utils import vis_sequence_normal

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

UNET_PATH = "Yanrui95/NormalCrafter"
PRETRAIN_PATH = "stabilityai/stable-video-diffusion-img2vid-xt"
INPUT_ROOT = ROOT / "spatial_vid_extracted"
OUTPUT_ROOT = ROOT / "spatial_vid_processed" / "normals"
FFMPEG = os.environ.get("FFMPEG_BIN", "/home/sethu/miniconda3/bin/ffmpeg")


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pipeline(compile_vae=True):
    unet = DiffusersUNetSpatioTemporalConditionModelNormalCrafter.from_pretrained(
        UNET_PATH, subfolder="unet", low_cpu_mem_usage=True)
    vae = AutoencoderKLTemporalDecoder.from_pretrained(UNET_PATH, subfolder="vae")
    unet.to(dtype=torch.float16); vae.to(dtype=torch.float16)
    pipe = NormalCrafterPipeline.from_pretrained(
        PRETRAIN_PATH, unet=unet, vae=vae, torch_dtype=torch.float16, variant="fp16")
    pipe.to("cuda")
    pipe.vae.config.force_upcast = False
    try: pipe.enable_xformers_memory_efficient_attention()
    except Exception: pass
    if compile_vae:
        torch._dynamo.config.suppress_errors = True
        # dynamic=True is essential, not cosmetic: clip lengths vary, so the
        # last decode chunk has a varying batch dim. With dynamic=False that
        # retriggers a full compile per new size -- 36 recompiles in one worker,
        # a 10x slowdown. mode="default" reaches the same steady speed as
        # max-autotune (17.3 vs 17.0 s/clip) for 176s of compile instead of 822s.
        pipe.vae.decoder = torch.compile(pipe.vae.decoder, mode="default", dynamic=True)
    return pipe


def read_frames_480p(video_path, process_length, target_fps):
    vr = VideoReader(video_path, ctx=cpu(0))
    src_fps = vr.get_avg_fps()
    if target_fps <= 0:
        target_fps = min(int(round(src_fps)), 15)
    stride = max(1, round(src_fps / target_fps))
    idx = list(range(0, len(vr), stride))
    if process_length > 0: idx = idx[:process_length]
    raw = vr.get_batch(idx).asnumpy()
    h, w = raw.shape[1:3]
    nw = int(round(w * 480 / h)); nw = nw if nw % 2 == 0 else nw + 1
    return [Image.fromarray(cv2.resize(f, (nw, 480), interpolation=cv2.INTER_LANCZOS4))
            for f in raw], target_fps


def write_video(frames_u8, path, fps, crf=16, preset="veryfast"):
    h, w = frames_u8.shape[1:3]
    p = subprocess.Popen(
        [FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(int(fps)), "-i", "-", "-an", "-vcodec", "libx264",
         "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in frames_u8:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close(); p.wait()


def process_video(pipe, src, dst, window_size, time_step_size, decode_chunk_size,
                  process_length, target_fps, seed):
    frames, fps = read_frames_480p(src, process_length, target_fps)
    if len(frames) < window_size:
        return False
    set_seed(seed)
    with torch.inference_mode():
        res = pipe(frames, decode_chunk_size=decode_chunk_size,
                   time_step_size=time_step_size, window_size=window_size).frames[0]
    vis = (vis_sequence_normal(res) * 255).clip(0, 255).astype(np.uint8)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    write_video(vis, dst, fps)
    del res, vis, frames
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start_group", type=int, required=True)
    ap.add_argument("--end_group", type=int, required=True)
    ap.add_argument("--window_size", type=int, default=14)
    ap.add_argument("--time_step_size", type=int, default=10)   # 10 != 14 -> overlap ON
    ap.add_argument("--decode_chunk_size", type=int, default=14)
    ap.add_argument("--process_length", type=int, default=-1)
    ap.add_argument("--target_fps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--no_compile", action="store_true")
    a = ap.parse_args()

    pipe = load_pipeline(compile_vae=not a.no_compile)
    kw = dict(window_size=a.window_size, time_step_size=a.time_step_size,
              decode_chunk_size=a.decode_chunk_size, process_length=a.process_length,
              target_fps=a.target_fps, seed=a.seed)

    for gid in range(a.start_group, a.end_group + 1):
        gname = f"group_{gid:04d}"
        idir, odir = INPUT_ROOT / gname, OUTPUT_ROOT / gname
        odir.mkdir(parents=True, exist_ok=True)
        for t in odir.glob(f"*.s{a.shard_id}.tmp.mp4"):
            t.unlink()
        vids = sorted(idir.glob("*.mp4"))[a.shard_id::a.num_shards]
        done = skipped = failed = 0
        t0 = time.perf_counter()
        for v in vids:
            out = odir / v.name
            if out.exists():
                skipped += 1; continue
            tmp = odir / f"{v.stem}.s{a.shard_id}.tmp.mp4"
            try:
                if process_video(pipe, str(v), str(tmp), **kw) and tmp.exists():
                    tmp.rename(out); done += 1
                elif tmp.exists():
                    tmp.unlink(); failed += 1
            except Exception as e:
                print(f"FAILED {v.name}: {type(e).__name__}: {e}", flush=True)
                if tmp.exists(): tmp.unlink()
                failed += 1
            if (done + failed) % 25 == 0 and done:
                el = time.perf_counter() - t0
                print(f"{gname} s{a.shard_id}: {done} done, {failed} failed, "
                      f"{el/done:.1f}s/vid, {len(vids)-done-skipped-failed} left", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        print(f"{gname} shard {a.shard_id} COMPLETE: {done} done, {skipped} skipped, "
              f"{failed} failed, {(time.perf_counter()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
