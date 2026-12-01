"""Compute MEMFOF flow once and persist it raw, so colour mapping can be
re-tuned on CPU without re-running inference."""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_flow import read_frames, compute_flow
from memfof import MEMFOF

ap = argparse.ArgumentParser()
ap.add_argument("--video_path", required=True)
ap.add_argument("--out_dir", default="test_output")
ap.add_argument("--model", default="MEMFOF-Tartan-T-TSKH")
ap.add_argument("--target_fps", type=int, default=15)
ap.add_argument("--max_res", type=int, default=1280)
ap.add_argument("--process_length", type=int, default=-1)
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()

stem = Path(a.video_path).stem
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

frames, fps = read_frames(a.video_path, a.process_length, a.target_fps, a.max_res)
print(f"frames {frames.shape} @ {fps}fps", flush=True)
torch.set_num_threads(a.threads)
model = MEMFOF.from_pretrained(f"egorchistov/optical-flow-{a.model}").eval().to(a.device)
t0 = time.perf_counter()
fl = compute_flow(model, frames, a.device)
if a.device=="cuda": torch.cuda.synchronize()
print(f"inference {time.perf_counter()-t0:.1f}s", flush=True)

np.save(out / f"{stem}_flow_raw.npy", fl.astype(np.float16))
np.save(out / f"{stem}_rgb_raw.npy", frames[:len(fl)])
print(f"saved {out}/{stem}_flow_raw.npy  {fl.shape}", flush=True)
