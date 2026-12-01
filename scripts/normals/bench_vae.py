import os, sys, time, torch
ROOT=os.environ.get("DATAGEN_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT,"models","NormalCrafter"))
sys.path.insert(0, os.path.join(ROOT,"scripts","normals"))
import numpy as np
from run_normals import load_pipeline, read_frames_480p
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
torch.backends.cudnn.benchmark=True

clip=sys.argv[1]
pipe=load_pipeline()
frames,fps=read_frames_480p(clip,-1,15)
print(f"{len(frames)} frames @ {frames[0].size}",flush=True)

def run(dcs, cl=False, n=1):
    if cl:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(n):
            pipe(frames, decode_chunk_size=dcs, time_step_size=14, window_size=14)
        torch.cuda.synchronize(); dt=(time.perf_counter()-t)/n
    return dt, torch.cuda.max_memory_allocated()/1e9

print(f"{'decode_chunk':>12s} {'chan_last':>10s} {'pipe s':>8s} {'s/clip':>8s} {'VRAM GB':>8s} {'vs 14':>7s}")
base=None
for dcs in (14,32,64,128):
    try:
        dt,v=run(dcs); base=base or dt
        print(f"{dcs:12d} {'no':>10s} {dt:8.2f} {dt:8.2f} {v:8.2f} {base/dt:6.2f}x",flush=True)
    except RuntimeError as e:
        print(f"{dcs:12d}  OOM: {str(e)[:60]}",flush=True); torch.cuda.empty_cache(); break
dt,v=run(64,cl=True)
print(f"{64:12d} {'yes':>10s} {dt:8.2f} {dt:8.2f} {v:8.2f} {base/dt:6.2f}x",flush=True)
