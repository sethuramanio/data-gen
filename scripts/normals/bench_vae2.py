import os,sys,time,torch,numpy as np
ROOT=os.environ.get("DATAGEN_ROOT",os.getcwd())
sys.path.insert(0,os.path.join(ROOT,"models","NormalCrafter")); sys.path.insert(0,os.path.join(ROOT,"scripts","normals"))
from run_normals import load_pipeline, read_frames_480p
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=True
pipe=load_pipeline(); frames,_=read_frames_480p(sys.argv[1],-1,15)
print(f"{len(frames)} frames",flush=True)
def t(label,n=2):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        pipe(frames,decode_chunk_size=14,time_step_size=14,window_size=14)  # warm
        torch.cuda.synchronize(); s=time.perf_counter()
        for _ in range(n): pipe(frames,decode_chunk_size=14,time_step_size=14,window_size=14)
        torch.cuda.synchronize(); dt=(time.perf_counter()-s)/n
    print(f"{label:34s} {dt:7.2f}s  VRAM {torch.cuda.max_memory_allocated()/1e9:5.1f} GB",flush=True); return dt
b=t("baseline (fp16, TF32)")
pipe.vae.to(memory_format=torch.channels_last); pipe.unet.to(memory_format=torch.channels_last)
c=t("+ channels_last"); print(f"   channels_last: {b/c:.2f}x",flush=True)
try:
    pipe.vae.decoder=torch.compile(pipe.vae.decoder,dynamic=False)
    d=t("+ compile(vae.decoder)",n=1); print(f"   compile: {b/d:.2f}x vs baseline",flush=True)
except Exception as e: print("compile failed:",str(e)[:150],flush=True)
