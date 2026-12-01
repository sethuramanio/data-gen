import os,sys,time,torch
ROOT=os.environ.get("DATAGEN_ROOT",os.getcwd())
sys.path.insert(0,os.path.join(ROOT,"models","NormalCrafter")); sys.path.insert(0,os.path.join(ROOT,"scripts","normals"))
from run_normals import load_pipeline, read_frames_480p
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=True
import torch._dynamo; torch._dynamo.config.suppress_errors=True
pipe=load_pipeline(); frames,_=read_frames_480p(sys.argv[1],-1,15)
def t(label,n=2,warm=1):
    torch.cuda.empty_cache()
    with torch.inference_mode():
        for _ in range(warm): pipe(frames,decode_chunk_size=14,time_step_size=14,window_size=14)
        torch.cuda.synchronize(); s=time.perf_counter()
        for _ in range(n): pipe(frames,decode_chunk_size=14,time_step_size=14,window_size=14)
        torch.cuda.synchronize(); dt=(time.perf_counter()-s)/n
    print(f"{label:30s} {dt:7.2f}s",flush=True); return dt
b=t("baseline")
try:
    pipe.vae.decoder=torch.compile(pipe.vae.decoder,mode="max-autotune-no-cudagraphs",dynamic=False)
    c=t("compile(vae.decoder)",n=2,warm=2); print(f"  -> {b/c:.2f}x overall",flush=True)
except Exception as e: print("compile failed:",str(e)[:200],flush=True)
