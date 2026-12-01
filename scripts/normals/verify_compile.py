import os,sys,time,torch,numpy as np
ROOT=os.environ.get("DATAGEN_ROOT",os.getcwd())
sys.path.insert(0,os.path.join(ROOT,"models","NormalCrafter")); sys.path.insert(0,os.path.join(ROOT,"scripts","normals"))
from run_normals import load_pipeline, read_frames_480p, set_seed
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=True
import torch._dynamo; torch._dynamo.config.suppress_errors=True

pipe=load_pipeline(); frames,_=read_frames_480p(sys.argv[1],-1,15)
def run(tss,n=1):
    set_seed(42)
    with torch.inference_mode():
        torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(n): out=pipe(frames,decode_chunk_size=14,time_step_size=tss,window_size=14).frames[0]
        torch.cuda.synchronize()
    return out, (time.perf_counter()-t)/n

print("=== eager ===",flush=True)
e14,t14=run(14); print(f"time_step_size=14 (old): {t14:.2f}s  shape {e14.shape}",flush=True)
e10,t10=run(10); print(f"time_step_size=10 (fix): {t10:.2f}s  shape {e10.shape}  ({t10/t14:.2f}x cost)",flush=True)

pipe.vae.decoder=torch.compile(pipe.vae.decoder,mode="max-autotune-no-cudagraphs",dynamic=False)
print("=== compiled ===",flush=True)
c10,_=run(10)                      # warm/compile
c10,ct10=run(10); print(f"time_step_size=10 compiled: {ct10:.2f}s  ({t10/ct10:.2f}x)",flush=True)

d=np.abs(e10.astype(np.float32)-c10.astype(np.float32))
print(f"\ncompiled vs eager (normals in [-1,1]):")
print(f"  max|diff| {d.max():.6f}   mean|diff| {d.mean():.8f}")
ang=np.degrees(np.arccos(np.clip((e10*c10).sum(-1)/(np.linalg.norm(e10,axis=-1)*np.linalg.norm(c10,axis=-1)+1e-9),-1,1)))
print(f"  angular error: mean {np.nanmean(ang):.4f} deg, p99 {np.nanpercentile(ang,99):.4f} deg, max {np.nanmax(ang):.4f} deg")
print(f"  VERDICT: {'IDENTICAL (safe)' if d.max()<0.02 else 'DIFFERS - do not use compile'}")
