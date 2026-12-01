import sys, time, torch, numpy as np
sys.path.insert(0,"scripts/flow")
from memfof import MEMFOF
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
m = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().cuda()
H, W = 720, 1280

def bench(B, fp16, cl=False, n=6):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0,256,(B,3,3,H,W),device="cuda").float()
    if cl: x = x.contiguous(memory_format=torch.channels_last_3d) if x.dim()==5 else x
    ctx = torch.autocast("cuda",dtype=torch.float16) if fp16 else torch.autocast("cuda",enabled=False)
    with torch.inference_mode():
        for _ in range(2):
            with ctx: m(x)
        torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(n):
            with ctx: m(x)
        torch.cuda.synchronize(); dt=(time.perf_counter()-t)/n
    return dt/B*1000, B/dt, torch.cuda.max_memory_allocated()/1e9

print(f"{'prec':6s} {'B':>3s} {'ms/frame':>9s} {'frames/s':>9s} {'VRAM GB':>8s} {'vs B=1':>7s}")
for fp16 in (False, True):
    base=None
    for B in (1,2,4,8,12):
        try:
            ms,fps,vram = bench(B,fp16)
            base = base or fps
            print(f"{'fp16' if fp16 else 'fp32':6s} {B:3d} {ms:9.1f} {fps:9.1f} {vram:8.2f} {fps/base:6.2f}x", flush=True)
        except RuntimeError as e:
            print(f"{'fp16' if fp16 else 'fp32':6s} {B:3d}  OOM/err: {str(e)[:50]}"); torch.cuda.empty_cache(); break
