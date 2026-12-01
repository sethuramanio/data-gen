import sys, time, torch
sys.path.insert(0,"scripts/flow")
from memfof import MEMFOF
H,W=720,1280
def run(label, tf32, fp16, compile_=False, n=8):
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=tf32
    torch.backends.cudnn.allow_tf32=tf32
    m=MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().cuda()
    if compile_: m=torch.compile(m, dynamic=False)
    x=torch.randint(0,256,(1,3,3,H,W),device="cuda").float()
    ctx=torch.autocast("cuda",dtype=torch.float16) if fp16 else torch.autocast("cuda",enabled=False)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(4 if compile_ else 2):
            with ctx: m(x)
        torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(n):
            with ctx: m(x)
        torch.cuda.synchronize(); dt=(time.perf_counter()-t)/n
    print(f"{label:34s} {dt*1000:8.1f} ms/frame {1/dt:7.1f} f/s  {torch.cuda.max_memory_allocated()/1e9:5.2f} GB", flush=True)
    del m; torch.cuda.empty_cache()
    return 1/dt
print(f"{'config':34s} {'ms/frame':>11s} {'f/s':>9s} {'VRAM':>8s}")
run("fp32, TF32 off (current code)", False, False)
run("fp32, TF32 on",                 True,  False)
run("fp16 autocast, TF32 off",       False, True)
run("fp16 autocast, TF32 on",        True,  True)
try: run("fp16 + TF32 + torch.compile", True, True, True)
except Exception as e: print("compile failed:", str(e)[:120])
