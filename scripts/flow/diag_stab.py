import sys, numpy as np, torch, resource
sys.path.insert(0, "/mnt/data/sethu/data/datagen/scripts/flow")
from run_flow import read_frames
from memfof import MEMFOF
from memfof.utils.flow_viz import flow_to_image

def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
V="/mnt/data/sethu/data/datagen/spatial_vid_extracted/group_0026/0028ef36-903e-5064-b6e3-ae03e86cca31.mp4"
frames,fps = read_frames(V,60,15,1280)
print(f"frames {frames.shape} rss {rss():.1f}GB",flush=True)
model = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().cuda()

@torch.inference_mode()
def run(use_cache):
    T=len(frames); out=np.empty((T-1,*frames.shape[1:3],2),np.float16)
    buf,cache=[],[None]*3
    for t in range(T):
        f=torch.from_numpy(frames[t]).float().permute(2,0,1).unsqueeze(0)
        if t==0: buf.append(f)
        buf.append(f)
        if len(buf)!=3: continue
        o=model(torch.stack(buf,dim=1).cuda(),fmap_cache=cache if use_cache else [None]*3)
        out[t-1]=o["flow"][-1][:,1].squeeze(0).permute(1,2,0).float().cpu().numpy().astype(np.float16)
        if use_cache:
            cache=o["fmap_cache"]; cache.pop(0); cache.append(None)
        buf.pop(0)
    torch.cuda.empty_cache(); return out

A=run(True); print(f"cached done rss {rss():.1f}GB",flush=True)
B=run(False); print(f"fresh done rss {rss():.1f}GB",flush=True)
d=np.linalg.norm(A.astype(np.float32)-B.astype(np.float32),axis=-1)
print(f"\n[cache] max|cached-fresh| {d.max():.5f}px mean {d.mean():.8f}px -> "
      f"{'PURE OPTIMIZATION (correct)' if d.max()<0.05 else 'CHANGING RESULTS (BUG)'}",flush=True)
del B,d
F=A.astype(np.float32); del A
mag=np.linalg.norm(F,axis=-1); rad=float(np.percentile(mag,99))

# ---- is the RAW flow stable? measure per-region temporal jitter in px ----
print(f"\n[raw flow px]  rad_max(p99) {rad:.1f}  mean|F| {mag.mean():.2f}")
REG={"sky":(0,150,400,900),"midground trees":(120,300,900,1270),
     "road":(400,520,500,800),"foreground grass":(600,719,0,400)}
for n,(y0,y1,x0,x1) in REG.items():
    m=mag[:,y0:y1,x0:x1]; f=F[:,y0:y1,x0:x1]
    d1=np.linalg.norm(np.diff(f,axis=0),axis=-1)       # frame-to-frame change
    d2=np.linalg.norm(np.diff(f,n=2,axis=0),axis=-1)   # high-freq jitter (accel)
    print(f"  {n:17s} |F| {m.mean():7.2f}  |dF| {d1.mean():6.3f}  |d2F| {d2.mean():6.3f}  "
          f"jitter/signal {d2.mean()/max(m.mean(),1e-6):.3f}")

# ---- how much visible flicker does each colour mapping produce? ----
def colorize(flow, rad_max, gamma, floor_px=0.0):
    v=flow/rad_max
    r=np.linalg.norm(v,axis=-1,keepdims=True)
    unit=np.divide(v,np.maximum(r,1e-9),out=np.zeros_like(v),where=r>0)
    if floor_px>0:
        f=floor_px/rad_max
        r=np.clip((r-f)/max(1.0-f,1e-6),0.0,1.0)     # soft noise floor
    else:
        r=np.clip(r,0.0,1.0)
    return flow_to_image(unit*r**gamma,rad_min=1.0)

print(f"\n[rendered] mean|dColour/dt| (0-255), 40 frames — flicker vs legibility")
print(f"  {'mapping':26s} {'whole':>7s} {'sky':>7s} {'fg':>7s} {'median sat':>11s}")
for label,g,fl in [("gamma 1.00 (linear)",1.00,0),("gamma 0.50",0.50,0),
                   ("gamma 0.35 (current)",0.35,0),("gamma 0.50 + floor 1.5px",0.50,1.5),
                   ("gamma 0.35 + floor 1.5px",0.35,1.5),("gamma 0.35 + floor 2.5px",0.35,2.5)]:
    C=np.stack([colorize(f,rad,g,fl).astype(np.float32) for f in F[:40]])
    whole=np.abs(np.diff(C,axis=0)).mean()
    sky=np.abs(np.diff(C[:,0:150,400:900],axis=0)).mean()
    fg=np.abs(np.diff(C[:,600:719,0:400],axis=0)).mean()
    v=np.linalg.norm(F[:40],axis=-1)/rad
    if fl>0:
        ff=fl/rad; s=np.clip((v-ff)/max(1-ff,1e-6),0,1)**g
    else: s=np.clip(v,0,1)**g
    print(f"  {label:26s} {whole:7.2f} {sky:7.2f} {fg:7.2f} {np.median(s):11.3f}",flush=True)
    del C
