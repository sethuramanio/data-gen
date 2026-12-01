import os,sys,time,torch
ROOT=os.environ.get("DATAGEN_ROOT",os.getcwd())
sys.path.insert(0,os.path.join(ROOT,"models","NormalCrafter")); sys.path.insert(0,os.path.join(ROOT,"scripts","normals"))
from run_normals_fast import load_pipeline, read_frames_480p
import glob
mode=sys.argv[1]; dyn=sys.argv[2]=="dyn"
clips=sorted(glob.glob(os.path.join(ROOT,"spatial_vid_extracted/group_0036/*.mp4")))[:8]
pipe=load_pipeline(compile_vae=False)
if mode!="none":
    pipe.vae.decoder=torch.compile(pipe.vae.decoder,mode=mode,dynamic=(True if dyn else False))
ts=[]
for i,c in enumerate(clips):
    fr,_=read_frames_480p(c,-1,15)
    torch.cuda.synchronize(); t=time.perf_counter()
    with torch.inference_mode():
        pipe(fr,decode_chunk_size=32,time_step_size=10,window_size=14)
    torch.cuda.synchronize(); dt=time.perf_counter()-t
    ts.append((len(fr),dt)); print(f"  clip{i} {len(fr):3d}f  {dt:6.2f}s",flush=True)
st=[d for n,d in ts[3:]]   # skip warmup/compile clips
print(f"MODE={mode} dynamic={dyn}: steady mean {sum(st)/len(st):.2f}s/clip over {len(st)} clips",flush=True)
