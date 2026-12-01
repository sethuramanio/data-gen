import sys, numpy as np, torch, json
sys.path.insert(0,"scripts/flow")
from run_flow import read_frames, compute_flow
from memfof import MEMFOF
torch.set_num_threads(16)
paths=[l.strip() for l in open('/tmp/survey.txt')]
m=MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval()
rows=[]
for i,p in enumerate(paths):
    try:
        fr,fps=read_frames(p,30,15,448)
        if len(fr)<5: continue
        F=compute_flow(m,fr,"cpu").astype(np.float32)
        mag=np.linalg.norm(F,axis=-1)
        d2=np.linalg.norm(np.diff(F,n=2,axis=0),axis=-1)
        slow=mag[:-2]<np.percentile(mag,40)
        r={"clip":p.split('/')[-1][:12],"n":len(F),
           "med":float(np.median(mag)),"p99":float(np.percentile(mag,99)),
           "max":float(mag.max()),"noise":float(np.percentile(d2[slow],90)),
           "frac_lt1":float((mag<1).mean())}
        r["dyn"]=r["p99"]/max(r["med"],1e-3)
        rows.append(r); print(f"{i+1}/{len(paths)} {r['clip']} med {r['med']:6.2f} p99 {r['p99']:7.2f} "
                              f"dyn {r['dyn']:6.1f} noise {r['noise']:5.2f}",flush=True)
    except Exception as e:
        print(f"{i+1} FAILED {p.split('/')[-1][:12]}: {e}",flush=True)
json.dump(rows,open('/tmp/survey.json','w'),indent=1)
