import os, sys, pickle, time
os.environ.update(CS_SKIP_INSTALL="1", CS_INPUT="/tmp/in", CS_OUT="/tmp/work/out", CS_WEIGHTS="/tmp/cm")
sys.path.insert(0,"/tmp/cm")
import torch, cv2, numpy as np; torch.set_num_threads(2)
import reviewer as R
from ultralytics import YOLO
t0=time.time()
ym=YOLO("/tmp/cm/yolo_best.pt")
um=R.load_unet("/tmp/cm/unet_stenosis_best.pt"); vm=R.load_unet("/tmp/cm/unet_vessel_best.pt")
S={}
for sp in ("val","test"):
    recs=R.load_split(sp); gt={r["file"]:r["gt"] for r in recs}
    Y={};U={};UP={};V={}
    for i,rec in enumerate(recs):
        g=cv2.imread(rec["path"],cv2.IMREAD_GRAYSCALE); f=rec["file"]
        Y[f]=R.yolo_boxes(ym,rec["path"],640)
        p=R.unet_prob(um,g,True); UP[f]=p.astype("float16"); U[f]=R.prob_to_boxes(p,rec["W"],rec["H"])
        V[f]=R.unet_prob(vm,g,False).astype("float16")
        if (i+1)%50==0: print(sp,i+1,round(time.time()-t0),flush=True)
    S[sp]=dict(recs=recs,gt=gt,Y=Y,U=U,UP=UP,V=V)
    pickle.dump(S,open("/tmp/work/main_cache.pkl","wb"))
print("done",time.time()-t0)
