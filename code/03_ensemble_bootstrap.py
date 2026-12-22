import os, sys, pickle, time, json
os.environ.update(CS_SKIP_INSTALL="1", CS_INPUT="/tmp/in", CS_OUT="/tmp/work/out", CS_WEIGHTS="/tmp/w3")
sys.path.insert(0,"/tmp/cm")
import torch, cv2, numpy as np; torch.set_num_threads(2)
import reviewer as R
from ultralytics import YOLO
t0=time.time()
ym=[(YOLO(f"/tmp/w3/{fn}"),sz) for fn,sz in R.YOLO_CFG]; um=[R.load_unet(f"/tmp/w3/{fn}") for fn in R.UNET_FILES]
recs=R.load_split("test"); gt={r["file"]:r["gt"] for r in recs}; Y=[{} for _ in ym]; U=[{} for _ in um]
for i,rec in enumerate(recs):
    g=cv2.imread(rec["path"],cv2.IMREAD_GRAYSCALE); f=rec["file"]
    for j,(m,sz) in enumerate(ym): Y[j][f]=R.yolo_boxes(m,rec["path"],sz)
    for j,m in enumerate(um): U[j][f]=R.prob_to_boxes(R.unet_prob(m,g,True),rec["W"],rec["H"])
    if (i+1)%25==0: print(i+1,round(time.time()-t0),flush=True)
    if (i+1)%50==0: pickle.dump(dict(recs=recs,gt=gt,Y=Y,U=U,n=i+1),open("/tmp/work/ens_cache.pkl","wb"))
pickle.dump(dict(recs=recs,gt=gt,Y=Y,U=U,n=len(recs)),open("/tmp/work/ens_cache.pkl","wb"))
top=R.top; w5=R.weights(3,2); w3=R.weights(3,0)
ens={f:R._wbf_core([top(Y[j][f]) for j in range(3)]+[top(u[f]) for u in U],w5,0.5,"proposed") for f in gt}
yens={f:R._wbf_core([top(Y[j][f]) for j in range(3)],w3,0.5,"proposed") for f in gt}
out=dict(ensemble=R.maps(ens,gt),yolo_ensemble=R.maps(yens,gt),singles=[R.maps({f:Y[j][f] for f in gt},gt) for j in range(3)])
out["singles_clustered"]=[R.maps({f:R._wbf_core([top(Y[j][f])],[1.0],0.5,"proposed") for f in gt},gt) for j in range(3)]
st=json.load(open("/mnt/attach/outputs/coroscan_train/v4_test_preds.json")); out["stored_v4_preds"]=R.maps({k:v for k,v in st.items() if k in gt},gt)
print(out,flush=True)
best=max(range(3),key=lambda j:out["singles"][j][0]); out["best_single_index"]=best
out["ens_vs_best_single"]=R.boot_delta({f:Y[best][f] for f in gt},ens,gt)
out["ens_vs_yolo_ensemble"]=R.boot_delta(yens,ens,gt)
out["ens_vs_yolo0"]=R.boot_delta({f:Y[0][f] for f in gt},ens,gt)
print(out,flush=True)
json.dump(out,open("/tmp/work/ens_results.json","w"),indent=1)
print("DONE")
