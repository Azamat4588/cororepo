import os, sys, pickle, json, math, itertools, time
os.environ.update(CS_SKIP_INSTALL="1", CS_INPUT="/tmp/in", CS_OUT="/tmp/work/out", CS_WEIGHTS="/tmp/cm")
sys.path.insert(0,"/tmp/cm")
import numpy as np, cv2
import reviewer as R
S=pickle.load(open("/tmp/work/main_cache.pkl","rb"))
W=[0.7,0.3]; top=R.top; res={}
def V(sp,f): return S[sp]["V"][f].astype(np.float32)
def lists(sp,f,ub=None): return [top(S[sp]["Y"][f]), top((ub or S[sp]["U"])[f])]
def prop(sp,ub=None,thr=0.5): return {r["file"]:R._wbf_core(lists(sp,r["file"],ub),W,thr,"proposed") for r in S[sp]["recs"]}
def gate(sp,base,alpha=0.6,f0=0.1): return {r["file"]:R.vessel_gate(base[r["file"]],V(sp,r["file"]),r["W"],r["H"],alpha,f0) for r in S[sp]["recs"]}
def yonly(sp): return {r["file"]:R._wbf_core([top(S[sp]["Y"][r["file"]])],[1.0],0.5,"proposed") for r in S[sp]["recs"]}
def m50(p,sp): return R.maps(p,S[sp]["gt"])
def rawY(sp): return {f:S[sp]["Y"][f] for f in S[sp]["gt"]}
def rawU(sp): return {f:S[sp]["U"][f] for f in S[sp]["gt"]}
# ---- E0 reproduction
P={sp:dict(prop=prop(sp)) for sp in S}
for sp in S:
    P[sp]["hyb"]=gate(sp,P[sp]["prop"]); P[sp]["yc"]=yonly(sp); P[sp]["yraw"]=rawY(sp); P[sp]["uraw"]=rawU(sp)
    P[sp]["ytop"]={f:top(v) for f,v in P[sp]["yraw"].items()}
res["E0"]={sp:{k:dict(zip(("map50","map50_95"),m50(P[sp][k],sp))) for k in ("yraw","ytop","yc","uraw","prop","hyb")} for sp in S}
print("E0",json.dumps(res["E0"],indent=0),flush=True)
# ---- E1 fusion comparison
def fuse_methods(sp,c,kind):
    g=lambda f:lists(sp,f)
    if kind=="conv": return {r["file"]:R._wbf_core(g(r["file"]),W,c["thr"],"conventional") for r in S[sp]["recs"]}
    if kind=="nms": return {r["file"]:R.nms(g(r["file"]),W,c["thr"],c["wt"]) for r in S[sp]["recs"]}
    if kind=="snms": return {r["file"]:R.soft_nms(g(r["file"]),W,c["sig"],c["wt"]) for r in S[sp]["recs"]}
grids={"conv":[dict(thr=t) for t in (0.3,0.4,0.5,0.6,0.7)],"nms":[dict(thr=t,wt=w) for t in (0.3,0.4,0.5,0.6,0.7) for w in (False,True)],"snms":[dict(sig=s,wt=w) for s in (0.3,0.5,0.8,1.0) for w in (False,True)]}
names={"conv":"Conventional WBF","nms":"NMS","snms":"Soft-NMS (Gaussian)"}
E1=[]; tp={}
tp["Proposed fusion (ungated)"]=P["test"]["prop"]; E1.append(dict(method="Proposed fusion (ungated)",chosen={},val=m50(P["val"]["prop"],"val")[0],test=m50(P["test"]["prop"],"test")))
for kind in ("conv","nms","snms"):
    best=None
    for c in grids[kind]:
        v=m50(fuse_methods("val",c,kind),"val")[0]
        if best is None or v>best[0]: best=(v,c)
    pt=fuse_methods("test",best[1],kind); tp[names[kind]]=pt
    E1.append(dict(method=names[kind],chosen=best[1],val=best[0],test=m50(pt,"test")))
tp["YOLO only (clustered)"]=P["test"]["yc"]; E1.append(dict(method="YOLO only (clustered)",chosen={},val=m50(P["val"]["yc"],"val")[0],test=m50(P["test"]["yc"],"test")))
for e in E1:
    ref=tp["Proposed fusion (ungated)"]
    e["delta_vs_proposed"]=None if e["method"].startswith("Proposed") else R.boot_delta(ref,tp[e["method"]],S["test"]["gt"])
res["E1"]=E1
for e in E1: print("E1",e["method"],e["chosen"],round(e["val"],4),[round(x,4) for x in e["test"]],e["delta_vs_proposed"],flush=True)
# ---- E2 clusters
def clusters(lists_,weights,thr):
    items=[(b,m,j) for m,bl in enumerate(lists_) for j,b in enumerate(bl)]; items.sort(key=lambda t:-t[0][4]*weights[t[1]]); cl=[]
    for b,m,j in items:
        hit,best=None,thr
        for c in cl:
            v=R.iou(c[0],b)
            if v>=best: best,hit=v,c
        if hit is None: cl.append([list(b[:4]),[(b,m)]])
        else:
            hit[1].append((b,m)); ws=[bb[4]*weights[mm] for bb,mm in hit[1]]; sw=max(sum(ws),1e-9)
            hit[0]=[sum(bb[k]*w_ for (bb,_),w_ in zip(hit[1],ws))/sw for k in range(4)]
    return cl
stat=dict(n_clusters=0,yolo_only=0,unet_only=0,both=0,multi_yolo=0,multi_unet=0,boxes_yolo=0,boxes_unet=0)
stat_hi=dict(stat); 
thr_val=None
def best_f1(preds,gt):
    m=R.match(preds,gt,0.5); rows=sorted([r for v in m.values() for r in v],key=lambda r:-r[0]); ngt=sum(len(v) for v in gt.values())
    tpc=np.cumsum([r[1] for r in rows]); fpc=np.cumsum([1-r[1] for r in rows]); sc=np.array([r[0] for r in rows])
    prec=tpc/(tpc+fpc); rec=tpc/ngt; f1=2*prec*rec/np.maximum(prec+rec,1e-9); i=int(np.argmax(f1)); return float(sc[i]),float(f1[i])
def at(preds,gt,c):
    m=R.match({k:[b for b in v if b[4]>=c] for k,v in preds.items()},gt,0.5); tp_=sum(r[1] for v in m.values() for r in v); n=sum(len(v) for v in m.values()); g=sum(len(v) for v in gt.values())
    p=tp_/n if n else 0; r_=tp_/g; f=2*p*r_/(p+r_) if p+r_ else 0
    return dict(conf=round(float(c),4),tp=int(tp_),fp=int(n-tp_),fn=int(g-tp_),precision=p,recall=r_,f1=f)
thr_h_val,_=best_f1(P["val"]["hyb"],S["val"]["gt"])
for f in S["test"]["gt"]:
    cl=clusters(lists("test",f),W,0.5)
    for c in cl:
        ms=[m for _,m in c[1]]; ny=ms.count(0); nu=ms.count(1)
        for st,keep in ((stat,True),(stat_hi,None)):
            pass
        sc=sum(W[m]*max(b[4] for b,mm in c[1] if mm==m) for m in set(ms))
        for st in ((stat,stat_hi) if sc>=thr_h_val else (stat,)):
            st["n_clusters"]+=1; st["yolo_only" if nu==0 else "unet_only" if ny==0 else "both"]+=1
            st["multi_yolo"]+= ny>1; st["multi_unet"]+= nu>1; st["boxes_yolo"]+=ny; st["boxes_unet"]+=nu
res["E2_clusters_all"]=stat; res["E2_clusters_above_val_threshold"]=dict(stat_hi,threshold=thr_h_val)
print("E2",stat,stat_hi,flush=True)
# reproducibility: repeat, and model order swapped
def canon(bl): return sorted([tuple(round(x,6) for x in b) for b in bl])
nid=0; maxd=0.0; nrep=0
for f in list(S["test"]["gt"]):
    a=R._wbf_core(lists("test",f),W,0.5,"proposed"); b=R._wbf_core(lists("test",f),W,0.5,"proposed"); c=R._wbf_core(lists("test",f)[::-1],W[::-1],0.5,"proposed")
    nrep+= canon(a)==canon(b)
    if canon(a)==canon(c): nid+=1
    elif len(a)==len(c):
        maxd=max(maxd,max(max(abs(x-y) for x,y in zip(p,q)) for p,q in zip(canon(a),canon(c))))
    else: maxd=float("inf")
res["E2_repro"]=dict(n_images=len(S["test"]["gt"]),identical_on_repeat=nrep,identical_with_swapped_model_order=nid,max_abs_diff_if_different=maxd)
print("E2 repro",res["E2_repro"],flush=True)
# one-box-per-model variant
def prop_opm(sp):
    out={}
    for r in S[sp]["recs"]:
        cl=clusters(lists(sp,r["file"]),W,0.5); l=[]
        for fused,mem in cl:
            per={}
            for b,m in mem:
                if m not in per or b[4]>per[m][4]: per[m]=b
            ws={m:per[m][4]*W[m] for m in per}; sw=max(sum(ws.values()),1e-9)
            box=[sum(per[m][k]*ws[m] for m in per)/sw for k in range(4)]
            l.append([*box,sum(W[m]*per[m][4] for m in per)])
        out[r["file"]]=l
    return out
opm={sp:prop_opm(sp) for sp in S}
res["E2_one_box_per_model"]={sp:dict(zip(("map50","map50_95"),m50(opm[sp],sp))) for sp in S}
res["E2_one_box_per_model"]["test_delta_vs_current"]=R.boot_delta(P["test"]["prop"],opm["test"],S["test"]["gt"])
print("E2 opm",res["E2_one_box_per_model"],flush=True)
# ---- E3 operating points
systems={"YOLOv8n raw":"yraw","U-Net raw":"uraw","Hybrid (gated)":"hyb"}
E3={}
for nm,k in systems.items():
    cv,fv=best_f1(P["val"][k],S["val"]["gt"]); ct,ft=best_f1(P["test"][k],S["test"]["gt"])
    E3[nm]=dict(val_selected_threshold=cv,test_with_val_threshold=at(P["test"][k],S["test"]["gt"],cv),test_optimised=at(P["test"][k],S["test"]["gt"],ct),val_at_val_threshold=at(P["val"][k],S["val"]["gt"],cv))
    print("E3",nm,E3[nm],flush=True)
res["E3"]=E3
# ---- E4 gate sensitivity + lesion level
rows=[]
for alpha,f0 in itertools.product((1.0,0.8,0.6,0.5,0.3),(0.05,0.10,0.20)):
    if alpha==1.0 and f0!=0.10: continue
    rows.append(dict(alpha=alpha,f0=f0,val=m50(gate("val",P["val"]["prop"],alpha,f0),"val")[0],test=m50(gate("test",P["test"]["prop"],alpha,f0),"test")[0]))
res["E4_grid"]=rows; print("E4",rows,flush=True)
gt=S["test"]["gt"]; th=thr_h_val; off=P["test"]["prop"]
fr_tp,fr_fp=[],[]; lost=0; rem=0
for r in S["test"]["recs"]:
    bs=[b for b in off[r["file"]] if b[4]>=th]; g=r["gt"]; used=[False]*len(g)
    gb,fr=R.vessel_gate(bs,V("test",r["file"]),r["W"],r["H"],0.6,0.1,return_frac=True)
    for p,q,f_ in sorted(zip(bs,gb,fr),key=lambda t:-t[0][4]):
        best,bj=0,-1
        for j,x in enumerate(g):
            if used[j]: continue
            v=R.iou(p[:4],x)
            if v>best: best,bj=v,j
        istp=best>=0.5
        if istp: used[bj]=True
        (fr_tp if istp else fr_fp).append(f_)
        if istp and q[4]<th: lost+=1
        if (not istp) and q[4]<th: rem+=1
res["E4_lesion_level"]=dict(threshold=th,n_tp=len(fr_tp),n_fp=len(fr_fp),tp_mean_fraction=float(np.mean(fr_tp)),fp_mean_fraction=float(np.mean(fr_fp)),tp_below_f0=float(np.mean(np.array(fr_tp)<0.1)),fp_below_f0=float(np.mean(np.array(fr_fp)<0.1)),tp_pushed_below_threshold=lost,fp_pushed_below_threshold=rem)
print("E4 lesion",res["E4_lesion_level"],flush=True)
# ---- E5 mask-to-box sensitivity
E5=[]
for thr_,ma in itertools.product((0.2,0.3,0.4,0.5),(10,20,40)):
    R.UNET_THR=thr_; R.UNET_MINAREA=ma; row=dict(seg_threshold=thr_,min_area=ma)
    for sp in S:
        ub={r["file"]:R.prob_to_boxes(S[sp]["UP"][r["file"]].astype(np.float32),r["W"],r["H"]) for r in S[sp]["recs"]}
        row[f"{sp}_unet_alone"]=m50({f:v for f,v in ub.items()},sp)[0]; row[f"{sp}_fused"]=m50(prop(sp,ub),sp)[0]
    E5.append(row); print("E5",row,flush=True)
R.UNET_THR=0.3; R.UNET_MINAREA=20
res["E5"]=E5
pickle.dump(dict(P=P,thr=thr_h_val),open("/tmp/work/P.pkl","wb"))
json.dump(res,open("main_experiments.json","w"),indent=1,default=str)
print("DONE")
