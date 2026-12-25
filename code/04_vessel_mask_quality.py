"""Vessel-mask quality around the annotated stenoses (Section 4.3 of the article).

Matches the 123 test images that carry both stenosis and vessel (ARCADE syntax) annotations by identical
decoded pixels, rasterises the vessel-segment polygons, runs the vessel U-Net (probability >= 0.5) and, for every
stenosis box, compares prediction and reference in a window with twice the box side (Dice, recall, precision)
and computes the vessel fraction f of the box with both masks. Writes results/vessel_mask_quality.json.
Paths (/tmp/in2, /tmp/sx, /tmp/w) are those of the authors' working machine; edit them before running.
"""
import json, glob, os, hashlib, numpy as np, cv2, torch, segmentation_models_pytorch as smp
torch.set_num_threads(2)
def imgs_dir(task,split): return f'/tmp/{"in2" if task=="stenosis" else "sx"}/{task}/{split}/images'
def coco(task,split): 
    return json.load(open(glob.glob(f'/tmp/{"in2" if task=="stenosis" else "sx"}/{task}/{split}/annotations/*.json')[0]))
def h(path):
    g=cv2.imread(path,cv2.IMREAD_GRAYSCALE); return hashlib.sha256(g.tobytes()).hexdigest(), g
S=coco('stenosis','test'); V=coco('syntax','test')
sh={}
for i in S['images']:
    k,g=h(os.path.join(imgs_dir('stenosis','test'),i['file_name'])); sh[k]=i
pairs=[]
for i in V['images']:
    k,g=h(os.path.join(imgs_dir('syntax','test'),i['file_name']))
    if k in sh: pairs.append((sh[k],i,g))
print('stenosis test',len(S['images']),'syntax test',len(V['images']),'exact pixel matches',len(pairs))
vann={}
for a in V['annotations']: vann.setdefault(a['image_id'],[]).append(a)
sann={}
cat=[c['id'] for c in S['categories'] if 'stenos' in c['name'].lower()] or [26]
for a in S['annotations']:
    if a['category_id'] in cat: sann.setdefault(a['image_id'],[]).append(a['bbox'])
def vmask(anns,H,W):
    m=np.zeros((H,W),np.uint8)
    for a in anns:
        seg=a.get('segmentation')
        if isinstance(seg,list):
            for poly in seg:
                if len(poly)>=6: cv2.fillPoly(m,[np.round(np.array(poly,np.float32).reshape(-1,2)).astype(np.int32)],1)
    return m
ck=torch.load('/tmp/w/unet_vessel_best.pt',map_location='cpu',weights_only=False)
net=smp.Unet('resnet34',encoder_weights=None,in_channels=1,classes=1); net.load_state_dict(ck['model']); net.eval()
rows=[]; gd=[]
for si,vi,g in pairs:
    H,W=g.shape; x=cv2.resize(g,(512,512),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    with torch.no_grad(): p=torch.sigmoid(net(torch.from_numpy(x)[None,None]))[0,0].numpy()
    pred=cv2.resize((p>=0.5).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
    gt=vmask(vann.get(vi['id'],[]),H,W)
    inter=(pred&gt).sum(); gd.append((2*inter,pred.sum()+gt.sum()))
    for b in sann.get(si['id'],[]):
        x0,y0,bw,bh=b; cx,cy=x0+bw/2,y0+bh/2
        bx=[int(max(0,x0)),int(max(0,y0)),int(min(W,x0+bw)),int(min(H,y0+bh))]
        wx=[int(max(0,cx-bw)),int(max(0,cy-bh)),int(min(W,cx+bw)),int(min(H,cy+bh))]  # window = 2x box side
        def crop(m,r): return m[r[1]:r[3],r[0]:r[2]]
        pb,gb=crop(pred,bx),crop(gt,bx); pw,gw=crop(pred,wx),crop(gt,wx)
        area=max(pb.size,1); iw=(pw&gw).sum()
        rows.append(dict(img=si['file_name'],f_pred=float(pb.sum()/area),f_gt=float(gb.sum()/area),
          win_gt_px=int(gw.sum()),win_pred_px=int(pw.sum()),win_dice=float(2*iw/max(pw.sum()+gw.sum(),1)) if (pw.sum()+gw.sum())>0 else None,
          win_recall=float(iw/gw.sum()) if gw.sum()>0 else None,win_prec=float(iw/pw.sum()) if pw.sum()>0 else None))
print('boxes',len(rows),'images with boxes',len({r['img'] for r in rows}))
def med(k): v=[r[k] for r in rows if r[k] is not None]; return round(float(np.median(v)),3),len(v)
for k in ('win_dice','win_recall','win_prec','f_pred','f_gt'): print(k,'median,n',med(k))
fp=np.array([r['f_pred'] for r in rows]); fg=np.array([r['f_gt'] for r in rows])
print('f_pred<0.10 (gate would down-weight):',int((fp<0.10).sum()),'of',len(rows),'| f_gt<0.10:',int((fg<0.10).sum()))
print('GT vessel absent in window:',sum(1 for r in rows if r['win_gt_px']==0),'| pred vessel absent in window:',sum(1 for r in rows if r['win_pred_px']==0))
# cluster bootstrap by image for median window recall and dice
imgs=sorted({r['img'] for r in rows}); rng=np.random.default_rng(0); by={i:[r for r in rows if r['img']==i] for i in imgs}
def bs(key):
    out=[]
    for _ in range(1000):
        s=[r for i in rng.choice(imgs,len(imgs)) for r in by[i] if r[key] is not None]; out.append(np.median([r[key] for r in s]))
    return [round(float(x),3) for x in np.percentile(out,[2.5,97.5])]
print('window Dice median 95% CI',bs('win_dice'),'| window recall',bs('win_recall'))
json.dump(dict(n_pairs=len(pairs),n_boxes=len(rows),rows=rows),open('vessel_mask_quality.json','w'))
