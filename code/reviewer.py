"""CoroScan V4 — retsenzent talab qilgan qo'shimcha tajribalar (faqat INFERENS, o'qitish yo'q).

Kirish:  ARCADE (stenosis val/test) + V4 vaznlari (v2_yolo0/1/2.pt, v2_unet0/1.pt, unet_vessel_best.pt)
Chiqish: reviewer_results.json, jadvallar (CSV/MD), rasmlar. Test'ga faqat OXIRIDA baholash uchun tegiladi;
         barcha sozlamalar (NMS chegarasi, sigma, WBF IoU ...) VALIDATSIYADA tanlanadi.
"""
import os, sys, json, glob, time, math, itertools, subprocess
from pathlib import Path
import numpy as np, cv2, torch

if os.environ.get("CS_SKIP_INSTALL") != "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "segmentation-models-pytorch"], check=False)
import segmentation_models_pytorch as smp
from ultralytics import YOLO
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

INPUT = os.environ.get("CS_INPUT", "/kaggle/input"); OUT = Path(os.environ.get("CS_OUT", "/kaggle/working/rev")); OUT.mkdir(parents=True, exist_ok=True)
MAXIMG = int(os.environ.get("CS_MAXIMG", "0")) or None          # faqat sinov uchun
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"; CAP = 25; SZ = 512
YOLO_CFG = [("v2_yolo0.pt", 800), ("v2_yolo1.pt", 800), ("v2_yolo2.pt", 640)]; UNET_FILES = ["v2_unet0.pt", "v2_unet1.pt"]
W_UNET, IOU_FUSE = 0.25, 0.5                                       # V4 konfiguratsiyasi (hybrid_v2_config.json)
UNET_THR, UNET_MINAREA = 0.3, 20; STEN_CAT = 26

def find1(pattern, root=INPUT):
    roots = [root] + [r for r in ("/kaggle/working", os.environ.get("CS_WEIGHTS", "")) if r and os.path.isdir(r)]
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", pattern), recursive=True)
        if hits: return hits[0]
    raise FileNotFoundError(f"topilmadi: {pattern} ({roots} ichida) - Add Input ni tekshiring")

def wfile(name):
    """Vazn faylini istalgan papkadan topadi (YOLO va U-Net zip'lari alohida papkalarda bo'lishi mumkin)."""
    w = os.environ.get("CS_WEIGHTS")
    if w and os.path.exists(os.path.join(w, name)): return os.path.join(w, name)
    return find1(name)

# ------------------------------------------------------------------ ma'lumot
def load_split(sp):
    ann = find1(f"stenosis/{sp}/annotations/{sp}.json"); img_dir = Path(ann).parent.parent / "images"
    d = json.load(open(ann)); by = {}
    cid = {c["id"] for c in d.get("categories", []) if "stenos" in str(c.get("name", "")).lower()} or {STEN_CAT}
    for a in d["annotations"]:
        if a["category_id"] in cid: by.setdefault(a["image_id"], []).append([float(v) for v in a["bbox"]])
    recs = [dict(file=im["file_name"], path=str(img_dir / im["file_name"]), W=int(im["width"]), H=int(im["height"]), gt=by.get(im["id"], [])) for im in d["images"]]
    return recs[:MAXIMG] if MAXIMG else recs

# ------------------------------------------------------------------ baholash (evalkit bilan bir xil mantiq)
def iou(a, b):
    iw = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0])); ih = max(0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1])); i = iw*ih
    u = a[2]*a[3] + b[2]*b[3] - i; return i/u if u > 0 else 0.0

def match(preds, gt, thr=0.5):
    out = {}
    for img, g in gt.items():
        used = [False]*len(g); rows = []
        for p in sorted(preds.get(img, []), key=lambda b: -b[4]):
            best, bj = 0, -1
            for j, gb in enumerate(g):
                if used[j]: continue
                v = iou(p[:4], gb)
                if v > best: best, bj = v, j
            if best >= thr: used[bj] = True; rows.append((p[4], 1))
            else: rows.append((p[4], 0))
        out[img] = rows
    return out

def ap_from(m, imgs, ngt):
    rows = sorted([r for im in imgs for r in m[im]], key=lambda r: -r[0])
    if ngt == 0 or not rows: return 0.0
    tp = np.cumsum([r[1] for r in rows]); fp = np.cumsum([1-r[1] for r in rows]); rec = tp/ngt; prec = tp/np.maximum(tp+fp, 1e-9)
    for i in range(len(prec)-2, -1, -1): prec[i] = max(prec[i], prec[i+1])
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        idx = np.searchsorted(rec, t, side="left"); ap += prec[idx] if idx < len(prec) else 0.0
    return ap/101

def maps(preds, gt):
    ngt = sum(len(v) for v in gt.values()); imgs = list(gt)
    a50 = ap_from(match(preds, gt, 0.5), imgs, ngt)
    a = [ap_from(match(preds, gt, t), imgs, ngt) for t in np.arange(0.5, 0.96, 0.05)]
    return float(a50), float(np.mean(a))

def boot_delta(pa, pb, gt, n=1000, seed=0):
    """mAP50(B) - mAP50(A): juft (paired) bootstrap, rasmlar bo'yicha."""
    ma, mb = match(pa, gt), match(pb, gt); imgs = list(gt); rng = np.random.default_rng(seed); ds = []
    for _ in range(n):
        s = [imgs[i] for i in rng.integers(0, len(imgs), len(imgs))]; ng = sum(len(gt[i]) for i in s)
        ds.append(ap_from(mb, s, ng) - ap_from(ma, s, ng))
    ds = np.array(ds); return dict(delta=float(ds.mean()), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)), p_le0=float((ds <= 0).mean()))

def pr_at(preds, gt, conf, thr=0.5):
    m = match({k: [b for b in v if b[4] >= conf] for k, v in preds.items()}, gt, thr)
    tp = sum(r[1] for v in m.values() for r in v); n = sum(len(v) for v in m.values()); g = sum(len(v) for v in gt.values())
    return (tp/n if n else 0.0), (tp/g if g else 0.0), tp, n-tp, g-tp

def best_f1_conf(preds, gt):
    best = (-1, 0.5)
    for c in np.linspace(0.02, 0.98, 97):
        p, r, *_ = pr_at(preds, gt, c); f = 2*p*r/(p+r) if p+r else 0
        if f > best[0]: best = (f, float(c))
    return best[1], best[0]

# ------------------------------------------------------------------ birlashtirish usullari
def _wbf_core(lists, weights, thr, mode):
    """mode='proposed': ball = sum_m w_m * max_s_m (w normallashgan); mode='conventional': WBF (Solovyev) — o'rtacha*min(N,T)/sum(w)."""
    items = [(b, m) for m, bl in enumerate(lists) for b in bl]; items.sort(key=lambda t: -t[0][4]*weights[t[1]]); cl = []
    for b, m in items:
        hit, best = None, thr
        for c in cl:
            v = iou(c[0], b)
            if v >= best: best, hit = v, c
        if hit is None: cl.append([list(b[:4]), [(b, m)]])
        else:
            hit[1].append((b, m)); ws = [bb[4]*weights[mm] for bb, mm in hit[1]]; sw = max(sum(ws), 1e-9)
            hit[0] = [sum(bb[j]*w_ for (bb, _), w_ in zip(hit[1], ws))/sw for j in range(4)]
    out = []; wsum = float(sum(weights)); N = len(weights)
    for fused, mem in cl:
        if mode == "proposed":
            per = {}
            for bb, mm in mem: per[mm] = max(per.get(mm, 0.0), bb[4])
            s = sum(weights[mm]*sc for mm, sc in per.items())/wsum
        else:
            s = float(np.mean([bb[4]*weights[mm] for bb, mm in mem]))*min(N, len(mem))/wsum
        out.append([*fused, s])
    return out

def nms(lists, weights, thr, weighted):
    items = [[*b[:4], b[4]*(weights[m]/max(weights) if weighted else 1.0)] for m, bl in enumerate(lists) for b in bl]
    items.sort(key=lambda b: -b[4]); keep = []
    for b in items:
        if all(iou(b, k) < thr for k in keep): keep.append(b)
    return keep

def soft_nms(lists, weights, sigma, weighted, floor=1e-3):
    items = [[*b[:4], b[4]*(weights[m]/max(weights) if weighted else 1.0)] for m, bl in enumerate(lists) for b in bl]; keep = []
    while items:
        items.sort(key=lambda b: -b[4]); top = items.pop(0)
        if top[4] < floor: break
        keep.append(top)
        for b in items: b[4] *= math.exp(-(iou(top, b)**2)/sigma)
    return keep

def vessel_gate(boxes, vprob, W, H, alpha, f0=0.10, thr=0.5, return_frac=False):
    h, w = vprob.shape; vb = vprob >= thr; out = []; fr = []
    for x, y, bw, bh, s in boxes:
        x1, y1 = int(max(0, x*w/W)), int(max(0, y*h/H)); x2, y2 = int(min(w, np.ceil((x+bw)*w/W))), int(min(h, np.ceil((y+bh)*h/H)))
        f = float(vb[y1:y2, x1:x2].mean()) if (x2 > x1 and y2 > y1) else 0.0; fr.append(f)
        out.append([x, y, bw, bh, s*(alpha + (1-alpha)*min(1.0, f/f0))] if alpha < 1.0 else [x, y, bw, bh, s])
    return (out, fr) if return_frac else out

# ------------------------------------------------------------------ modellar / bashoratlar
def prob_to_boxes(prob, W, H):
    h, w = prob.shape; n, lab, st, _ = cv2.connectedComponentsWithStats((prob >= UNET_THR).astype(np.uint8), connectivity=8); out = []
    for k in range(1, n):
        x, y, bw, bh, a = [int(v) for v in st[k]]
        if a < UNET_MINAREA: continue
        out.append([x*W/w, y*H/h, bw*W/w, bh*H/h, float(prob[lab == k].mean())])
    return out

def load_unet(path):
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=1, classes=1)
    ck = torch.load(path, map_location="cpu", weights_only=False); m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}); return m.to(DEVICE).eval()

@torch.no_grad()
def unet_prob(model, gray, flip):
    im = cv2.resize(gray, (SZ, SZ), interpolation=cv2.INTER_AREA); xs = [im] + ([im[:, ::-1].copy()] if flip else [])
    x = torch.from_numpy(np.stack(xs).astype(np.float32)/255.0)[:, None].to(DEVICE)
    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")): p = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
    return (p[0] + p[1][:, ::-1])/2.0 if flip else p[0]

def yolo_boxes(model, path, imgsz):
    r = model.predict(path, imgsz=imgsz, conf=0.001, iou=0.6, verbose=False)[0]; b = r.boxes
    if b is None or not len(b): return []
    return [[x1, y1, x2-x1, y2-y1, float(c)] for (x1, y1, x2, y2), c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())]

def top(bl, k=CAP): return sorted(bl, key=lambda t: -t[4])[:k]

def predict_all(recs, ymods, umods, vmod):
    """Har bir model uchun alohida bashoratlar (kesh)."""
    Y = [dict() for _ in ymods]; U = [dict() for _ in umods]; V = {}
    for i, rec in enumerate(recs):
        g = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE); f = rec["file"]
        for j, (m, sz) in enumerate(ymods): Y[j][f] = yolo_boxes(m, rec["path"], sz)          # kesilmagan (NMS 0.6, conf 0.001)
        for j, m in enumerate(umods): U[j][f] = prob_to_boxes(unet_prob(m, g, True), rec["W"], rec["H"])
        V[f] = unet_prob(vmod, g, False)
        if (i+1) % 50 == 0: print(f"  {i+1}/{len(recs)}", flush=True)
    return Y, U, V

def ens_lists(Y, U, f, k=3):
    return [top(Y[j][f]) for j in range(k)] + [top(u[f]) for u in U]

def weights(k, nu, wu=W_UNET):
    return ([(1-wu)/k]*k + [wu/nu]*nu) if nu else ([1.0/k]*k)

def fuse_split(fun, recs):
    return {r["file"]: fun(r) for r in recs}

# ------------------------------------------------------------------ ASOSIY
def main():
    t0 = time.time(); print("qurilma:", DEVICE)
    ymods = [(YOLO(wfile(fn)), sz) for fn, sz in YOLO_CFG]
    umods = [load_unet(wfile(fn)) for fn in UNET_FILES]; vmod = load_unet(wfile("unet_vessel_best.pt"))
    S = {}
    for sp in ("val", "test"):
        recs = load_split(sp); gt = {r["file"]: r["gt"] for r in recs}; print(sp, len(recs), "rasm,", sum(len(v) for v in gt.values()), "stenoz"); Y, U, V = predict_all(recs, ymods, umods, vmod)
        S[sp] = dict(recs=recs, gt=gt, Y=Y, U=U, V=V)
    R = dict(n_val=len(S["val"]["recs"]), n_test=len(S["test"]["recs"]))
    wy3, wu2 = weights(3, 2), weights(3, 2)

    # ---------- E1: birlashtirish usullarini taqqoslash (bir xil bashoratlarda; sozlamalar VAL da tanlanadi)
    def proposed(sp, wu=W_UNET, thr=IOU_FUSE, nu=2, k=3):
        s = S[sp]; w = weights(k, nu, wu)
        return fuse_split(lambda r: _wbf_core(ens_lists(s["Y"], s["U"][:nu], r["file"], k), w, thr, "proposed"), s["recs"])
    methods = {}
    methods["Taklif etilgan (V4: 3 YOLO + 2 U-Net, ball=sum w*max)"] = (lambda sp, c: proposed(sp), [{}])
    methods["Oddiy WBF (Solovyev, o'rtacha*min(N,T)/sum w), IoU val da tanlangan"] = (lambda sp, c: fuse_split(lambda r: _wbf_core(ens_lists(S[sp]["Y"], S[sp]["U"], r["file"]), wy3, c["thr"], "conventional"), S[sp]["recs"]), [dict(thr=t) for t in (0.5, 0.55, 0.6)])
    methods["NMS (birlashgan qutilar), chegara+vazn val da tanlangan"] = (lambda sp, c: fuse_split(lambda r: nms(ens_lists(S[sp]["Y"], S[sp]["U"], r["file"]), wy3, c["thr"], c["wt"]), S[sp]["recs"]), [dict(thr=t, wt=w) for t in (0.3, 0.4, 0.5, 0.6, 0.7) for w in (False, True)])
    methods["Soft-NMS (Gauss), sigma+vazn val da tanlangan"] = (lambda sp, c: fuse_split(lambda r: soft_nms(ens_lists(S[sp]["Y"], S[sp]["U"], r["file"]), wy3, c["sig"], c["wt"]), S[sp]["recs"]), [dict(sig=s, wt=w) for s in (0.3, 0.5, 0.8) for w in (False, True)])
    methods["Faqat YOLO ansambli (taklif etilgan qoida, U-Net yo'q)"] = (lambda sp, c: proposed(sp, wu=0.0, nu=0), [{}])
    methods["Faqat U-Net ansambli (taklif etilgan qoida)"] = (lambda sp, c: fuse_split(lambda r: _wbf_core([top(u[r['file']]) for u in S[sp]["U"]], [0.5, 0.5], IOU_FUSE, "proposed"), S[sp]["recs"]), [{}])
    methods["Bitta YOLO (v2_yolo0): xom NMS chiqishi (klaster bosqichisiz)"] = (lambda sp, c: {r["file"]: S[sp]["Y"][0][r["file"]] for r in S[sp]["recs"]}, [{}])
    methods["Bitta YOLO (v2_yolo0): klaster (WBF) bosqichi orqali"] = (lambda sp, c: fuse_split(lambda r: _wbf_core([top(S[sp]["Y"][0][r["file"]])], [1.0], IOU_FUSE, "proposed"), S[sp]["recs"]), [{}])
    table = []; testpred = {}
    for name, (fn, grid) in methods.items():
        best = None
        for c in grid:
            m50, m5095 = maps(fn("val", c), S["val"]["gt"]); crit = 0.5*m50 + 0.5*m5095
            if best is None or crit > best[0]: best = (crit, c, m50)
        tp = fn("test", best[1]); t50, t5095 = maps(tp, S["test"]["gt"]); testpred[name] = tp
        table.append(dict(method=name, chosen=best[1], val_map50=best[2], test_map50=t50, test_map50_95=t5095)); print(f"{t50:.4f}  {name}  {best[1]}", flush=True)
    ref = list(methods)[0]
    for row in table: row["vs_proposed"] = None if row["method"] == ref else boot_delta(testpred[ref], testpred[row["method"]], S["test"]["gt"])
    R["E1_fusion"] = table

    # ---------- E2: YOLO va U-Net kelishuvi (lezyon darajasida) va xatolar kesishmasi
    ensY = {sp: fuse_split(lambda r: _wbf_core([top(S[sp]["Y"][j][r["file"]]) for j in range(3)], [1/3]*3, IOU_FUSE, "proposed"), S[sp]["recs"]) for sp in S}
    ensU = {sp: fuse_split(lambda r: _wbf_core([top(u[r["file"]]) for u in S[sp]["U"]], [0.5, 0.5], IOU_FUSE, "proposed"), S[sp]["recs"]) for sp in S}
    ensF = {sp: proposed(sp) for sp in S}; thr = {}
    for nm, d in (("YOLO", ensY), ("UNet", ensU), ("Fused", ensF)): thr[nm] = best_f1_conf(d["val"], S["val"]["gt"])[0]
    gt = S["test"]["gt"]
    def det_vec(pred, th):
        """Har bir GT lezyon uchun: (topildimi, eng yaxshi mos ball). Har rasm ichida greedy 1:1."""
        det, sc = {}, {}
        for img, g in gt.items():
            ps = sorted([b for b in pred.get(img, []) if b[4] >= th], key=lambda b: -b[4]); used = [False]*len(g)
            for j in range(len(g)): det[(img, j)] = 0; sc[(img, j)] = 0.0
            for p in ps:
                best, bj = 0, -1
                for j, gb in enumerate(g):
                    if used[j]: continue
                    v = iou(p[:4], gb)
                    if v > best: best, bj = v, j
                if best >= 0.5: used[bj] = True; det[(img, bj)] = 1; sc[(img, bj)] = p[4]
        return det, sc
    dY, sY = det_vec(ensY["test"], thr["YOLO"]); dU, sU = det_vec(ensU["test"], thr["UNet"]); dF, _ = det_vec(ensF["test"], thr["Fused"])
    keys = list(dY); a = np.array([dY[k] for k in keys], dtype=bool); b = np.array([dU[k] for k in keys], dtype=bool); f = np.array([dF[k] for k in keys], dtype=bool)
    # soxta musbatlar kesishmasi: YOLO FP bilan U-Net FP (IoU>=0.5)
    def fps(pred, th):
        out = {}
        for img, g in gt.items():
            ps = sorted([b_ for b_ in pred.get(img, []) if b_[4] >= th], key=lambda b_: -b_[4]); used = [False]*len(g); l = []
            for p in ps:
                best, bj = 0, -1
                for j, gb in enumerate(g):
                    if used[j]: continue
                    v = iou(p[:4], gb)
                    if v > best: best, bj = v, j
                if best >= 0.5: used[bj] = True
                else: l.append(p)
            out[img] = l
        return out
    fY, fU = fps(ensY["test"], thr["YOLO"]), fps(ensU["test"], thr["UNet"]); nY = sum(len(v) for v in fY.values()); nU = sum(len(v) for v in fU.values())
    both_fp = sum(1 for img in gt for p in fY[img] if any(iou(p[:4], q[:4]) >= 0.5 for q in fU[img]))
    sy = np.array([sY[k] for k in keys]); su = np.array([sU[k] for k in keys])
    from scipy.stats import pearsonr, spearmanr
    R["E2_agreement"] = dict(thresholds=thr, n_lesions=len(keys), both=int((a & b).sum()), yolo_only=int((a & ~b).sum()), unet_only=int((~a & b).sum()), neither=int((~a & ~b).sum()),
        union=int((a | b).sum()), fused_found=int(f.sum()), fused_found_not_by_Y=int((f & ~a).sum()), fused_found_not_by_U=int((f & ~b).sum()),
        detection_phi=float(np.corrcoef(a.astype(float), b.astype(float))[0, 1]) if a.std() > 0 and b.std() > 0 else None,
        score_pearson=float(pearsonr(sy, su)[0]), score_spearman=float(spearmanr(sy, su)[0]),
        fp_yolo=nY, fp_unet=nU, fp_overlap_yolo_in_unet=both_fp, fp_overlap_share=(both_fp/nY if nY else None))
    print("E2:", json.dumps(R["E2_agreement"]), flush=True)

    # ---------- E3: tomir darvozasi — sezgirlik va lezyon darajasidagi ta'sir
    def gated(sp, alpha, f0):
        base = ensF[sp]; return {r["file"]: vessel_gate(base[r["file"]], S[sp]["V"][r["file"]], r["W"], r["H"], alpha, f0) for r in S[sp]["recs"]}
    rows = []
    for alpha, f0 in itertools.product((1.0, 0.8, 0.6, 0.5, 0.3), (0.05, 0.10, 0.20)):
        if alpha == 1.0 and f0 != 0.10: continue
        v50, v5095 = maps(gated("val", alpha, f0), S["val"]["gt"]); t50, t5095 = maps(gated("test", alpha, f0), gt); rows.append(dict(alpha=alpha, f0=f0, val_map50=v50, val_map50_95=v5095, test_map50=t50, test_map50_95=t5095))
    R["E3_gate_grid"] = rows
    th0 = thr["Fused"]; off = ensF["test"]
    for alpha in (0.6, 0.5):
        on = gated("test", alpha, 0.10); p0 = pr_at(off, gt, th0); p1 = pr_at(on, gt, th0)
        R.setdefault("E3_gate_lesion", []).append(dict(alpha=alpha, threshold=th0, off=dict(tp=p0[2], fp=p0[3], fn=p0[4]), on=dict(tp=p1[2], fp=p1[3], fn=p1[4]),
                                                      tp_lost=p0[2]-p1[2] if p1[2] < p0[2] else 0, fp_removed=p0[3]-p1[3]))
    tpf, fpf = [], []
    for r in S["test"]["recs"]:
        bx, fr = vessel_gate([b_ for b_ in off[r["file"]] if b_[4] >= th0], S["test"]["V"][r["file"]], r["W"], r["H"], 0.5, 0.10, return_frac=True); g = r["gt"]; used = [False]*len(g)
        for p, f_ in sorted(zip(bx, fr), key=lambda t: -t[0][4]):
            best, bj = 0, -1
            for j, gb in enumerate(g):
                if used[j]: continue
                v = iou(p[:4], gb)
                if v > best: best, bj = v, j
            if best >= 0.5: used[bj] = True; tpf.append(f_)
            else: fpf.append(f_)
    R["E3_vessel_fraction"] = dict(tp_mean=float(np.mean(tpf)), fp_mean=float(np.mean(fpf)), tp_below_f0=float(np.mean(np.array(tpf) < 0.10)), fp_below_f0=float(np.mean(np.array(fpf) < 0.10)), n_tp=len(tpf), n_fp=len(fpf))
    print("E3:", json.dumps(R["E3_vessel_fraction"]), flush=True)

    # ---------- E4: hisoblash samaradorligi (batch=1)
    recs = S["test"]["recs"][:min(60, len(S["test"]["recs"]))]; T = {k: [] for k in ("yolo_total", "unet_total", "vessel", "fusion", "end_to_end")}
    if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()
    def sync():
        if DEVICE == "cuda": torch.cuda.synchronize()
    for i, rec in enumerate(recs):
        g = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE); sync(); t_a = time.perf_counter()
        yb = [yolo_boxes(m, rec["path"], sz) for m, sz in ymods]; sync(); t_b = time.perf_counter()
        ub = [prob_to_boxes(unet_prob(m, g, True), rec["W"], rec["H"]) for m in umods]; sync(); t_c = time.perf_counter()
        vp = unet_prob(vmod, g, False); sync(); t_d = time.perf_counter()
        fz = vessel_gate(_wbf_core([top(b_) for b_ in yb] + [top(b_) for b_ in ub], wy3, IOU_FUSE, "proposed"), vp, rec["W"], rec["H"], 1.0); t_e = time.perf_counter()
        if i >= 5: [T[k].append(v*1000) for k, v in (("yolo_total", t_b-t_a), ("unet_total", t_c-t_b), ("vessel", t_d-t_c), ("fusion", t_e-t_d), ("end_to_end", t_e-t_a))]
    R["E4_latency_ms"] = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), p95=float(np.percentile(v, 95))) for k, v in T.items() if v}
    R["E4_hardware"] = dict(device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", peak_gpu_mem_mb=(torch.cuda.max_memory_allocated()/1e6 if DEVICE == "cuda" else None),
                           params_m=dict(yolo=[sum(p.numel() for p in m.model.parameters())/1e6 for m, _ in ymods], unet=[sum(p.numel() for p in m.parameters())/1e6 for m in umods], vessel=sum(p.numel() for p in vmod.parameters())/1e6))
    print("E4:", json.dumps(R["E4_latency_ms"]), flush=True)

    # ---------- E5: sifat misollari (YOLO ansambli / U-Net ansambli / birlashgan, val chegaralarida)
    cats = {"ikkalasi topdi": [], "faqat YOLO": [], "faqat U-Net": [], "ikkalasi o'tkazdi": []}
    for (img, j) in keys:
        a_, b_ = dY[(img, j)], dU[(img, j)]; cats["ikkalasi topdi" if a_ and b_ else "faqat YOLO" if a_ else "faqat U-Net" if b_ else "ikkalasi o'tkazdi"].append(img)
    rng = np.random.default_rng(0); pick = []
    for c in cats: u = sorted(set(cats[c])); pick += [(c, u[i]) for i in rng.permutation(len(u))[:2]]
    byf = {r["file"]: r for r in S["test"]["recs"]}
    if pick:
        fig, ax = plt.subplots(len(pick), 4, figsize=(13, 3.2*len(pick)))
        ax = np.atleast_2d(ax)
        for i, (c, img) in enumerate(pick):
            im = cv2.imread(byf[img]["path"], cv2.IMREAD_GRAYSCALE)
            for k, (ttl, pred, th) in enumerate((("GT", None, None), ("YOLO ansambli", ensY["test"], thr["YOLO"]), ("U-Net ansambli", ensU["test"], thr["UNet"]), ("Birlashgan (taklif)", ensF["test"], thr["Fused"]))):
                a_ = ax[i, k]; a_.imshow(im, cmap="gray"); a_.axis("off")
                for g_ in gt[img]: a_.add_patch(plt.Rectangle((g_[0], g_[1]), g_[2], g_[3], fill=False, ec="#22c55e", lw=2))
                if pred:
                    for p in pred[img]:
                        if p[4] >= th: a_.add_patch(plt.Rectangle((p[0], p[1]), p[2], p[3], fill=False, ec="#ef4444", lw=1.5, ls="--"))
                a_.set_title(f"{ttl}" + (f" [{c}]" if k == 0 else ""), fontsize=9)
        plt.tight_layout(); plt.savefig(OUT/"fig_qualitative.png", dpi=110); plt.close()
    R["E5_examples"] = pick

    R["runtime_s"] = time.time()-t0; json.dump(R, open(OUT/"reviewer_results.json", "w"), indent=1, default=str)
    # ixcham jadval
    md = ["| Usul | val mAP50 | test mAP50 | test mAP50-95 | farq vs taklif [95% CI] |", "|---|---|---|---|---|"]
    for r in table:
        d = r["vs_proposed"]; md.append(f"| {r['method']} | {r['val_map50']:.3f} | {r['test_map50']:.3f} | {r['test_map50_95']:.3f} | " + ("-" if d is None else f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]") + " |")
    (OUT/"E1_fusion_table.md").write_text("\n".join(md)); print("\n".join(md)); print("TAYYOR", OUT)

if __name__ == "__main__":
    main()
