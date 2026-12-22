# %% [markdown]
# # CoroScan — koronar stenoz: YOLOv8 va U-Net solishtirma tajribasi (ARCADE)
#
# Bu notebook bitta marta ishga tushiriladigan **to'liq tajriba**:
#
# 1. ARCADE ma'lumotlar to'plamini avtomatik topadi (`stenosis` va `syntax` qismlari)
# 2. **6 xil tasvir filtri** (raw, unsharp, gamma, bilateral, CLAHE+bilateral, all) bilan
#    - **YOLOv8n / YOLOv8s** aniqlash modellarini o'qitadi,
#    - **U-Net (ResNet34)** bilan stenoz hududini segmentlaydi va segmentatsiyadan *bounding box* chiqaradi,
# 3. barcha modellarni **bitta umumiy baholash kodi** bilan solishtiradi (mAP50, mAP50-95, Precision, Recall, F1),
# 4. shifokor tizimi uchun **tomir segmentatsiyasi U-Net**ini (ARCADE `syntax`) o'qitadi,
# 5. natijalarni `results.json`, jadvallar va grafiklar sifatida saqlaydi, vaznlarni `coroscan_models.zip` ga joylaydi.
#
# **Sozlash (Kaggle o'ng panel):** Accelerator = GPU (T4 yoki P100) · Internet = ON ·
# Add Input → `nirmalgaud/arcade-dataset` (avvalgi ishdagi dataset) · so'ng **Run All**.
#
# **Muhim:** notebook *to'xtab qolsa ham davom ettiriladi* — tugagan tajribalar `results/` papkasida
# saqlanadi va qayta ishga tushirilganda o'tkazib yuboriladi. Avval `PROFILE='quick'` bilan
# 5–10 daqiqalik sinov o'tkazing, keyin `'standard'` ga o'tkazing.

# %%
import os, sys, json, glob, time, math, random, shutil, subprocess, platform, zipfile, datetime
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if os.environ.get("CS_SKIP_INSTALL") != "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "ultralytics", "segmentation-models-pytorch"], check=False)

# ----------------------------- SOZLAMALAR -----------------------------
PROFILE = os.environ.get("CS_PROFILE", "standard")        # 'quick' | 'standard' | 'full'
FILTERS = ["raw", "unsharp", "gamma", "bilateral", "clahe_bilateral", "all"]
YOLO_MODELS = ["yolov8n", "yolov8s"]
UNET_ENCODERS = ["resnet34"]
SEEDS = [42]                       # yakuniy natijalar uchun [42, 43, 44] qiling (mean ± std)
RUN_YOLO, RUN_UNET, RUN_VESSEL = True, True, True
VESSEL_FILTER = "raw"              # tomir U-Neti uchun filtr (tizimga eksport qilinadi)
FORCE_RERUN = False
MODE = os.environ.get("CS_MODE", "benchmark")   # 'benchmark' (1-bosqich, bajarilgan) | 'v2' (vessel-prior + YOLO11 + ansambl)
if MODE == "v2":
    FILTERS, YOLO_MODELS, UNET_ENCODERS, SEEDS = ["raw"], [], ["resnet34"], [42, 43]
    RUN_YOLO, RUN_UNET, RUN_VESSEL = False, True, True
    if os.environ.get("CS_V2_LITE") == "1":          # kvota kam bo'lsa: ~4 soat (1 seed, YOLOv8m raw + vp)
        SEEDS = [42]
CLEAN_FILTERED_DS = True           # har bir filtr tugagach filtrlangan datasetni o'chiradi (joy tejaydi)

PROFILES = {
    "quick":    dict(yolo_epochs=3,   yolo_patience=3,  unet_epochs=3,   unet_patience=3,  max_train=48, max_eval=24),
    "standard": dict(yolo_epochs=100, yolo_patience=30, unet_epochs=60,  unet_patience=15, max_train=None, max_eval=None),
    "full":     dict(yolo_epochs=150, yolo_patience=40, unet_epochs=120, unet_patience=25, max_train=None, max_eval=None),
}
P = PROFILES[PROFILE]

# Filtr parametrlari (maqolada aynan shular yoziladi)
FP = dict(clahe_clip=2.0, clahe_tile=8,
          unsharp_sigma=3.0, unsharp_alpha=1.5, unsharp_beta=0.5,
          gamma=0.8,
          bil_d=9, bil_sigma_color=75, bil_sigma_space=75)

# U-Net giperparametrlari
UNET = dict(size=512, batch=8, lr=1e-4, warmup_epochs=3, weight_decay=1e-5,
            seg_bin_thr=0.30, min_area=20, score_mode="mean")
YOLO = dict(imgsz=640, batch=16, eval_conf=0.001, eval_iou=0.6)

INPUT_ROOT = os.environ.get("CS_INPUT", "/kaggle/input")
WORK = Path(os.environ.get("CS_WORK", "/kaggle/working"))
RESULTS = WORK / "results"; FIGS = WORK / "figures"; MODELS = WORK / "models"
DS_DIR = WORK / "ds"; RUNS = WORK / "runs"
for d in (RESULTS, FIGS, MODELS, DS_DIR, RUNS):
    d.mkdir(parents=True, exist_ok=True)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

print("PROFILE:", PROFILE, P)

# %% [markdown]
# ## 1. ARCADE ma'lumotlarini topish
# `stenosis` (aniqlash: bbox + poligon) va `syntax` (tomir segmentatsiyasi) qismlari avtomatik qidiriladi.
# `val` va `test` papkalari mavjud bo'lsa — **rasmiy bo'linish** (train/val/test) ishlatiladi:
# model tanlash `val` da, yakuniy hisobot `test` da. Aks holda tasvir darajasida 70/15/15 (seed=42).

# %%
def _find_task_roots(task):
    hits = []
    for root, dirs, files in os.walk(INPUT_ROOT):
        if os.path.basename(root) == task and any(d in dirs for d in ("train", "val", "test")):
            hits.append(root)
    return sorted(hits, key=len)

def discover_task(task):
    roots = _find_task_roots(task)
    if not roots:
        return None
    root = Path(roots[0]); out = {}
    for split in ("train", "val", "test"):
        img_dir = root / split / "images"; ann_dir = root / split / "annotations"
        if not img_dir.is_dir() or not ann_dir.is_dir():
            continue
        jsons = sorted(ann_dir.glob("*.json"))
        if not jsons:
            continue
        pref = [j for j in jsons if j.stem == split]
        out[split] = (img_dir, (pref or jsons)[0])
    return out or None

def load_records(img_dir, ann_path):
    data = json.load(open(ann_path))
    by_img = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    recs = []
    for im in data["images"]:                      # JSON tartibi saqlanadi (avvalgi split bilan bir xil)
        p = Path(img_dir) / im["file_name"]
        if not p.exists():
            p = Path(img_dir) / os.path.basename(im["file_name"])
        anns = [dict(bbox=[float(v) for v in a["bbox"]] if a.get("bbox") else None,
                     seg=a.get("segmentation")) for a in by_img.get(im["id"], [])]
        recs.append(dict(id=im["id"], file=os.path.basename(im["file_name"]), path=str(p),
                         W=int(im["width"]), H=int(im["height"]), anns=anns))
    return recs

def make_splits(task_dirs, seed=42):
    recs = {s: load_records(*task_dirs[s]) for s in task_dirs}
    if "train" not in recs:
        raise RuntimeError("train bo'limi topilmadi")
    if "val" in recs and "test" in recs:
        protocol = "official"
    elif "val" in recs:
        protocol = "train_val_halved"        # val ikkiga bo'linadi: yarmi val, yarmi test
        v = list(recs["val"]); random.Random(seed).shuffle(v); h = len(v) // 2
        recs["val"], recs["test"] = v[:h], v[h:]
    else:
        protocol = "split70_15_15"           # tasvir darajasida, qat'iy seed
        allr = list(recs["train"]); random.Random(seed).shuffle(allr)
        a, b = int(len(allr) * 0.70), int(len(allr) * 0.85)
        recs = {"train": allr[:a], "val": allr[a:b], "test": allr[b:]}
    if P["max_train"]:
        recs["train"] = recs["train"][:P["max_train"]]
        recs["val"] = recs["val"][:P["max_eval"]]
        recs["test"] = recs["test"][:P["max_eval"]]
    return recs, protocol

def polys_to_mask(anns, W, H):
    m = np.zeros((H, W), np.uint8)
    for a in anns:
        seg = a.get("seg"); drew = False
        if isinstance(seg, list):
            for poly in seg:
                if isinstance(poly, list) and len(poly) >= 6:
                    pts = np.array(poly, np.float32).reshape(-1, 2)
                    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1); drew = True
        if not drew and a.get("bbox"):
            x, y, w, h = a["bbox"]
            cv2.rectangle(m, (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h))), 1, -1)
    return m

def gt_boxes(rec):
    return [a["bbox"] for a in rec["anns"] if a.get("bbox")]

sten_dirs = discover_task("stenosis")
syn_dirs = discover_task("syntax")
print("stenosis:", {k: (str(v[0]), v[1].name) for k, v in (sten_dirs or {}).items()})
print("syntax  :", {k: (str(v[0]), v[1].name) for k, v in (syn_dirs or {}).items()})
assert sten_dirs, "ARCADE 'stenosis' papkasi topilmadi — Add Input orqali dataset qo'shing yoki INPUT_ROOT ni tekshiring"
SPL, PROTOCOL = make_splits(sten_dirs)
print("Protokol:", PROTOCOL, {k: len(v) for k, v in SPL.items()})
if PROTOCOL != "official":
    print("ESLATMA: rasmiy test bo'limi topilmadi -> tasvir darajasida alohida test ajratildi:", PROTOCOL, "(maqolada shuni yozing).")

# %% [markdown]
# ## 2. Tasvir filtrlari
# `raw` — filtrsiz. Boshqa variantlar parametrlari `FP` lug'atida. `all` ketma-ketligi:
# bilateral → CLAHE → unsharp → gamma. `clahe_bilateral`: CLAHE → bilateral.

# %%
def f_clahe(g):
    return cv2.createCLAHE(clipLimit=FP["clahe_clip"], tileGridSize=(FP["clahe_tile"],) * 2).apply(g)
def f_unsharp(g):
    blur = cv2.GaussianBlur(g, (0, 0), FP["unsharp_sigma"])
    return cv2.addWeighted(g, FP["unsharp_alpha"], blur, -FP["unsharp_beta"], 0)
def f_gamma(g):
    lut = np.clip(((np.arange(256) / 255.0) ** FP["gamma"]) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(g, lut)
def f_bilateral(g):
    return cv2.bilateralFilter(g, FP["bil_d"], FP["bil_sigma_color"], FP["bil_sigma_space"])

PIPELINES = {"raw": [], "unsharp": [f_unsharp], "gamma": [f_gamma], "bilateral": [f_bilateral],
             "clahe_bilateral": [f_clahe, f_bilateral], "all": [f_bilateral, f_clahe, f_unsharp, f_gamma]}

def read_gray(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g

def apply_filter(gray, name):
    out = gray
    for fn in PIPELINES[name]:
        out = fn(out)
    return out

# %% [markdown]
# ## 3. Aniqlash uchun umumiy baholash kodi
# YOLO ham, U-Net ham **bir xil** funksiya bilan baholanadi: IoU≥0.5…0.95 bo'yicha mAP, hamda eng yaxshi F1
# ishonch chegarasidagi Precision/Recall/F1 (Ultralytics usuliga o'xshash, 101 nuqtali interpolyatsiya).

# %%
def _iou_matrix(Pb, Gb):
    px1, py1 = Pb[:, 0], Pb[:, 1]; px2, py2 = px1 + Pb[:, 2], py1 + Pb[:, 3]
    gx1, gy1 = Gb[:, 0], Gb[:, 1]; gx2, gy2 = gx1 + Gb[:, 2], gy1 + Gb[:, 3]
    iw = np.clip(np.minimum(px2[:, None], gx2[None]) - np.maximum(px1[:, None], gx1[None]), 0, None)
    ih = np.clip(np.minimum(py2[:, None], gy2[None]) - np.maximum(py1[:, None], gy1[None]), 0, None)
    inter = iw * ih
    union = (Pb[:, 2] * Pb[:, 3])[:, None] + (Gb[:, 2] * Gb[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)

def _ap101(rec, prec):
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))

def bootstrap_ci(preds, gts, B=300, seed=0):
    """Rasmlar bo'yicha bootstrap: mAP50 va mAP50-95 uchun 95% persentil oraliq (faqat test uchun)."""
    rng = np.random.default_rng(seed); n = len(gts); a, b = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        r = evaluate_detections_core([preds[i] for i in idx], [gts[i] for i in idx])
        if r:
            a.append(r["map50"]); b.append(r["map50_95"])
    if not a:
        return None
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(map50=q(a), map50_95=q(b), B=len(a))

def evaluate_detections(preds, gts, ci=False):
    r = evaluate_detections_core(preds, gts)
    if ci and r:
        r["ci95"] = bootstrap_ci(preds, gts)
    return r

def evaluate_detections_core(preds, gts):
    """preds: har rasm uchun [[x,y,w,h,score],...]; gts: har rasm uchun [[x,y,w,h],...]"""
    n_gt = sum(len(g) for g in gts)
    thrs = np.round(np.arange(0.5, 0.96, 0.05), 2)
    if n_gt == 0:
        return None
    aps, extra = [], {}
    for t in thrs:
        scores, tps = [], []
        for Pi, Gi in zip(preds, gts):
            if len(Pi) == 0:
                continue
            Pa = np.asarray(Pi, float).reshape(-1, 5); Pa = Pa[np.argsort(-Pa[:, 4], kind="stable")]
            Ga = np.asarray(Gi, float).reshape(-1, 4)
            tp = np.zeros(len(Pa), bool)
            if len(Ga):
                iou = _iou_matrix(Pa[:, :4], Ga); used = np.zeros(len(Ga), bool)
                for i in range(len(Pa)):
                    cand = np.where((~used) & (iou[i] >= t))[0]
                    if len(cand):
                        j = cand[np.argmax(iou[i, cand])]; used[j] = True; tp[i] = True
            scores.append(Pa[:, 4]); tps.append(tp)
        if not scores:
            aps.append(0.0)
            if abs(t - 0.5) < 1e-9:
                extra = dict(precision=0.0, recall=0.0, f1=0.0, conf=None, pr_curve=[0.0] * 101)
            continue
        s = np.concatenate(scores); tp = np.concatenate(tps)
        o = np.argsort(-s, kind="stable"); s, tp = s[o], tp[o]
        ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
        rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1)
        aps.append(_ap101(rec, prec))
        if abs(t - 0.5) < 1e-9:
            f1 = 2 * prec * rec / (prec + rec + 1e-16); k = int(np.argmax(f1))
            x = np.linspace(0, 1, 101)
            mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate([[1.0], prec, [0.0]]))))
            curve = np.interp(x, np.concatenate([[0.0], rec, [1.0]]), mpre)
            extra = dict(precision=float(prec[k]), recall=float(rec[k]), f1=float(f1[k]),
                         conf=float(s[k]), pr_curve=[float(v) for v in curve])
    return dict(map50=float(aps[0]), map50_95=float(np.mean(aps)), n_gt=int(n_gt),
                n_pred=int(sum(len(p) for p in preds)), **extra)

def prob_to_boxes(prob, W, H, thr, min_area, mode="mean"):
    """Ehtimollik xaritasidan (model o'lchamida) bog'langan komponentlar -> asl o'lchamdagi boxlar."""
    h, w = prob.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((prob >= thr).astype(np.uint8), connectivity=8)
    out = []; sx, sy = W / w, H / h
    for k in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[k]]
        if area < min_area:
            continue
        vals = prob[lab == k]
        score = float(vals.mean() if mode == "mean" else vals.max())
        out.append([x * sx, y * sy, bw * sx, bh * sy, score])
    return out

def dice_iou(pred_bin, gt_bin):
    tp = float((pred_bin & gt_bin).sum()); fp = float((pred_bin & ~gt_bin).sum()); fn = float((~pred_bin & gt_bin).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-9), tp / max(tp + fp + fn, 1e-9)

# %% [markdown]
# ## 4. YOLOv8 tajribalari (har bir filtr × model)

# %%
def run_file(run_id):
    return RESULTS / f"{run_id}.json"

def load_done(run_id):
    f = run_file(run_id)
    if f.exists() and not FORCE_RERUN:
        return json.load(open(f))
    return None

def build_yolo_ds(flt):
    root = DS_DIR / flt
    if (root / "ready").exists():
        return root
    if root.exists():
        shutil.rmtree(root)
    for sp in ("train", "val", "test"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True); (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    written = {}
    for sp in ("train", "val", "test"):
        for rec in SPL[sp]:
            stem = Path(rec["file"]).stem
            g = make_vp(rec) if flt == "vp" else apply_filter(read_gray(rec["path"]), flt)
            cv2.imwrite(str(root / "images" / sp / f"{stem}.png"), g)
            with open(root / "labels" / sp / f"{stem}.txt", "w") as f:
                for a in rec["anns"]:
                    if a.get("bbox"):
                        x, y, w, h = a["bbox"]
                        f.write(f"0 {(x + w / 2) / rec['W']:.6f} {(y + h / 2) / rec['H']:.6f} {w / rec['W']:.6f} {h / rec['H']:.6f}\n")
    test_dir = "test"
    (root / "stenoz.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/{test_dir}\nnc: 1\nnames: ['stenoz']\n")
    (root / "ready").write_text("ok")
    return root

def yolo_predict_split(model, root, split_name, recs):
    sp_dir = split_name
    preds, gts = [], []
    for rec in recs:
        stem = Path(rec["file"]).stem
        r = model.predict(str(root / "images" / sp_dir / f"{stem}.png"), imgsz=YOLO["imgsz"], conf=YOLO["eval_conf"],
                          iou=YOLO["eval_iou"], verbose=False)[0]
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy() if b is not None and len(b) else np.zeros((0, 4)); cf = b.conf.cpu().numpy() if b is not None and len(b) else np.zeros(0)
        preds.append([[x1, y1, x2 - x1, y2 - y1, c] for (x1, y1, x2, y2), c in zip(xyxy, cf)])
        gts.append(gt_boxes(rec))
    return preds, gts

def run_yolo(model_name, flt, seed, imgsz=None, extra=None, tag=""):
    from ultralytics import YOLO as _YOLO
    imgsz = imgsz or YOLO["imgsz"]; _old = YOLO["imgsz"]; YOLO["imgsz"] = imgsz
    try:
        return _run_yolo(_YOLO, model_name, flt, seed, imgsz, extra or {}, tag)
    finally:
        YOLO["imgsz"] = _old

def _run_yolo(_YOLO, model_name, flt, seed, imgsz, extra, tag):
    run_id = f"yolo_{model_name}_{flt}_s{seed}{tag}"
    done = load_done(run_id)
    if done:
        print("o'tkazildi (tayyor):", run_id); return done
    set_seed(seed); root = build_yolo_ds(flt); t0 = time.time()
    m = _YOLO(f"{model_name}.pt")
    m.train(data=str(root / "stenoz.yaml"), epochs=P["yolo_epochs"], patience=P["yolo_patience"], imgsz=imgsz,
            batch=YOLO["batch"] if imgsz <= 704 else max(4, YOLO["batch"] // 2), seed=seed, project=str(RUNS), name=run_id,
            exist_ok=True, plots=True, verbose=False, workers=2, **extra)
    train_time = time.time() - t0
    best = RUNS / run_id / "weights" / "best.pt"
    bm = _YOLO(str(best))
    res = dict(id=run_id, family="YOLOv8", model=model_name, filter=flt, seed=seed, imgsz=imgsz, train_time_s=round(train_time, 1),
               weights=str(best), params_m=round(sum(p.numel() for p in bm.model.parameters()) / 1e6, 2))
    try:
        df = pd.read_csv(RUNS / run_id / "results.csv"); df.columns = [c.strip() for c in df.columns]
        res["epochs_run"] = int(len(df)); res["best_epoch"] = int(df["metrics/mAP50(B)"].idxmax() + 1)
    except Exception:
        pass
    for sp in ("val", "test"):
        p_, g_ = yolo_predict_split(bm, root, sp, SPL[sp]); res[sp] = evaluate_detections(p_, g_, ci=(sp == "test"))
    try:
        uv = bm.val(data=str(root / "stenoz.yaml"), split="val", conf=YOLO["eval_conf"], verbose=False, plots=False)
        res["ultralytics_val"] = dict(map50=float(uv.box.map50), map50_95=float(uv.box.map), precision=float(uv.box.mp), recall=float(uv.box.mr))
    except Exception as e:
        res["ultralytics_val"] = None
    json.dump(res, open(run_file(run_id), "w"), indent=1)
    print(run_id, "val mAP50 = %.3f | test mAP50 = %.3f" % (res["val"]["map50"], res["test"]["map50"]))
    return res

yolo_results = []
if RUN_YOLO:
    for flt in FILTERS:
        for mn in YOLO_MODELS:
            for sd in SEEDS:
                yolo_results.append(run_yolo(mn, flt, sd))
        if CLEAN_FILTERED_DS and (DS_DIR / flt).exists():
            shutil.rmtree(DS_DIR / flt, ignore_errors=True)

# %% [markdown]
# ## 5. U-Net (ResNet34) — stenoz hududini segmentlash va boxga aylantirish
# Stenoz poligonlaridan maska yasaladi; U-Net maskani bashorat qiladi; bog'langan komponentlar
# → bounding box (ishonch = komponent ichidagi o'rtacha ehtimollik). Baholash YOLO bilan **aynan bir xil**.

# %%
import torch, torch.nn as nn
import segmentation_models_pytorch as smp
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Qurilma:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
SZ = UNET["size"]

def load_arrays(recs, flt, with_masks=True):
    imgs, masks = [], []
    for rec in recs:
        g = apply_filter(read_gray(rec["path"]), flt)
        imgs.append(cv2.resize(g, (SZ, SZ), interpolation=cv2.INTER_AREA))
        if with_masks:
            m = polys_to_mask(rec["anns"], rec["W"], rec["H"])
            masks.append(cv2.resize(m, (SZ, SZ), interpolation=cv2.INTER_NEAREST))
    return imgs, masks

def augment(im, m):
    h, w = im.shape
    if random.random() < 0.5:
        im, m = im[:, ::-1], m[:, ::-1]
    if random.random() < 0.8:
        ang = random.uniform(-15, 15); sc = random.uniform(0.9, 1.1)
        tx, ty = random.uniform(-0.05, 0.05) * w, random.uniform(-0.05, 0.05) * h
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc); M[:, 2] += (tx, ty)
        im = cv2.warpAffine(np.ascontiguousarray(im), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = cv2.warpAffine(np.ascontiguousarray(m), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if random.random() < 0.8:
        a, b = random.uniform(0.85, 1.15), random.uniform(-15, 15)
        im = np.clip(im.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(im), np.ascontiguousarray(m)

class SegData(torch.utils.data.Dataset):
    def __init__(self, imgs, masks, train):
        self.imgs, self.masks, self.train = imgs, masks, train
    def __len__(self):
        return len(self.imgs)
    def __getitem__(self, i):
        im, m = self.imgs[i], self.masks[i]
        if self.train:
            im, m = augment(im, m)
        return (torch.from_numpy(im.astype(np.float32) / 255.0)[None], torch.from_numpy(m.astype(np.float32))[None])

def _worker_init(_):
    s = torch.initial_seed() % (2 ** 32); np.random.seed(s); random.seed(s)

def make_unet(enc):
    try:
        return smp.Unet(enc, encoder_weights="imagenet", in_channels=1, classes=1), "imagenet"
    except Exception as e:
        print("ImageNet vaznlari yuklanmadi (Internet=ON ekanini tekshiring):", repr(e)[:120], "-> tasodifiy boshlang'ich vaznlar")
        return smp.Unet(enc, encoder_weights=None, in_channels=1, classes=1), "none"

def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits); inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (den + eps)).mean()

@torch.no_grad()
def predict_probs(model, imgs, bs=16):
    model.eval(); out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack(imgs[i:i + bs]).astype(np.float32) / 255.0)[:, None].to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            p = torch.sigmoid(model(x))
        out.extend(p[:, 0].float().cpu().numpy())
    return out

def pooled_dice_iou(probs, masks, thr=0.5):
    P_ = np.stack([p >= thr for p in probs]); G_ = np.stack([m > 0 for m in masks])
    return dice_iou(P_, G_)

def train_unet(enc, tr_imgs, tr_masks, va_imgs, va_masks, seed, epochs, patience, tag):
    set_seed(seed); model, wts = make_unet(enc); model.to(DEVICE)
    dl = torch.utils.data.DataLoader(SegData(tr_imgs, tr_masks, True), batch_size=UNET["batch"], shuffle=True,
                                     num_workers=2, drop_last=len(tr_imgs) > UNET["batch"], worker_init_fn=_worker_init)
    opt = torch.optim.Adam(model.parameters(), lr=UNET["lr"], weight_decay=UNET["weight_decay"])
    wu = UNET["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / wu if e < wu else 0.5 * (1 + math.cos(math.pi * (e - wu) / max(1, epochs - wu))))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda")); bce = nn.BCEWithLogitsLoss()
    best, best_state, bad, hist, t0 = -1, None, 0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot = 0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                lg = model(x); loss = bce(lg, y) + dice_loss(lg, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(x)
        sched.step()
        vd, vi = pooled_dice_iou(predict_probs(model, va_imgs), va_masks)
        hist.append(dict(epoch=ep, loss=tot / len(tr_imgs), val_dice=vd, val_iou=vi))
        if vd > best:
            best, bad, best_state = vd, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"[{tag}] ep {ep}/{epochs} loss {tot / len(tr_imgs):.4f} val_dice {vd:.4f} (best {best:.4f})")
        if bad >= patience:
            print(f"[{tag}] erta to'xtatish: ep {ep}"); break
    model.load_state_dict(best_state)
    return model, dict(history=hist, best_val_dice=best, epochs_run=len(hist), best_epoch=int(np.argmax([h["val_dice"] for h in hist]) + 1),
                       encoder_weights=wts, train_time_s=round(time.time() - t0, 1))

def run_unet_stenosis(enc, flt, seed):
    run_id = f"unet_{enc}_{flt}_s{seed}"
    done = load_done(run_id)
    if done:
        print("o'tkazildi (tayyor):", run_id); return done
    tr_i, tr_m = load_arrays(SPL["train"], flt); va_i, va_m = load_arrays(SPL["val"], flt)
    model, info = train_unet(enc, tr_i, tr_m, va_i, va_m, seed, P["unet_epochs"], P["unet_patience"], run_id)
    res = dict(id=run_id, family="U-Net", model=f"U-Net/{enc}", filter=flt, seed=seed,
               params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 2), **info)
    ck = RUNS / run_id; ck.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": dict(encoder=enc, filter=flt, in_channels=1, size=SZ)}, ck / "best.pt")
    res["weights"] = str(ck / "best.pt")
    for sp in ("val", "test"):
        imgs, masks = (va_i, va_m) if sp == "val" else load_arrays(SPL[sp], flt)
        probs = predict_probs(model, imgs)
        d, i_ = pooled_dice_iou(probs, masks)
        preds = [prob_to_boxes(p, rec["W"], rec["H"], UNET["seg_bin_thr"], UNET["min_area"], UNET["score_mode"]) for p, rec in zip(probs, SPL[sp])]
        ev = evaluate_detections(preds, [gt_boxes(r) for r in SPL[sp]], ci=(sp == "test"))
        ev.update(seg_dice=d, seg_iou=i_); res[sp] = ev
    json.dump(res, open(run_file(run_id), "w"), indent=1)
    print(run_id, "val mAP50 = %.3f | test mAP50 = %.3f | test Dice = %.3f" % (res["val"]["map50"], res["test"]["map50"], res["test"]["seg_dice"]))
    return res

unet_results = []
if RUN_UNET:
    for flt in FILTERS:
        for enc in UNET_ENCODERS:
            for sd in SEEDS:
                unet_results.append(run_unet_stenosis(enc, flt, sd))

# %% [markdown]
# ## 6. Tomir segmentatsiyasi U-Neti (shifokor tizimi uchun)
# ARCADE `syntax` qismidan tomir maskasi (barcha segmentlar birlashmasi) o'qitiladi. Bu model
# stenoz joyidagi tomir diametrini o'lchash (foizli torayish) uchun tizimga eksport qilinadi.
# **Eslatma:** ARCADE da klinik "% torayish" etiketi yo'q, shuning uchun torayish foizi bu yerda
# *baholanmaydi* — faqat tomir segmentatsiyasi sifati (Dice/IoU) o'lchanadi.

# %%
vessel_result = None
if RUN_VESSEL and syn_dirs:
    run_id = f"unet_vessel_{VESSEL_FILTER}_s{SEEDS[0]}"
    vessel_result = load_done(run_id)
    if vessel_result is None:
        vrec, vproto = make_splits(syn_dirs)
        tr_i, tr_m = load_arrays(vrec["train"], VESSEL_FILTER); va_i, va_m = load_arrays(vrec["val"], VESSEL_FILTER)
        model, info = train_unet(UNET_ENCODERS[0], tr_i, tr_m, va_i, va_m, SEEDS[0], P["unet_epochs"], P["unet_patience"], run_id)
        vessel_result = dict(id=run_id, family="U-Net", task="vessel_segmentation", filter=VESSEL_FILTER, protocol=vproto,
                             n_train=len(vrec["train"]), n_val=len(vrec["val"]), n_test=len(vrec["test"]), **info)
        for sp in ("val", "test"):
            imgs, masks = (va_i, va_m) if sp == "val" else load_arrays(vrec[sp], VESSEL_FILTER)
            d, i_ = pooled_dice_iou(predict_probs(model, imgs), masks); vessel_result[sp] = dict(dice=d, iou=i_)
        torch.save({"model": model.state_dict(), "meta": dict(encoder=UNET_ENCODERS[0], in_channels=1, size=SZ, filter=VESSEL_FILTER,
                                                              input_norm="gray/255", task="vessel_segmentation")}, MODELS / "unet_vessel_best.pt")
        json.dump(vessel_result, open(run_file(run_id), "w"), indent=1)
    print("Tomir U-Neti:", {k: vessel_result[k] for k in ("val", "test")})
elif RUN_VESSEL:
    print("OGOHLANTIRISH: 'syntax' qismi topilmadi — tomir U-Neti o'tkazib yuborildi.")

# %% [markdown]
# ## 5b. Kuchaytirilgan YOLO (yuqori ruxsat + angiografiyaga moslangan augmentatsiya)
# Tanlangan eng yaxshi filtrda (val mAP50 bo'yicha) kattaroq model va tasvir o'lchami bilan qo'shimcha o'qitish.
# Bu — Huang va boshq. kabi ishlar ishlatgan yo'nalish; farqi shuki, baholash bizning yagona baholagichda.

# %%
RUN_YOLO_BIG = True
YOLO_BIG = [("yolov8s", 960), ("yolov8m", 800)]          # (model, imgsz)
YOLO_BIG_EXTRA = dict(degrees=10, translate=0.1, scale=0.3, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=15,
                      hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, box=9.0, cls=1.5, cos_lr=True, lr0=0.005, warmup_epochs=3)
if P["max_train"]:                                         # quick profil: faqat bitta kichik sinov
    YOLO_BIG = YOLO_BIG[:1]
big_results = []
_cand = [r for r in yolo_results if r and r.get("val")]
if RUN_YOLO_BIG and _cand:
    best_flt = max(_cand, key=lambda r: r["val"]["map50"])["filter"]
    print("Kuchaytirilgan YOLO uchun tanlangan filtr:", best_flt)
    for mn, isz in YOLO_BIG:
        big_results.append(run_yolo(mn, best_flt, SEEDS[0], imgsz=isz, extra=YOLO_BIG_EXTRA, tag=f"_big{isz}"))
    if CLEAN_FILTERED_DS and (DS_DIR / best_flt).exists():
        shutil.rmtree(DS_DIR / best_flt, ignore_errors=True)
yolo_results += big_results

# %% [markdown]
# ## 5c. Gibrid algoritm: YOLO + U-Net (WBF) + tomir maskasi bilan filtrlash
# 1. YOLO (TTA bilan yoki yo'q) va U-Net (gorizontal-flip TTA) ramkalari **Weighted Boxes Fusion** bilan birlashtiriladi:
#    ikkala model topgan ramka yuqori ishonch oladi, faqat bittasi topgani pasaytiriladi.
# 2. Tomir U-Net maskasi bilan ramka ichidagi tomir ulushi hisoblanadi; tomirdan tashqaridagi ramkalar ishonchi kamaytiriladi.
# 3. Giperparametrlar (IoU chegarasi, U-Net og'irligi, TTA, filtr kuchi) **faqat val** da tanlanadi, test'da o'zgarmaydi.

# %%
import itertools

def _iou1(a, b):
    return float(_iou_matrix(np.asarray([a[:4]], float), np.asarray([b[:4]], float))[0, 0])

def wbf(box_lists, weights, iou_thr=0.5):
    """box_lists[m] = [[x,y,w,h,s],...]. Qaytaradi birlashgan [[x,y,w,h,s],...].
    Birlashgan ishonch = sum_m (w_m * max_s_m) / sum_m w_m  -> bitta model topgan ramka avtomatik pasayadi."""
    items = [(b, m) for m, bl in enumerate(box_lists) for b in bl]
    items.sort(key=lambda t: -t[0][4] * weights[t[1]])
    clusters = []                                          # har biri: dict(fused=[x,y,w,h], members=[(box,m)])
    for b, m in items:
        hit = None; best = iou_thr
        for c in clusters:
            v = _iou1(c["fused"], b)
            if v >= best:
                best, hit = v, c
        if hit is None:
            clusters.append(dict(fused=list(b[:4]), members=[(b, m)]))
        else:
            hit["members"].append((b, m))
            ws = np.array([bb[4] * weights[mm] for bb, mm in hit["members"]]); ws = ws / max(ws.sum(), 1e-9)
            hit["fused"] = list((np.array([bb[:4] for bb, _ in hit["members"]]) * ws[:, None]).sum(0))
    out = []; wsum = float(sum(weights))
    for c in clusters:
        per = {}
        for bb, mm in c["members"]:
            per[mm] = max(per.get(mm, 0.0), bb[4])
        score = sum(weights[mm] * sc for mm, sc in per.items()) / wsum
        out.append([*c["fused"], float(score)])
    return out

def vessel_gate(boxes, vprob, W, H, alpha, f0=0.10, thr=0.5):
    """Ramka ichidagi tomir ulushi f < f0 bo'lsa ishonch alpha..1 oralig'ida kamayadi (alpha=1: gating yo'q)."""
    if alpha >= 1.0 or vprob is None:
        return boxes
    h, w = vprob.shape; vb = vprob >= thr; out = []
    for x, y, bw, bh, s in boxes:
        x1, y1 = int(max(0, x * w / W)), int(max(0, y * h / H)); x2, y2 = int(min(w, np.ceil((x + bw) * w / W))), int(min(h, np.ceil((y + bh) * h / H)))
        frac = float(vb[y1:y2, x1:x2].mean()) if (x2 > x1 and y2 > y1) else 0.0
        out.append([x, y, bw, bh, s * (alpha + (1 - alpha) * min(1.0, frac / f0))])
    return out

def unet_probs_tta(model, imgs):
    p = predict_probs(model, imgs)
    pf = predict_probs(model, [im[:, ::-1].copy() for im in imgs])
    return [(a + b[:, ::-1]) / 2.0 for a, b in zip(p, pf)]

def yolo_boxes(model, root, sp, recs, tta, imgsz):
    out = []
    for rec in recs:
        r = model.predict(str(root / "images" / sp / f"{Path(rec['file']).stem}.png"), imgsz=imgsz, conf=YOLO["eval_conf"],
                          iou=YOLO["eval_iou"], augment=bool(tta), verbose=False)[0]
        b = r.boxes
        if b is None or not len(b): out.append([]); continue
        xy, cf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
        out.append([[x1, y1, x2 - x1, y2 - y1, float(c)] for (x1, y1, x2, y2), c in zip(xy, cf)])
    return out

def hybrid_predict(cfg, ybx, ubx, vprobs, recs):
    res = []
    for i, rec in enumerate(recs):
        lists = [ybx[cfg["tta"]][i], ubx[i]]
        fused = wbf(lists, [1.0 - cfg["w_unet"], cfg["w_unet"]], cfg["iou"])
        res.append(vessel_gate(fused, vprobs[i] if vprobs else None, rec["W"], rec["H"], cfg["alpha"]))
    return res

hybrid_result = None
_ys = [r for r in yolo_results if r and r.get("val")]
_us = [r for r in unet_results if r and r.get("val")]
if _ys and _us and not os.environ.get("CS_SKIP_HYBRID"):
    by = max(_ys, key=lambda r: r["val"]["map50"]); bu = max(_us, key=lambda r: r["val"]["map50"])
    yroot = build_yolo_ds(by["filter"]); isz = by.get("imgsz", YOLO["imgsz"])
    from ultralytics import YOLO as _Yh
    ym = _Yh(by["weights"])
    um, _ = make_unet(UNET_ENCODERS[0]); um.load_state_dict(torch.load(bu["weights"], map_location=DEVICE, weights_only=False)["model"]); um.to(DEVICE).eval()
    vm = None; vpath = MODELS / "unet_vessel_best.pt"
    if vpath.exists():
        vm, _ = make_unet(UNET_ENCODERS[0]); vm.load_state_dict(torch.load(vpath, map_location=DEVICE, weights_only=False)["model"]); vm.to(DEVICE).eval()
    cache = {}
    for sp in ("val", "test"):
        recs = SPL[sp]
        uimgs, _m = load_arrays(recs, bu["filter"])
        uprob = unet_probs_tta(um, uimgs)
        ubx = [prob_to_boxes(p, r["W"], r["H"], UNET["seg_bin_thr"], UNET["min_area"], UNET["score_mode"]) for p, r in zip(uprob, recs)]
        vprobs = None
        if vm is not None:
            vimgs, _m = load_arrays(recs, VESSEL_FILTER); vprobs = predict_probs(vm, vimgs)
        ybx = {False: yolo_boxes(ym, yroot, sp, recs, False, isz), True: yolo_boxes(ym, yroot, sp, recs, True, isz)}
        cache[sp] = (recs, ybx, ubx, vprobs, [gt_boxes(r) for r in recs])
    def score(cfg, sp, ci=False):
        recs, ybx, ubx, vprobs, gts = cache[sp]
        ev = evaluate_detections(hybrid_predict(cfg, ybx, ubx, vprobs, recs), gts, ci=ci)
        return ev
    grid = [dict(iou=a, w_unet=b, tta=c, alpha=d) for a, b, c, d in itertools.product([0.4, 0.5, 0.6], [0.3, 0.5, 0.7], [False, True], [1.0, 0.6, 0.3, 0.0] if vm is not None else [1.0])]
    scored = []
    for cfg in grid:
        ev = score(cfg, "val")
        if ev: scored.append((0.5 * ev["map50"] + 0.5 * ev["map50_95"], cfg, ev))
    scored.sort(key=lambda t: -t[0])
    best_cfg = scored[0][1]
    print("Gibrid: val bo'yicha eng yaxshi sozlama:", best_cfg)
    val_ev, test_ev = score(best_cfg, "val"), score(best_cfg, "test", ci=True)
    # ablatsiya (test): har bir komponent qo'shgan hissa
    abl = {}
    for name, cfg in {"YOLO only": dict(iou=0.5, w_unet=0.0, tta=False, alpha=1.0), "YOLO+TTA": dict(iou=0.5, w_unet=0.0, tta=True, alpha=1.0),
                      "YOLO+U-Net (WBF)": dict(best_cfg, alpha=1.0), "Hybrid (+vessel gate)": best_cfg}.items():
        try:
            e = score(cfg, "test"); abl[name] = dict(map50=e["map50"], map50_95=e["map50_95"], f1=e["f1"])
        except Exception as ex:
            abl[name] = None
    hybrid_result = dict(id="hybrid", family="Hybrid", model=f"{by['model']}+U-Net/{UNET_ENCODERS[0]}", filter=by["filter"], seed=SEEDS[0],
                         val=val_ev, test=test_ev, config=best_cfg, components=dict(yolo=by["id"], unet=bu["id"], vessel=vm is not None),
                         ablation=abl, weights="")
    json.dump(hybrid_result, open(run_file("hybrid"), "w"), indent=1)
    json.dump(dict(config=best_cfg, conf_threshold=val_ev.get("conf"), yolo_filter=by["filter"], yolo_imgsz=isz, unet_filter=bu["filter"], unet_size=SZ,
                   unet_seg_thr=UNET["seg_bin_thr"], unet_min_area=UNET["min_area"], vessel_filter=VESSEL_FILTER, gate_f0=0.10),
              open(MODELS / "hybrid_config.json", "w"), indent=1)
    if bu.get("weights") and Path(bu["weights"]).exists():
        shutil.copy(bu["weights"], MODELS / "unet_stenosis_best.pt")
    print("Gibrid test: mAP50=%.3f mAP50-95=%.3f F1=%.3f" % (test_ev["map50"], test_ev["map50_95"], test_ev["f1"]))
    print("Ablatsiya (test):", json.dumps(abl, indent=1))

# %% [markdown]
# ## 5d. V2 (faqat `CS_MODE=v2`): vessel-prior kirish, YOLO11, ansambl
# **G'oya.** (1) YOLO ga 3 kanalli kirish: [asl, CLAHE, tomir ehtimoli] — tomir U-Net i (ARCADE `syntax`) bashorati
# stenoz detektoriga *anatomik oldindan ma'lumot* beradi. (2) Arxitektura xilma-xilligi: YOLOv8m@800 + YOLO11m.
# (3) Bir nechta seed (o'rtacha ± std). (4) Ansambl: top-K YOLO + U-Net lar WBF bilan, giperparametrlar faqat val da.
# Hamma raqam yagona baholagich bilan; test faqat bir marta.

# %%
EXTRA = {}
v2_results = []
if MODE == "v2":
    vpath = MODELS / "unet_vessel_best.pt"
    assert vpath.exists(), "Tomir U-Net topilmadi: RUN_VESSEL=True va 'syntax' bo'limi kerak"
    VP_MODEL, _ = make_unet(UNET_ENCODERS[0])
    VP_MODEL.load_state_dict(torch.load(vpath, map_location=DEVICE, weights_only=False)["model"]); VP_MODEL.to(DEVICE).eval()

    def make_vp(rec):
        """3 kanal (BGR yozuvi): B = tomir ehtimoli*255, G = CLAHE, R = asl kulrang."""
        g = read_gray(rec["path"]); H0, W0 = g.shape
        sm = cv2.resize(g, (SZ, SZ), interpolation=cv2.INTER_AREA)
        vp = predict_probs(VP_MODEL, [sm], bs=1)[0]
        vp = cv2.resize(vp, (W0, H0), interpolation=cv2.INTER_LINEAR)
        return np.dstack([np.clip(vp * 255, 0, 255).astype(np.uint8), f_clahe(g), g])

    V2_YOLO = [("yolov8m", "raw", 800, [42, 43]), ("yolov8m", "vp", 800, [42, 43]), ("yolo11m", "raw", 640, [42])]
    if os.environ.get("CS_V2_LITE") == "1":
        V2_YOLO = [("yolov8m", "vp", 800, [42]), ("yolov8m", "raw", 800, [42])]
    if P["max_train"]:
        V2_YOLO = [("yolov8n", "raw", 640, [42]), ("yolov8n", "vp", 640, [42])]      # quick: faqat tutashuvni tekshirish
    for mn, flt, isz, seeds_ in V2_YOLO:
        for sd in seeds_:
            v2_results.append(run_yolo(mn, flt, sd, imgsz=isz, extra=YOLO_BIG_EXTRA, tag=f"_v2_{isz}"))
        if (DS_DIR / flt).exists() and CLEAN_FILTERED_DS:
            pass                                  # ansambl uchun tasvirlar kerak: o'chirmaymiz
    yolo_results += v2_results

    # ---- seed bo'yicha o'rtacha ± std (test mAP50 / mAP50-95)
    import statistics as _st
    groups = {}
    for r in v2_results:
        groups.setdefault((r["model"], r["filter"], r.get("imgsz")), []).append(r)
    summ = []
    for (mn, flt, isz), rs in groups.items():
        m50 = [r["test"]["map50"] for r in rs]; m95 = [r["test"]["map50_95"] for r in rs]
        sd_ = lambda xs: (_st.stdev(xs) if len(xs) > 1 else None)
        summ.append(dict(model=mn, filter=flt, imgsz=isz, n_seeds=len(rs), seeds=[r["seed"] for r in rs],
                         test_map50_mean=float(np.mean(m50)), test_map50_std=sd_(m50),
                         test_map50_95_mean=float(np.mean(m95)), test_map50_95_std=sd_(m95)))
    for r in unet_results:
        pass
    um50 = [r["test"]["map50"] for r in unet_results if r and r.get("test")]
    if um50:
        summ.append(dict(model="U-Net/resnet34", filter="raw", imgsz=None, n_seeds=len(um50), test_map50_mean=float(np.mean(um50)),
                         test_map50_std=(_st.stdev(um50) if len(um50) > 1 else None)))
    EXTRA["v2"] = dict(summary=summ)
    print("V2 xulosa:", json.dumps(summ, indent=1))

    try:
        # ---- ansambl (tez WBF: toza python, har manbadan top-25 quti)
        CAP = 25
        def _iou_f(a, b):
            iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            if iw <= 0 or ih <= 0: return 0.0
            i = iw * ih; return i / (a[2] * a[3] + b[2] * b[3] - i)
        def wbf_fast(lists, weights, iou_thr):
            items = [(b, m) for m, bl in enumerate(lists) for b in bl]
            items.sort(key=lambda t: -t[0][4] * weights[t[1]]); cl = []
            for b, m in items:
                hit, best = None, iou_thr
                for c in cl:
                    v = _iou_f(c[0], b)
                    if v >= best: best, hit = v, c
                if hit is None: cl.append([list(b[:4]), [(b, m)]])
                else:
                    hit[1].append((b, m)); ws = [bb[4] * weights[mm] for bb, mm in hit[1]]; sw = max(sum(ws), 1e-9)
                    hit[0] = [sum(bb[j] * w_ for (bb, _), w_ in zip(hit[1], ws)) / sw for j in range(4)]
            out, wsum = [], float(sum(weights))
            for fused, mem in cl:
                per = {}
                for bb, mm in mem: per[mm] = max(per.get(mm, 0.0), bb[4])
                out.append([*fused, sum(weights[mm] * sc for mm, sc in per.items()) / wsum])
            return out

        from ultralytics import YOLO as _Yv
        ycands = sorted([r for r in yolo_results if r and r.get("val") and Path(r["weights"]).exists()], key=lambda r: -r["val"]["map50"])[:3]
        ucands = sorted([r for r in unet_results if r and r.get("val")], key=lambda r: -r["val"]["map50"])[:2]
        print("Ansambl a'zolari: YOLO", [r["id"] for r in ycands], "| U-Net", [r["id"] for r in ucands])
        cache = {}
        for sp in ("val", "test"):
            recs = SPL[sp]; ybx = []; 
            for r in ycands:
                ym = _Yv(r["weights"]); root = build_yolo_ds(r["filter"]); isz = r.get("imgsz", YOLO["imgsz"])
                per_tta = {}
                for tta in (False, True):
                    bl = yolo_boxes(ym, root, sp, recs, tta, isz)
                    per_tta[tta] = [sorted(b, key=lambda t: -t[4])[:CAP] for b in bl]
                ybx.append(per_tta)
            ubx = []
            for r in ucands:
                um, _ = make_unet(UNET_ENCODERS[0]); um.load_state_dict(torch.load(r["weights"], map_location=DEVICE, weights_only=False)["model"]); um.to(DEVICE).eval()
                uim, _m = load_arrays(recs, r["filter"]); pr = unet_probs_tta(um, uim)
                ubx.append([sorted(prob_to_boxes(p, rec["W"], rec["H"], UNET["seg_bin_thr"], UNET["min_area"], UNET["score_mode"]), key=lambda t: -t[4])[:CAP] for p, rec in zip(pr, recs)])
            vim, _m = load_arrays(recs, VESSEL_FILTER); vpr = predict_probs(VP_MODEL, vim)
            cache[sp] = (recs, ybx, ubx, vpr, [gt_boxes(r) for r in recs])
        def v2_predict(cfg, sp):
            recs, ybx, ubx, vpr, _g = cache[sp]; k = min(cfg["k"], len(ybx)); res = []
            for i, rec in enumerate(recs):
                lists = [ybx[j][cfg["tta"]][i] for j in range(k)] + [u[i] for u in ubx]
                wy = (1.0 - cfg["w_unet"]) / k; wu = cfg["w_unet"] / max(1, len(ubx))
                fused = wbf_fast(lists, [wy] * k + [wu] * len(ubx), cfg["iou"])
                res.append(vessel_gate(fused, vpr[i], rec["W"], rec["H"], cfg["alpha"]))
            return res
        def v2_score(cfg, sp, ci=False):
            return evaluate_detections(v2_predict(cfg, sp), cache[sp][4], ci=ci)
        grid = [dict(iou=a, w_unet=b, tta=c, alpha=d, k=e) for a, b, c, d, e in itertools.product([0.5, 0.6], [0.25, 0.5], [False, True], [1.0, 0.5], [1, 2, 3])]
        scored = []
        for cfg in grid:
            ev = v2_score(cfg, "val")
            if ev: scored.append((0.5 * ev["map50"] + 0.5 * ev["map50_95"], cfg, ev))
        scored.sort(key=lambda t: -t[0]); best_cfg = scored[0][1]
        print("V2 ansambl: val bo'yicha eng yaxshi sozlama:", best_cfg)
        val_ev, test_ev = v2_score(best_cfg, "val"), v2_score(best_cfg, "test", ci=True)
        abl = {}
        for name, cfg in {"best single YOLO (via WBF)": dict(best_cfg, k=1, w_unet=0.0, tta=False, alpha=1.0),
                          "+TTA": dict(best_cfg, k=1, w_unet=0.0, alpha=1.0),
                          "+YOLO ensemble": dict(best_cfg, w_unet=0.0, alpha=1.0),
                          "+U-Net": dict(best_cfg, alpha=1.0),
                          "+vessel gate (full)": best_cfg}.items():
            try:
                e = v2_score(cfg, "test"); abl[name] = dict(map50=e["map50"], map50_95=e["map50_95"], f1=e["f1"])
            except Exception:
                abl[name] = None
        hybrid_result = dict(id="hybrid_v2", family="Hybrid", model=f"ens(YOLO x{min(best_cfg['k'], len(ycands))} + U-Net x{len(ucands)})",
                             filter="mixed", seed=SEEDS[0], val=val_ev, test=test_ev, config=best_cfg,
                             components=dict(yolo=[r["id"] for r in ycands], unet=[r["id"] for r in ucands]), ablation=abl, weights="")
        json.dump(hybrid_result, open(run_file("hybrid_v2"), "w"), indent=1)
        print("V2 ansambl test: mAP50=%.3f mAP50-95=%.3f F1=%.3f" % (test_ev["map50"], test_ev["map50_95"], test_ev["f1"]))
        print("Ablatsiya (test):", json.dumps(abl, indent=1))
        # ---- eksport: ansambl a'zolari (U-Net lar fp16) + konfiguratsiya
        comp = dict(config=best_cfg, cap=CAP, conf_threshold=val_ev.get("conf"), yolo=[], unet=[], vessel="unet_vessel_best.pt", vessel_filter=VESSEL_FILTER,
                    unet_seg_thr=UNET["seg_bin_thr"], unet_min_area=UNET["min_area"], gate_f0=0.10)
        for i, r in enumerate(ycands[:best_cfg["k"]]):
            fn = f"v2_yolo{i}.pt"; shutil.copy(r["weights"], MODELS / fn)
            comp["yolo"].append(dict(file=fn, filter=r["filter"], imgsz=r.get("imgsz", YOLO["imgsz"]), model=r["model"]))
        for i, r in enumerate(ucands):
            fn = f"v2_unet{i}.pt"; ck = torch.load(r["weights"], map_location="cpu", weights_only=False)
            ck["model"] = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["model"].items()}; torch.save(ck, MODELS / fn)
            comp["unet"].append(dict(file=fn, filter=r["filter"]))
        json.dump(comp, open(MODELS / "hybrid_v2_config.json", "w"), indent=1)
    except Exception:
        import traceback; traceback.print_exc()
        print('OGOHLANTIRISH: ansambl bosqichi xato bilan to\'xtadi; YOLO/U-Net natijalari saqlandi va results.json yoziladi.')

# %% [markdown]
# ## 7. Yig'ish: results.json, jadval, grafiklar, model vaznlari

# %%
all_det = [r for r in (yolo_results + unet_results + ([hybrid_result] if hybrid_result else [])) if r and r.get("val")]
def row(r):
    t, v = r["test"], r["val"]
    return dict(family=r["family"], model=r["model"], filter=r["filter"], seed=r["seed"],
                val_mAP50=v["map50"], test_mAP50=t["map50"], test_mAP50_95=t["map50_95"], test_P=t.get("precision"),
                test_R=t.get("recall"), test_F1=t.get("f1"), test_conf=t.get("conf"), best_epoch=r.get("best_epoch"), params_M=r.get("params_m"))
table = pd.DataFrame([row(r) for r in all_det])
best_y = best_u = None
if len(table):
    table.sort_values("val_mAP50", ascending=False).to_csv(WORK / "results_table.csv", index=False)
    print(table.sort_values("val_mAP50", ascending=False).round(3).to_string(index=False))

def versions():
    v = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__)
    for n in ("ultralytics", "segmentation_models_pytorch"):
        try: v[n] = __import__(n).__version__
        except Exception: pass
    return v

EXTRA = globals().get("EXTRA", {})
meta = dict(mode=MODE, date=datetime.datetime.now().isoformat(timespec="seconds"), profile=PROFILE, protocol=PROTOCOL,
            n_train=len(SPL["train"]), n_val=len(SPL["val"]), n_test=len(SPL["test"]),
            seeds=SEEDS, gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"), versions=versions(),
            filter_params=FP, unet=UNET, yolo=YOLO, profile_params=P)
strip = lambda r: {k: v for k, v in r.items() if k not in ("weights",)}
json.dump(dict(meta=meta, detection=[strip(r) for r in all_det],
               vessel_unet=strip(vessel_result) if vessel_result else None, v2=EXTRA.get("v2")), open(WORK / "results.json", "w"), indent=1)

# --- grafiklar ---
if len(table):
    piv = table.groupby(["model", "filter"])["test_mAP50"].mean().unstack(0).reindex(FILTERS)
    ax = piv.plot(kind="bar", figsize=(9, 4.5), rot=20); ax.set_ylabel("mAP@0.5 (test)"); ax.set_xlabel("Preprocessing filter")
    ax.set_title("Detection accuracy by filter and model"); ax.grid(axis="y", alpha=.3); plt.tight_layout(); plt.savefig(FIGS / "fig_map50_by_filter.png", dpi=200); plt.close()

    best_y = max([r for r in all_det if r["family"] == "YOLOv8"], key=lambda r: r["val"]["map50"], default=None)
    best_u = max([r for r in all_det if r["family"] == "U-Net"], key=lambda r: r["val"]["map50"], default=None)
    plt.figure(figsize=(5.2, 4.6)); x = np.linspace(0, 1, 101)
    for r, c in ((best_y, "tab:red"), (best_u, "tab:blue")):
        if r: plt.plot(x, r["test"]["pr_curve"], c=c, label=f'{r["model"]} + {r["filter"]} (AP50={r["test"]["map50"]:.3f})')
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.xlim(0, 1); plt.ylim(0, 1.02); plt.grid(alpha=.3); plt.legend(fontsize=8)
    plt.title("Precision–Recall (IoU 0.5, test)"); plt.tight_layout(); plt.savefig(FIGS / "fig_pr_best.png", dpi=200); plt.close()

    # sifat jihatdan misollar: GT (yashil), YOLO (qizil), U-Net (ko'k)
    if best_y and best_u and best_y["filter"] in PIPELINES and best_u["filter"] in PIPELINES:
        from ultralytics import YOLO as _Y
        ym = _Y(best_y["weights"]) if Path(best_y["weights"]).exists() else None
        sd_ = torch.load(best_u["weights"], map_location=DEVICE, weights_only=False)
        um, _ = make_unet(UNET_ENCODERS[0]); um.load_state_dict(sd_["model"]); um.to(DEVICE).eval()
        recs = [r for r in SPL["test"] if gt_boxes(r)][:6]
        fig, axs = plt.subplots(2, 3, figsize=(12, 8))
        for ax, rec in zip(axs.ravel(), recs):
            g = read_gray(rec["path"]); ax.imshow(g, cmap="gray"); ax.axis("off")
            for (x_, y_, w_, h_) in gt_boxes(rec): ax.add_patch(plt.Rectangle((x_, y_), w_, h_, fill=False, ec="lime", lw=2))
            if ym is not None:
                r_ = ym.predict(cv2.cvtColor(apply_filter(g, best_y["filter"]), cv2.COLOR_GRAY2BGR), imgsz=best_y.get("imgsz", YOLO["imgsz"]), conf=best_y["test"]["conf"] or 0.25, verbose=False)[0]
                for b in r_.boxes.xyxy.cpu().numpy(): ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=1.5, ls="--"))
            pr = predict_probs(um, [cv2.resize(apply_filter(g, best_u["filter"]), (SZ, SZ), interpolation=cv2.INTER_AREA)])[0]
            for b in prob_to_boxes(pr, rec["W"], rec["H"], UNET["seg_bin_thr"], UNET["min_area"]):
                if b[4] >= (best_u["test"]["conf"] or 0.3): ax.add_patch(plt.Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec="cyan", lw=1.5, ls=":"))
        fig.suptitle("Green: ground truth · Red dashed: YOLOv8 · Cyan dotted: U-Net", fontsize=12)
        plt.tight_layout(); plt.savefig(FIGS / "fig_qualitative.png", dpi=170); plt.close()

# --- eksport ---
if best_y and Path(best_y["weights"]).exists():
    shutil.copy(best_y["weights"], MODELS / "yolo_best.pt")
    json.dump(dict(model=best_y["model"], filter=best_y["filter"], conf_threshold=best_y["test"].get("conf"),
                   selected_by="val mAP50", filter_params=FP, imgsz=best_y.get("imgsz", YOLO["imgsz"])), open(MODELS / "yolo_best_meta.json", "w"), indent=1)
with zipfile.ZipFile(WORK / "coroscan_models.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in MODELS.glob("*"): z.write(f, f.name)
    z.write(WORK / "results.json", "results.json")
print("\nTAYYOR. Yuklab oling: results.json, results_table.csv, figures/, coroscan_models.zip")
