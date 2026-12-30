#!/usr/bin/env python3
"""
Corneal Neurotrophic Keratopathy (NK) stage & progression detector.

Single-file, self-contained pipeline:
  - Attempts public dataset downloads (Kaggle / HuggingFace), falls back gracefully
  - Generates procedural synthetic NK images (Mackie/Dua stages 0..5) + patient series
  - Classical image-processing staging (fluorescein proxy + stromal opacity)
  - Optional ML classifier (RandomForest on hand-crafted features)
  - Longitudinal progression analysis (healing / stable / worsening)

Usage:
  python nk_detector.py download
  python nk_detector.py generate --n 40
  python nk_detector.py evaluate
  python nk_detector.py train
  python nk_detector.py analyze  path/to/image.png
  python nk_detector.py batch    path/to/folder
  python nk_detector.py progression path/to/patient_folder
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).resolve().parent
DATA_DIR  = ROOT / "data"
RAW_DIR   = DATA_DIR / "raw"
SYNTH_DIR = DATA_DIR / "synthetic"
PROC_DIR  = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"

for _d in (RAW_DIR, SYNTH_DIR, PROC_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 512

STAGE_NAMES = {
    0: "healthy",
    1: "punctate_keratopathy",
    2: "epithelial_defect",
    3: "corneal_ulcer",
    4: "corneal_abscess",
    5: "perforation",
}

# ===========================================================================
# 1. SYNTHETIC IMAGE GENERATOR
# ===========================================================================
def _det_seed(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode()).digest()[:4], "big")


def _base_eye(rng, size=IMG_SIZE):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    r = np.hypot(x - cx, y - cy)
    img = np.zeros((size, size, 3), np.float32)
    img[:] = (0.92, 0.86, 0.82)  # sclera

    vein_mask = (r > 205) & (r < 245)
    vein = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.5)
    vein = np.clip(vein, 0, None)
    for c in range(3):
        img[..., c] = np.where(
            vein_mask,
            img[..., c] * (1 - 0.35 * vein) + (0.80, 0.55, 0.52)[c] * 0.35 * vein,
            img[..., c],
        )

    ang = np.arctan2(y - cy, x - cx)
    n_fib = rng.integers(40, 90)
    fib = 0.5 + 0.5 * np.sin(ang * n_fib + rng.uniform(0, 6))
    rad = 0.5 + 0.5 * np.sin(r * 0.15)
    tex = np.clip(0.55 * fib + 0.45 * rad, 0, 1)

    base_iris = rng.uniform((0.42, 0.32, 0.21), (0.48, 0.38, 0.26))
    iris_mask = (r > 70) & (r < 190)
    iris_img = base_iris[None, None, :] * (0.55 + 0.6 * tex[..., None])
    img[iris_mask] = np.clip(iris_img, 0, 1)[iris_mask]

    img[r <= 70] = (0.03, 0.03, 0.04)
    img[(r > 185) & (r < 200)] *= 0.55

    spec = np.exp(-((x - cx * 0.6) ** 2 + (y - cy * 0.6) ** 2) / (2 * (size * 0.07) ** 2))
    img += 0.15 * spec[..., None]
    return np.clip(img, 0, 1).astype(np.float32), (cx, cy, 195.0)


def _blend(img, mask, color, alpha):
    m = mask.astype(np.float32)[..., None] * alpha
    img[:] = img * (1 - m) + np.asarray(color, np.float32)[None, None, :] * m


def _stromal_opacity(img, mask, strength):
    blurred = cv2.GaussianBlur(img, (0, 0), 15)
    overlay = blurred * (1 - strength) + np.ones_like(img) * strength
    m = mask.astype(np.float32)[..., None]
    img[:] = img * (1 - m) + overlay * m


def _apply_stage(img, rng, stage, limbus):
    size = img.shape[0]
    cx, cy, lr = limbus
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot(x - cx, y - cy)
    cornea = r < lr - 10

    green  = (0.15, 0.85, 0.30)
    yellow = (0.55, 0.80, 0.20)

    if stage == 0:
        return img

    if stage == 1:
        for _ in range(rng.integers(30, 80)):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(20, lr - 25)
            dx, dy = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
            rr = rng.uniform(2.0, 5.0)
            _blend(img, (np.hypot(x - dx, y - dy) < rr) & cornea, green, rng.uniform(0.6, 0.9))
        return img

    if stage == 2:
        ang = rng.uniform(0, 2 * np.pi); rad = rng.uniform(20, 60)
        dx, dy = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
        rr = rng.uniform(35, 65)
        noise = cv2.GaussianBlur(
            np.random.RandomState(rng.integers(0, 10**6)).normal(0, 1, (size, size)).astype(np.float32),
            (0, 0), 8)
        patch = (np.hypot(x - dx, y - dy) < rr + 8 * noise) & cornea
        _blend(img, patch, green, 0.9)
        for _ in range(rng.integers(10, 25)):
            ang2 = rng.uniform(0, 2 * np.pi); rad2 = rng.uniform(20, lr - 25)
            px, py = cx + rad2 * np.cos(ang2), cy + rad2 * np.sin(ang2)
            _blend(img, (np.hypot(x - px, y - py) < rng.uniform(1.5, 3.0)) & cornea, green, 0.7)
        return img

    if stage == 3:
        ang = rng.uniform(0, 2 * np.pi); rad = rng.uniform(0, 40)
        dx, dy = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
        rr = rng.uniform(50, 75)
        noise = cv2.GaussianBlur(
            np.random.RandomState(rng.integers(0, 10**6)).normal(0, 1, (size, size)).astype(np.float32),
            (0, 0), 8)
        d = np.hypot(x - dx, y - dy)
        core = (d < rr + 10 * noise) & cornea
        ring = (d < rr * 2.0) & cornea & ~core
        _stromal_opacity(img, ring, 0.50)
        _blend(img, core, yellow, 0.85)
        _blend(img, (d < rr * 0.4) & cornea, (0.9, 0.85, 0.6), 0.6)
        return img

    if stage == 4:
        ang = rng.uniform(0, 2 * np.pi); rad = rng.uniform(0, 35)
        dx, dy = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
        rr = rng.uniform(55, 90)
        noise = cv2.GaussianBlur(
            np.random.RandomState(rng.integers(0, 10**6)).normal(0, 1, (size, size)).astype(np.float32),
            (0, 0), 10)
        d = np.hypot(x - dx, y - dy)
        core = (d < rr + 12 * noise) & cornea
        ring = (d < rr * 2.2) & cornea & ~core
        _stromal_opacity(img, ring, 0.55)
        _blend(img, core, (0.85, 0.85, 0.55), 0.85)
        _blend(img, (d < rr * 0.5) & cornea, (0.95, 0.95, 0.9), 0.7)
        return img

    if stage == 5:
        d = np.hypot(x - cx, y - cy)
        rr = rng.uniform(30, 55)
        _stromal_opacity(img, (d < lr * 0.9) & cornea, 0.75)
        _blend(img, (d < rr * 0.5) & cornea, (0.05, 0.03, 0.03), 0.95)
        _blend(img, (d < rr) & cornea & ~((d < rr * 0.5)), yellow, 0.7)
        return img

    return img


def generate_eye(stage, seed=None):
    rng = np.random.RandomState(seed)
    img, limbus = _base_eye(rng)
    img = _apply_stage(img, rng, stage, limbus)
    img = np.clip(img + rng.normal(0, 0.008, img.shape), 0, 1)
    return (img * 255).astype(np.uint8), limbus


def _generate_longitudinal():
    base = SYNTH_DIR / "patients"
    base.mkdir(parents=True, exist_ok=True)
    panels = [
        ("P01_healing",   [3, 3, 2, 2, 1, 1, 0], [0, 7, 14, 21, 28, 35, 42]),
        ("P02_worsening", [1, 1, 2, 3, 3],       [0, 10, 20, 30, 40]),
        ("P03_stable",    [2, 2, 2, 2],          [0, 14, 28, 42]),
    ]
    for name, stages, days in panels:
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        for i, (st, day) in enumerate(zip(stages, days)):
            img, _ = generate_eye(st, seed=_det_seed(f"{name}-{i}"))
            Image.fromarray(img).save(d / f"day{day:03d}_stage{st}.png")


def generate_dataset(n_per_stage=40, seed=0):
    root = SYNTH_DIR
    manifest = []
    for stage in range(6):
        for i in range(n_per_stage):
            s = seed * 10000 + stage * 1000 + i
            img, limbus = generate_eye(stage, seed=s)
            p = root / f"stage{stage}" / f"img_{i:04d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            manifest.append({"path": str(p), "stage": stage, "limbus": limbus})
    _generate_longitudinal()
    with open(root / "manifest.json", "w") as f:
        json.dump(manifest, f)
    return manifest


# ===========================================================================
# 2. Dataset download (best-effort, no auth required for the fallbacks)
# ===========================================================================

# --- HuggingFace: public datasets, no auth needed ---
HF_CANDIDATES = [
    "keremberke/ocular-disease-classification",
    "keremberke/eye-disease-classification",
]

# --- Direct URLs: add your own Zenodo / Figshare / GitHub releases ---
# Format: (name, url)
DIRECT_URLS = [
    # Example:
    # ("corneal_ulcer_zenodo",
    #  "https://zenodo.org/record/XXXXXXX/files/corneal_ulcer.zip"),
]

# --- Kaggle: optional, needs ~/.kaggle/kaggle.json or KAGGLE_* env vars ---
KAGGLE_CANDIDATES = [
    "andrewmvd/corneal-ulcer",
    "prasetyowira/eye-disease",
]


def _download_medmnist(dest, max_per_dataset=500):
    """MedMNIST eye datasets (OCTMNIST, RetinaMNIST)  public, no auth."""
    try:
        import numpy as np
        from PIL import Image as PILImage
        from medmnist import OCTMNIST, RetinaMNIST
    except ImportError:
        print("[skip] medmnist: pip install medmnist")
        return False

    ok = False
    for cls, name in [(OCTMNIST, "octmnist"), (RetinaMNIST, "retinamnist")]:
        try:
            out = Path(dest) / name
            out.mkdir(parents=True, exist_ok=True)
            ds = cls(split="train", download=True, root=str(out))
            cnt = 0
            for i in range(min(len(ds), max_per_dataset)):
                arr, label = ds[i]
                img = PILImage.fromarray(np.array(arr))
                if img.mode != "RGB":
                    img = img.convert("RGB")
                lbl = int(np.array(label).ravel()[0])
                img.save(out / f"img_{i:05d}_label{lbl}.png")
                cnt += 1
            print(f"[ok] medmnist:{name} -> {cnt} images")
            ok = True
        except Exception as e:
            print(f"[skip] medmnist:{name}: {e}")
    return ok


def _download_hf(name, dest):
    try:
        from datasets import load_dataset
        ds = load_dataset(name)
        cnt = 0
        for split, d in ds.items():
            for item in d:
                img = item.get("image")
                if img is not None:
                    p = Path(dest) / f"{split}_{cnt:05d}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    img.save(p)
                    cnt += 1
        print(f"[ok] hf:{name} -> {cnt} images")
        return cnt > 0
    except Exception as e:
        print(f"[skip] hf:{name}: {e}")
        return False


def _download_direct(name, url, dest):
    """Download from a direct URL (Zenodo / Figshare / GitHub releases)."""
    try:
        import urllib.request
        dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
        target = dest / name
        urllib.request.urlretrieve(url, target)
        print(f"[ok] direct:{name} -> {target}")
        if str(target).endswith(".zip"):
            try:
                import zipfile
                with zipfile.ZipFile(target) as z:
                    z.extractall(dest)
                print(f"[ok] extracted {target}")
            except Exception:
                pass
        return True
    except Exception as e:
        print(f"[skip] direct:{name}: {e}")
        return False


def _download_kaggle(slug, dest):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        api.dataset_download_files(slug, path=str(dest), unzip=True)
        print(f"[ok] kaggle:{slug} -> {dest}"); return True
    except Exception as e:
        print(f"[skip] kaggle:{slug}: {e}"); return False


def auto_download(dest=None):
    """Try public datasets. No Kaggle token required  Kaggle is last."""
    dest = Path(dest or RAW_DIR); dest.mkdir(parents=True, exist_ok=True)
    roots = []

    # 1. MedMNIST  public, no auth, eye-related (primary fallback)
    if _download_medmnist(dest / "medmnist"):
        roots.append(str(dest / "medmnist"))

    # 2. HuggingFace  public datasets, no auth
    for name in HF_CANDIDATES:
        if _download_hf(name, dest / name.replace("/", "_")):
            roots.append(str(dest / name.replace("/", "_")))

    # 3. Direct URLs  user-configurable, no auth
    for name, url in DIRECT_URLS:
        if _download_direct(name, url, dest / "direct"):
            roots.append(str(dest / "direct"))

    # 4. Kaggle  only if a token happens to be configured
    for slug in KAGGLE_CANDIDATES:
        if _download_kaggle(slug, dest / slug.replace("/", "_")):
            roots.append(str(dest / slug.replace("/", "_")))

    if not roots:
        print("No public datasets downloaded  will use synthetic data.")
    return roots
# ===========================================================================
# 3. CORE IMAGE PROCESSING
# ===========================================================================
def load_image(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def detect_limbus(img_rgb):
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (7, 7), 1.5)
    cx, cy = w / 2.0, h / 2.0

    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - cx, y - cy)
    max_r = int(min(h, w) / 2) - 2
    bins = np.arange(0, max_r, 2)
    profile = np.zeros(len(bins), np.float32)
    for i, rb in enumerate(bins):
        m = (r >= rb) & (r < rb + 2)
        if m.any():
            profile[i] = gray[m].mean()

    grad = np.gradient(profile)
    start = max(0, len(profile) // 3)
    end = max(start + 1, len(profile) - 5)
    idx = int(np.argmax(grad[start:end]) + start)
    return (cx, cy, float(bins[idx]))


def fluorescein_map(img_rgb, limbus):
    cx, cy, lr = limbus
    h, w = img_rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cornea = np.hypot(x - cx, y - cy) < lr * 0.95
    R, G, B = img_rgb[..., 0], img_rgb[..., 1], img_rgb[..., 2]
    fluo = np.clip(G - 0.5 * (R + B), 0, None) * cornea.astype(np.float32)
    mx = float(fluo.max())
    if mx > 0:
        fluo /= mx
    return fluo, cornea


def _entropy(v, bins=64):
    if v.size == 0:
        return 0.0
    h, _ = np.histogram(v, bins=bins, range=(0, 1))
    p = h.astype(np.float64) / h.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _empty_features():
    return {k: 0.0 for k in
            ["fluo_area_frac", "largest_component_frac", "circularity",
             "stromal_opacity", "central_concentration", "fluo_entropy",
             "fluo_mean", "fluo_p95", "limbus_r"]}


def extract_features(img_rgb, limbus=None):
    if limbus is None:
        limbus = detect_limbus(img_rgb)
    cx, cy, lr = limbus
    h, w = img_rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - cx, y - cy)

    cornea = r < lr * 0.95
    total = float(cornea.sum()) + 1e-6
    fluo, _ = fluorescein_map(img_rgb, limbus)

    vals = fluo[cornea]
    if vals.size == 0:
        return _empty_features()

    p95 = float(np.percentile(vals, 95))
    thr = max(0.12, p95 * 0.35)
    uptake = (fluo > thr) & cornea
    area_frac = float(uptake.sum()) / total

    num, labels, stats, _ = cv2.connectedComponentsWithStats(uptake.astype(np.uint8), 8)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp = labels == largest
        comp_frac = float(stats[largest, cv2.CC_STAT_AREA]) / total
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = cv2.arcLength(cnts[0], True) if cnts else 1.0
        circ = float(np.clip(4 * np.pi * (comp_frac * total) / (perim ** 2 + 1e-6), 0, 1))
    else:
        comp_frac, circ = 0.0, 1.0

    iris_ring = (r > lr * 0.35) & (r < lr * 0.85)
    gray = img_rgb.mean(axis=2)
    if iris_ring.sum() > 0:
        mean_iris = float(gray[iris_ring].mean())
        opacity = float(np.clip((mean_iris - 0.30) / 0.55, 0, 1))
    else:
        opacity = 0.0

    central = r < lr * 0.5
    central_conc = float(fluo[central & cornea].sum()) / (float(fluo[cornea].sum()) + 1e-6)

    return {
        "fluo_area_frac": area_frac,
        "largest_component_frac": comp_frac,
        "circularity": circ,
        "stromal_opacity": opacity,
        "central_concentration": central_conc,
        "fluo_entropy": _entropy(fluo[cornea]),
        "fluo_mean": float(vals.mean()),
        "fluo_p95": p95,
        "limbus_r": lr,
    }


def classify_stage(features):
    a = features["fluo_area_frac"]
    op = features["stromal_opacity"]
    if a < 0.008 and op < 0.15:
        return 0, 0.95
    if a < 0.04 and op < 0.20:
        return 1, 0.85
    if a < 0.15 and op < 0.30:
        return 2, 0.80
    if op < 0.55:
        return 3, 0.75
    if op < 0.85:
        return 4, 0.70
    return 5, 0.65


def analyze_image(path, limbus_hint=None):
    img = load_image(path)
    limbus = tuple(limbus_hint) if limbus_hint else detect_limbus(img)
    feats = extract_features(img, limbus)
    stage, conf = classify_stage(feats)
    return {
        "path": str(path),
        "stage": stage,
        "stage_name": STAGE_NAMES[stage],
        "confidence": conf,
        "features": feats,
        "limbus": limbus,
    }


# ===========================================================================
# 4. PROGRESSION
# ===========================================================================
def _parse_time(name: str):
    m = re.search(r"day(\d+)", name, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})", name)
    if m:
        return int(m.group(1)) * 10000 + int(m.group(2)) * 100 + int(m.group(3))
    return None


def progression_from_results(results):
    n = len(results)
    if n < 2:
        return {"status": "insufficient_data", "n": n}
    areas  = np.array([r["features"]["fluo_area_frac"] for r in results], float)
    ops    = np.array([r["features"]["stromal_opacity"]   for r in results], float)
    stages = np.array([r["stage"] for r in results], int)
    t = np.arange(n, dtype=float)
    area_slope = float(np.polyfit(t, areas, 1)[0])
    op_slope   = float(np.polyfit(t, ops,   1)[0])
    stage_delta = int(stages[-1] - stages[0])

    if stage_delta < 0 or area_slope < -0.005:
        status = "healing"
    elif stage_delta > 0 or area_slope > 0.005:
        status = "worsening"
    else:
        status = "stable"

    return {
        "status": status,
        "n": n,
        "area_slope_per_interval": area_slope,
        "opacity_slope_per_interval": op_slope,
        "stage_start": int(stages[0]),
        "stage_end": int(stages[-1]),
        "stage_delta": stage_delta,
        "areas": areas.tolist(),
        "stages": stages.tolist(),
    }


def analyze_patient_folder(folder):
    folder = Path(folder)
    files = sorted(list(folder.glob("*.png")) + list(folder.glob("*.jpg")))
    files.sort(key=lambda p: (_parse_time(p.name) is None, _parse_time(p.name) or 0, p.name))
    results = []
    for f in files:
        r = analyze_image(f)
        r["filename"] = f.name
        results.append(r)
    return results, progression_from_results(results)


# ===========================================================================
# 5. PIPELINE / ML / EVAL
# ===========================================================================
def run_batch(folder, save_json=True):
    files = sorted(list(Path(folder).rglob("*.png")) + list(Path(folder).rglob("*.jpg")))
    results = []
    for f in files:
        try:
            results.append(analyze_image(f))
        except Exception as e:
            results.append({"path": str(f), "error": str(e)})
    if save_json:
        out = PROC_DIR / "batch_results.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fp:
            json.dump(results, fp, indent=2, default=str)
    return results


def evaluate_synthetic(manifest_path=None):
    if manifest_path is None:
        manifest_path = SYNTH_DIR / "manifest.json"
    if not Path(manifest_path).exists():
        generate_dataset()
    manifest = json.load(open(manifest_path))
    y_true, y_pred = [], []
    for m in manifest:
        r = analyze_image(m["path"])
        y_true.append(int(m["stage"]))
        y_pred.append(int(r["stage"]))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = float((y_true == y_pred).mean())
    cm = np.zeros((6, 6), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < 6 and 0 <= p < 6:
            cm[t, p] += 1
    print(f"Rule-based accuracy: {acc:.3f}  (n={len(y_true)})")
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    return {"n": int(len(y_true)), "accuracy": acc,
            "confusion_matrix": cm.tolist(), "stage_names": STAGE_NAMES}


def train_classifier(manifest_path=None):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import classification_report
        import joblib
    except ImportError:
        print("scikit-learn not installed  skipping ML training.")
        return None

    if manifest_path is None:
        manifest_path = SYNTH_DIR / "manifest.json"
    if not Path(manifest_path).exists():
        generate_dataset()
    manifest = json.load(open(manifest_path))

    X, y, names = [], [], None
    for m in manifest:
        f = analyze_image(m["path"])["features"]
        if names is None:
            names = sorted(f.keys())
        X.append([f[k] for k in names])
        y.append(int(m["stage"]))
    X, y = np.array(X), np.array(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=0)
    clf.fit(Xtr, ytr)
    print(classification_report(yte, clf.predict(Xte)))
    out = MODEL_DIR / "rf_stage.joblib"
    joblib.dump({"model": clf, "feature_names": names}, out)
    print(f"Saved model: {out}")
    return clf


# ===========================================================================
# 6. CLI
# ===========================================================================
def _cmd_generate(args):
    print(f"Generating {args.n} images/stage ...")
    m = generate_dataset(n_per_stage=args.n, seed=args.seed)
    print(f"Done: {len(m)} images in {SYNTH_DIR}")


def _cmd_download(_args):
    roots = auto_download()
    print(json.dumps(roots, indent=2))


def _cmd_analyze(args):
    print(json.dumps(analyze_image(args.path), indent=2, default=str))


def _cmd_batch(args):
    r = run_batch(args.folder)
    print(f"Analyzed {len(r)} images -> {PROC_DIR/'batch_results.json'}")


def _cmd_evaluate(_args):
    print(json.dumps(evaluate_synthetic(), indent=2))


def _cmd_train(_args):
    train_classifier()


def _cmd_progression(args):
    results, prog = analyze_patient_folder(args.folder)
    print("Per-image stages:")
    for r in results:
        print(f"  {r['filename']}: stage {r['stage']} ({r['stage_name']}), conf={r['confidence']:.2f}")
    print("\nProgression summary:")
    print(json.dumps(prog, indent=2))
    out = Path(args.folder) / "progression.json"
    with open(out, "w") as f:
        json.dump({"results": results, "progression": prog}, f, indent=2, default=str)
    print(f"Saved: {out}")


def main():
    p = argparse.ArgumentParser(description="NK stage & progression detector")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=40)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=_cmd_generate)

    sub.add_parser("download").set_defaults(func=_cmd_download)

    a = sub.add_parser("analyze");      a.add_argument("path");     a.set_defaults(func=_cmd_analyze)
    b = sub.add_parser("batch");        b.add_argument("folder");   b.set_defaults(func=_cmd_batch)
    sub.add_parser("evaluate").set_defaults(func=_cmd_evaluate)
    sub.add_parser("train").set_defaults(func=_cmd_train)
    pr = sub.add_parser("progression"); pr.add_argument("folder");  pr.set_defaults(func=_cmd_progression)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
