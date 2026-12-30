# ??? NK-Detector

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

**Self-contained image-processing pipeline for corneal Neurotrophic
Keratopathy (NK) staging and progression tracking.**

- ??? **Two files total**  this README + `nk_detector.py`
- ?? Generates **synthetic NK images** for every Mackie/Dua stage (0 ? 5)
- ?? **Classical CV staging**  no ML training needed
- ?? Optional **RandomForest** on top of hand-crafted features
- ?? **Longitudinal progression**  healing / stable / worsening
- ?? `demo` command builds every chart this README references

---

## ?? Quick start

```bash
pip install numpy opencv-python-headless Pillow matplotlib

python nk_detector.py demo
```

That single command builds the synthetic NK dataset, runs the rule-based
classifier, evaluates accuracy, analyzes three patient series, and writes
every visual artifact to `data/demo/`:

```
$ python nk_detector.py demo
Generating synthetic dataset ...
[demo] data/demo/stage_montage.png
[demo] data/demo/progression_P01_healing.png
[demo] data/demo/progression_P02_worsening.png
[demo] data/demo/progression_P03_stable.png
[demo] data/demo/feature_distributions.png
[demo] data/demo/analysis_overlay.png
[demo] data/demo/summary.json
Artifacts -> data/demo
```

No dataset download, no package install, no config file. Everything is
generated on the fly.

---

## ?? Command reference

| Command | What it does | Output |
|:---|:---|:---|
| `demo` | Runs everything, produces all charts | `data/demo/*.png`, `summary.json` |
| `generate` | Synthetic NK dataset (6 stages + 3 patients) | `data/synthetic/` |
| `evaluate` | Rule-based accuracy + confusion matrix | stdout |
| `train` | Optional RandomForest on features | `models/rf_stage.joblib` |
| `analyze PATH` | Single-image stage + features | JSON to stdout |
| `batch FOLDER` | Every image in folder | `data/processed/batch_results.json` |
| `progression FOLDER` | Longitudinal patient series | `<folder>/progression.json` |
| `download` | Try public corneal-ulcer datasets | `data/raw/` (best-effort) |

Run `python nk_detector.py --help` or `<cmd> --help` for options.

---

## ?? What it looks like

After running `demo`, you'll have images in `data/demo/`:

| File | Description |
|:---|:---|
| `stage_montage.png` | 3×6 grid  every NK stage from healthy to perforation |
| `feature_distributions.png` | Box plots of key features grouped by stage |
| `analysis_overlay.png` | Input + detected limbus + fluorescein map + feature bar chart |
| `progression_P0{1,2,3}_*.png` | Two-panel chart: stage vs day, area vs day |
| `summary.json` | `{n, accuracy_on_synthetic, mean_confidence}` |

Commit `data/demo/*.png` to your repo if you want them rendered inline below:

```markdown
![Stage montage](data/demo/stage_montage.png)
![Feature distributions](data/demo/feature_distributions.png)
![Analysis overlay](data/demo/analysis_overlay.png)
![P01 healing](data/demo/progression_P01_healing.png)
```

---

## ?? Pipeline

```
   Input RGB --? Limbus detection --? Fluorescein map --? 9 features --? Rule-based stage
   (512×512)   (radial gradient)   (G - (R+B)/2) + CC   (area, opacity,    (Dua/Mackie)
                                                          circ, entropy)
                                                                              ¦
                                                                              ?
                                                                   Stage 05 + confidence
                                                                              ¦
                                                    +-----------------------------------------------+
                                                    ?                                               ?
                                          Per-image analysis                              Progression trend
                                          (batch / analyze)                        (healing / stable / worsening)
```

### Features extracted per image

| Feature | Clinical proxy |
|:---|:---|
| `fluo_area_frac` | Fluorescein uptake area / corneal area |
| `largest_component_frac` | Size of largest confluent defect |
| `circularity` | Defect margin regularity |
| `stromal_opacity` | Iris brightness through cornea (loss of clarity) |
| `central_concentration` | Central vs peripheral uptake |
| `fluo_entropy` | Fragmentation (punctate vs confluent) |
| `fluo_mean`, `fluo_p95` | Intensity statistics |
| `limbus_r` | Detected limbus radius |

### Staging rule (Dua/Mackie hybrid)

| Stage | Name | Condition |
|:---:|:---|:---|
| 0 | Healthy | `area < 0.008 & opacity < 0.15` |
| 1 | Punctate keratopathy | `area < 0.04 & opacity < 0.20` |
| 2 | Persistent epithelial defect | `area < 0.15 & opacity < 0.30` |
| 3 | Corneal ulcer | `opacity < 0.55` |
| 4 | Corneal abscess | `opacity < 0.85` |
| 5 | Perforation | `opacity = 0.85` |

Tune these thresholds in `classify_stage()` against your own labeled data.

---

## ?? Example: single-image analysis

```bash
python nk_detector.py analyze data/synthetic/stage3/img_0000.png
```

```json
{
  "path": ".../stage3/img_0000.png",
  "stage": 3,
  "stage_name": "corneal_ulcer",
  "confidence": 0.75,
  "features": {
    "fluo_area_frac": 0.089,
    "largest_component_frac": 0.072,
    "circularity": 0.61,
    "stromal_opacity": 0.42,
    "central_concentration": 0.55,
    "fluo_entropy": 3.14,
    "fluo_mean": 0.18,
    "fluo_p95": 0.71,
    "limbus_r": 195.0
  },
  "limbus": [256.0, 256.0, 195.0]
}
```

## ?? Example: longitudinal progression

```bash
python nk_detector.py progression data/synthetic/patients/P01_healing
```

```
Per-image stages:
  day000_stage3.png: stage 3 (corneal_ulcer), conf=0.75
  day007_stage3.png: stage 3 (corneal_ulcer), conf=0.75
  day014_stage2.png: stage 2 (epithelial_defect), conf=0.80
  day021_stage2.png: stage 2 (epithelial_defect), conf=0.80
  day028_stage1.png: stage 1 (punctate_keratopathy), conf=0.85
  day035_stage1.png: stage 1 (punctate_keratopathy), conf=0.85
  day042_stage0.png: stage 0 (healthy), conf=0.95

Progression summary:
{
  "status": "healing",
  "n": 7,
  "stage_start": 3, "stage_end": 0, "stage_delta": -3,
  "area_slope_per_interval": -0.011,
  ...
}
```

The pipeline recognizes healing, stable, and worsening trajectories from the
sign of the stage delta and the slope of `fluo_area_frac`.

---

## ?? Using real images

Drop your images into `data/raw/` with a `manifest.json` of `{path, stage}`
records:

```json
[
  {"path": "data/raw/patient01/img_001.png", "stage": 2},
  {"path": "data/raw/patient01/img_002.png", "stage": 1}
]
```

Then:

```bash
python nk_detector.py batch data/raw/patient01
```

For longitudinal tracking, name files with a parseable date or `dayNNN` prefix
(the pipeline understands `day042_*.png`, `2024-03-15_*.png`, etc.) and call
`progression FOLDER`.

---

## ?? Dataset download

No canonical public NK dataset exists. `nk_detector.py download` attempts
proxy corneal-ulcer datasets from Kaggle and HuggingFace:

```bash
python nk_detector.py download
```

It needs `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` / `KAGGLE_KEY` env
vars) for Kaggle and `pip install datasets` for HuggingFace. If auth is
missing it logs `[skip]` and continues  the rest of the pipeline still runs
on synthetic data.

---

## ?? Limitations (read before clinical use)

1. **Synthetic data ? clinical data.** The procedural generator is tuned for
   demo separability. `evaluate` will report accuracy near 1.0 on synthetic
   images  this is expected and does **not** predict real-image performance.
   Retune `classify_stage()` on your own labeled slit-lamp images.
2. **Limbus detection assumes centered eyes.** For off-center captures, swap
   `detect_limbus()` for a small learned segmentation (U-Net on limbus mask).
3. **No canonical public NK dataset exists.** `download` targets proxy
   corneal-ulcer data and skips gracefully.
4. **AS-OCT** would be required for quantitative stromal thickness. The
   pipeline is agnostic to the input source, so replacing the
   stromal-opacity feature with an OCT-derived metric is straightforward.
5. **Regulatory**  research demo only, **not** an approved medical device.
   Clinical use requires validation, regulatory clearance, and prospective
   study.

---

## ?? Requirements

- Python 3.10+
- `numpy`, `opencv-python-headless`, `Pillow`, `matplotlib` (required)
- `scikit-learn` (optional, for `train`)
- `kaggle`, `datasets` (optional, for `download`)

```bash
pip install numpy opencv-python-headless Pillow matplotlib
# optional:
pip install scikit-learn
```

---

## ?? Files

```
nk-detector/
+-- nk_detector.py     ? everything (script, CLI, demo, pipeline)
+-- README.md          ? this file
```

Generated (gitignored by convention):

```
data/
+-- raw/               # your real images + manifest.json
+-- synthetic/         # generated NK dataset + patient series
+-- processed/         # batch results
+-- demo/              # charts produced by `demo`
models/                # trained RF classifier (optional)
```

---

## License

MIT  no warranty.
