<div align="center">

<h1>🧠 Brain Tumor Detection in MRI</h1>
<p><strong>Classical image processing and two-stage classification of brain MRI slices</strong></p>
<p>CCS4505 Digital Image Processing · Project 12</p>

[![Classical CV](https://img.shields.io/badge/Method-Classical%20CV%20(No%20DL)-2EA44F?style=for-the-badge)](#hard-rules-data-and-limitations)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-image](https://img.shields.io/badge/scikit--image-0.25.2-E34F26?style=for-the-badge)](https://scikit-image.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Kaggle-Brain%20Tumor%20MRI%20(7%2C023)-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

</div>

[Documentation](#documentation) · [Interactive Web Lab](#interactive-web-lab-mri-slice-lab) · [Run in Colab](#run-in-colab) · [How it works](#how-it-works) · [Results](#held-out-results) · [Feature dictionary](#feature-dictionary-38-features) · [Project files](#project-files)

![One MRI slice at eight stages, from the original and cropped image to the yellow candidate outline on the original slice](docs/images/mri-pipeline.png)

*An actual output from the notebook. The yellow outline marks the bright region selected by the image-processing rule.*

## Overview

The notebook takes one MRI slice, estimates a brain mask, and measures a bright candidate region. A binary classifier first decides whether to send the slice to a tumor subtype classifier. The four final labels are **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**.

The original experiment uses **2,000 training slices** (`500` per class), **600 held-out slices** (`150` per class), and **38 hand-engineered features**. It compares a two-stage **Random Forest** and **RBF SVM** against direct four-class models, **kNN** / **Logistic Regression** baselines, and a shortcut baseline built from image size, crop, and brightness. Every intermediate image and mask is displayed, and no deep learning is used anywhere in the pipeline. The [final Section 7.2 evaluation](#held-out-results) separately uses **1,998 training slices and 31 cleaned predictors**.

## Documentation

All project documentation lives under [`docs/`](docs/) and is organized by audience and purpose:

| Document | Audience / Purpose | Key Contents |
| --- | --- | --- |
| [**11-Page Submission Report**](docs/report.pdf) | **Examiners & grading** | Shared image-processing & feature methods (pp. 1–2), final Section 7.2 classification results & confusion matrices (p. 3), Dice overlap & 50-slice robustness (p. 4), 10-slice failure gallery (p. 5), live demo & limitations (p. 6), and plain-language technical guide with worked examples & code map (pp. 7–11). |
| [**Evaluation & Technical Guide**](docs/evaluation.md) | **Editable report source (pp. 3–11)** | Full Markdown source for final vs. original results, Dice & perturbation tables, failure analysis, and progressive plain-language guide. Rebuilt into `docs/report.pdf` via [`scripts/build_evaluation_report.py`](scripts/build_evaluation_report.py). |
| [**Dataset & Features Report Draft**](docs/report_sections_A4.md) | **Report pages 1–2 source** | Cleaned `features_v2.csv` rules, fingerprint deduplication counts, per-class location table (`center` / `base` / `edge` / `none`), and v2 feature-group ablation table. |
| [**Code & Methodology Walkthrough**](docs/methodology.md) | **Developers & code review** | Step-by-step walkthrough of the notebook's code cells, mathematical formulas, feature definitions, runtime paths, and Section 7.2 evaluation map. |
| [**Oral Defense & Discussion Prep**](docs/discussion.md) | **Presenters & Q&A prep** | Live demo rehearsal checklist and 40 technical oral-defense questions with concise answers covering preprocessing, segmentation, features, and ML evaluation. |
| [**Project Requirements & Task Division**](Brain%20Tumor%20Detection%20in%20MRI%20—%20Project%20Requirements%20and%20Task%20Division.pdf) | **Course specification** | Hard rules, shared interface, team task division, extra credit criteria, and risk register. |

### Saved Visual Figures (`docs/images/`)

- [**`mri-pipeline.png`**](docs/images/mri-pipeline.png) — 8-stage slice walkthrough (`Original → Crop → Resize + median → Normalize → Head → Brain → Candidate → Original outline`).
- [**`confusion-matrices.png`**](docs/images/confusion-matrices.png) — Final Section 7.2 (`features_v2.csv`, `t = 0.550`) confusion matrices for Stage 1 gate, Stage 2 subtypes, and End-to-End 4-class predictions.
- [**`dice-examples.png`**](docs/images/dice-examples.png) — Published manual contours (green) vs. generated bright candidates (yellow) on glioma, meningioma, and pituitary reference slices.
- [**`failure-gallery.png`**](docs/images/failure-gallery.png) — Top-10 highest-score classification errors with error stage and slice measurements.

## Interactive Web Lab (MRI Slice Lab)

[`site/`](site/) is a client-side interactive web application powered by **Pyodide 0.28.2** (OpenCV, scikit-image, pandas, and scikit-learn running directly in the browser via a Web Worker—uploaded images never leave your device). It deploys automatically to **GitHub Pages** on pushes to `website` via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml).

- **Capabilities:** 4-class held-out sample picker + local JPEG/PNG/WebP upload, interactive hero wipe slider, 9-stage viewer (`←`/`→` keyboard navigation), Stage 4 live before/after intensity histogram, Stage 8 original ↔ outline slider + **Zoom 2×** + live `(x, y, I)` pixel probe + PNG download, Stage 9 **2×2 model comparison matrix** (RBF SVM & Random Forest × Two-stage & Direct) + collapsible 38-feature JSON inspector, side-by-side normalization comparison (`stretch` / `hist_eq` / `clahe`), live robustness perturbations, interactive DIP threshold sliders (`TUMOR_PERCENTILE`, `EROSION_FRAC`), and 3 curated tricky-case Q&A presets.
- **Preview locally:**
  ```powershell
  python -m http.server 8765 --bind 127.0.0.1 --directory site
  ```
  Then open `http://127.0.0.1:8765/`.
- **Rebuild website assets:** [`scripts/build_website_assets.py`](scripts/build_website_assets.py) exports the notebook pipeline into `site/image_pipeline.py`, copies held-out samples, and fits `site/assets/models.joblib` (requires `scikit-learn 1.7.0` to match Pyodide).

## Run in Colab

1. Download [`brain_tumor_template.ipynb`](brain_tumor_template.ipynb) from this branch. On GitHub, open the notebook and use **Download raw file**.
2. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select the downloaded file.
3. Choose a **CPU** runtime and **Runtime → Run all**. The first run needs internet access for the Kaggle images and the published reference masks.
4. Open `/content/mri_outputs/` in the Files panel for the generated CSVs, figures, and cached arrays. Download any files you want to keep before closing the runtime.

The saved run used Python 3.13.18, OpenCV 5.1.0, scikit-learn 1.6.1, and scikit-image 0.25.2. The dataset and output paths can be set with `MRI_DATA_DIR` and `MRI_WORK_DIR`. [Runtime paths and generated files](docs/methodology.md#runtime-files)

### Run locally

```bash
pip install numpy pandas matplotlib scipy scikit-image scikit-learn opencv-python kagglehub
```

Optionally point to a local dataset directory and output folder before running [`brain_tumor_template.ipynb`](brain_tumor_template.ipynb):

```powershell
$env:MRI_DATA_DIR = "E:\data\brain-tumor-mri-dataset"
$env:MRI_WORK_DIR = "mri_outputs"
```

### Try one slice

After the models have fitted, upload a grayscale or color image in Colab's Files panel and run this in a new cell. Use the path shown next to your uploaded file.

This demo uses the **original 38-feature models and 0.50 gate**, trained on 2,000 slices. The final cleaned-feature study in Section 7.2 is reported separately below; running its cells does not replace the models used by `predict()` or the browser lab.

```python
label, score, steps = predict("/content/example.jpg")
print(f"{label} (model score {score:.1%})")
show_steps(steps)
```

`label` is the predicted class. `score` comes from the fitted models' chosen route (`1 - tumor_prob` for `notumor`, or `tumor_prob * subtype_prob` for tumor subtypes). `steps` contains the images, masks, and geometry used to draw the panels above. [Demo input, output, and score calculation](docs/methodology.md#cell-18--single-image-demo)

## How it works

The flow below is the original 38-feature demo route with gate threshold 0.50. The final Section 7.2 study uses the cleaned table and a CV-selected 0.550 threshold.

```mermaid
flowchart LR
    A["MRI slice"] --> B["Crop, resize, denoise, normalize"]
    B --> C["Brain mask and bright candidate"]
    C --> D["38 measured features"]
    D --> E{"Tumor probability ≥ 0.50?"}
    E -->|Yes| F["Subtype model"]
    E -->|No| G["No tumor"]
    F --> H["Glioma · Meningioma · Pituitary"]
    C --> I["Candidate outline on the original slice"]
```

| Step | What the notebook does |
| --- | --- |
| Dataset & deduplication | Screens all 7,200 readable images with `fingerprint(gray)` (excluding 3 conflicting-label hashes and 284 train/test overlaps), preserves the original Kaggle `Training`/`Testing` folders, and samples 500 training and 150 test slices per class (`SEED = 42`). |
| Preprocessing | `crop_margins()` strips black margins via `3×3` blur, `CROP_THRESH = 5`, and `3×3` opening; `resize_pad()` keeps aspect ratio in `256×256`; applies `3×3` median filtering; `normalize()` defaults to `"stretch"` (`1–99%` nonzero percentiles) over `"hist_eq"` and `"clahe"`. |
| Candidate selection | `brain_mask()` tries Otsu and fallback thresholds `(12, 30, 50, 70)`, fills holes, and erodes with radius `0.08 * sqrt(head_area)` targeting `brain/head` in `[0.3, 0.9]`. `segment_tumor()` thresholds at `TUMOR_PERCENTILE = 95` inside `brain`, applies `5×5` elliptical opening, keeps the largest component, and labels `center` / `edge` / `base` (`ny >= 0.65`). |
| Features | `extract_features()` measures 38 whole-brain, symmetry, shape, intensity/contrast, position, GLCM (`16` levels, 4 angles), and 10-bin uniform LBP features. |
| Models | `tune_model()` fits `StandardScaler` + 5-fold `StratifiedKFold` `GridSearchCV` (`balanced_accuracy`) on training data only for a binary gate, a tumor-only subtype model, and a direct four-class model (RF & SVM, plus kNN & LR baselines). |
| Evaluation | Evaluates held-out confusion matrices, a shortcut baseline (`size, crop and global brightness`), cumulative feature-group ablation, 50-slice synthetic perturbations, and 30-mask Dice overlap. |

[Read the methodology, code snippets, formulas, and feature dictionary](docs/methodology.md)

### Key constants (`brain_tumor_template.ipynb`)

| Constant | Value | Purpose |
| --- | --- | --- |
| `SEED` | `42` | Reproducibility seed across splits, 5-fold CV, models, and perturbations |
| `CLASSES` | `["glioma", "meningioma", "pituitary", "notumor"]` | Four output classes (`TUMOR_CLASSES = CLASSES[:3]`) |
| `N_TRAIN`, `N_TEST` | `500`, `150` | Seeded slices per class (`2,000` train / `600` test) |
| `IMG_SIZE` | `256` | Aspect-preserving padded canvas size (`256 × 256`) |
| `CROP_THRESH` | `5` | Binary threshold for black-margin cropping |
| `NORM_METHOD`, `NORM_PERCENTILES` | `"stretch"`, `(1, 99)` | Nonzero intensity percentile stretch (`CLAHE_CLIP = 2.0`, `CLAHE_TILES = (8, 8)`) |
| `EROSION_FRAC`, `BRAIN_RATIO_RANGE` | `0.08`, `(0.3, 0.9)` | Size-scaled skull erosion and `brain / head` sanity range |
| `TUMOR_PERCENTILE` | `95` | High-percentile cutoff inside `brain` for candidate segmentation |
| `LBP_P`, `LBP_R`, `GLCM_LEVELS` | `8`, `1`, `16` | Uniform LBP and GLCM quantization parameters |

## Held-out results

### Final results on cleaned features (`features_v2.csv`, Section 7.2)

Evaluated **once** on the 600 held-out test slices after fingerprint-grouped 5-fold CV tuning (`1,998` training rows, `31` cleaned features, tuned RBF SVM selected for all three tasks):

| Evaluation (SVM on `features_v2.csv`) | Slices | Accuracy | Balanced acc | Macro F1 | 95% CI (bal. acc) |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 · Tumor gate (tumor vs. none) | 600 | 92.0% | 92.0% | 89.9% | 89.4%–94.3% |
| Stage 2 · Tumor subtypes (true tumors) | 450 | 75.6% | 75.6% | 75.4% | 71.7%–79.3% |
| Two-stage · 4-class (`t = 0.50` comparison) | 600 | 76.0% | 76.0% | 75.6% | 72.6%–79.3% |
| Two-stage · 4-class (`t = 0.550`, chosen on CV) | 600 | **75.3%** | **75.3%** | **74.9%** | 72.0%–78.4% |
| Direct · 4-class (SVM) | 600 | 75.8% | 75.8% | 75.5% | 72.4%–78.9% |
| Size, crop, and brightness baseline (diagnostic) | 600 | 75.3% | 75.3% | 74.4% | — |

The saved confusion matrices use the CV-selected **0.550** threshold where applicable. The 0.50 result is a comparison, not a threshold selected after viewing the test results. Stage 2 receives all 450 true tumors independently of the gate. Confidence intervals use 1,000 bootstrap resamples; overlapping intervals alone do not establish equivalence or a paired significance result.

On fingerprint-grouped 5-fold training CV (`features_v2.csv`, tuned SVM), adding **position** features raised **pituitary recall** from **70.0%** to **75.2%** and **pituitary F1** from **70.4%** to **75.8%** (overall balanced accuracy **76.6% → 79.3%**; position alone **45.4%**). These are training-CV results. The original size/crop/brightness diagnostic matches the chosen final two-stage pipeline (`75.3%`) on the same held-out split, showing that dataset-level cues carry substantial class information.

### Raw-feature baseline (`features.csv`, Section 6)

This original experiment uses **2,000 training slices, 38 features, and a 0.50 gate**. Its saved robustness scores and failure gallery also belong to these original models. Section 7.1 is a separate retuning comparison on raw features; Section 7.2 is the final cleaned-feature study. Do not interchange these runs.

| Model (38 raw features) | Tumor detection, 600 slices | Subtype only, 450 tumor slices | Two-stage, 4 classes | Direct, 4 classes |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 90.0% | 71.8% | 71.3% | 72.5% |
| RBF SVM | 91.8% | 72.9% | 73.8% | 74.7% |

Candidate localization was weak on the 30 published reference masks, with mean Dice of **0.000** (max `0.005`) for glioma, **0.334** for meningioma, and **0.135** for pituitary (in the Dice examples, glioma ID 1841 and meningioma ID 287 miss the manual contour to the left and right, respectively). On the 50-slice robustness check, raw-feature two-stage SVM accuracy dropped from **78.0%** (original) to **72.0%** (`5×5` blur), **66.0%** (Gaussian noise or `-10°` rotation), **64.0%** (`+30%` brighter), **62.0%** (`-30%` dimmer), and **56.0%** (`+10°` rotation). In the top-10 highest-score failure gallery, **9 of 10** errors are gate false negatives and **1** is a subtype confusion (`meningioma → pituitary`, model score `99.6%`).

[Read the 11-page report](docs/report.pdf) · [Plain-language technical guide](docs/evaluation.md#technical-guide-1-understand-the-decisions) · [Evaluation notes and report source](docs/evaluation.md) · [See the final confusion matrices](docs/images/confusion-matrices.png)

## Project files

| File | What to use it for |
| --- | --- |
| [`brain_tumor_template.ipynb`](brain_tumor_template.ipynb) | Run the full pipeline, inspect saved figures, or classify one uploaded slice. |
| [`features.csv`](features.csv) | Inspect the 2,600 raw labeled feature rows (38 features + `image`, `label`, `split`). |
| [`features_v2.csv`](features_v2.csv) | Cleaned 2,598-row feature table (`1,998` train, `600` test, 31 features + `fp`, `location`, `split`). |
| [`docs/methodology.md`](docs/methodology.md) | Follow the original pipeline walkthrough and the final Section 7.2 evaluation map; the current notebook has 48 code cells. |
| [`docs/report.pdf`](docs/report.pdf) | Read the 11-page report: shared methods (1–2), final classification (3), original overlap/stress tests (4), original failures (5), demo/limitations (6), and a plain-language technical guide with examples and a code map (7–11). |
| [`docs/evaluation.md`](docs/evaluation.md) | Editable source for report pages 3–11, with separate original/final results and a progressive technical guide. Rebuild using `python scripts/build_evaluation_report.py`; see the script for dependencies. |
| [`docs/report_sections_A4.md`](docs/report_sections_A4.md) | Updated Dataset & Features report sections (pages 1–2) reflecting `features_v2.csv`, location counts, and v2 ablation. |
| [`docs/discussion.md`](docs/discussion.md) | Rehearse the demo and review 40 oral-discussion questions. |
| [`docs/images/mri-pipeline.png`](docs/images/mri-pipeline.png) | Eight-stage visual walkthrough figure from `show_steps()`. |
| [`docs/images/confusion-matrices.png`](docs/images/confusion-matrices.png) | Final Section 7.2 held-out confusion matrices for Stage 1, Stage 2, and End-to-End 4-class evaluation. |
| [`docs/images/dice-examples.png`](docs/images/dice-examples.png) | Manual reference contours (green) vs. generated candidate outlines (yellow) for Dice localization analysis. |
| [`docs/images/failure-gallery.png`](docs/images/failure-gallery.png) | Top-10 highest-score classification errors from the held-out test split. |
| [`scripts/build_evaluation_report.py`](scripts/build_evaluation_report.py) | Rebuilds `docs/report.pdf` from `docs/evaluation.md` and saved report figures. |
| [`scripts/build_website_assets.py`](scripts/build_website_assets.py) | Exports `site/image_pipeline.py`, sample slices, hero frames, and `site/assets/models.joblib` from the notebook. |
| [`site/`](site/) | Interactive browser-based **MRI Slice Lab** (`index.html`, `styles.css`, `app.js`, `worker.js`, `browser_runtime.py`, `image_pipeline.py`, `assets/`). |
| [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) | GitHub Actions workflow that deploys `site/` to GitHub Pages on pushes to `website`. |
| [`Brain Tumor Detection in MRI — Project Requirements and Task Division.pdf`](Brain%20Tumor%20Detection%20in%20MRI%20—%20Project%20Requirements%20and%20Task%20Division.pdf) | Course project requirements, hard rules, shared interface, task division, and risk register. |

### Runtime outputs (`WORK`)

Running the notebook also writes intermediate and evaluation files to `WORK` (`mri_outputs/` by default): `features.csv`, `features_v2.csv` (cleaned 31-feature table with `fp` and `location`), `location_table.csv`, `feature_groups_v2.csv`, `ablation.csv`, `robustness.csv` (50 test slices across 7 conditions: original, Gaussian noise, ±30% brightness, `5×5` blur, ±10° rotation), `dice_cases.csv`, `dice_summary.csv`, `pipeline.png`, `importance.png`, `dice_examples.png`, and compressed `.npz` preprocessing caches.

## Feature dictionary (38 features)

When no candidate survives morphological opening, `has_cand = 0` and all 32 candidate-dependent features are `0.0`:

| Group | Count | Features | What they capture |
| --- | :---: | --- | --- |
| **Whole-brain** | 4 | `brain_mean`, `brain_std`, `brain_skew`, `brain_entropy` | Intensity distribution over `brain` pixels (helps separate `notumor` slices). |
| **Symmetry** | 2 | `sym_diff`, `sym_cand` | Left–right mirror intensity difference across the brain box and candidate region. |
| **Presence & Shape** | 10 | `has_cand`, `area`, `area_rel`, `perimeter`, `solidity`, `eccentricity`, `extent`, `circularity`, `major_axis`, `minor_axis` | Candidate existence, size, boundary complexity, convexity, and elongation. |
| **Intensity & Contrast** | 4 | `mean_int`, `max_int`, `std_int`, `ring_contrast` | Candidate brightness stats and contrast against a 4-iteration dilated brain ring. |
| **Position** | 4 | `cx`, `cy`, `center_distance`, `border_distance` | Normalized centroid in the brain box, distance to `(0.5, 0.5)`, and normalized border distance. |
| **GLCM Texture** | 4 | `glcm_contrast`, `glcm_homog`, `glcm_energy`, `glcm_corr` | 16-level GLCM averaged over 4 angles (`0, π/4, π/2, 3π/4`) on the candidate bounding box. |
| **LBP Texture** | 10 | `lbp_0` … `lbp_9` | Normalized 10-bin uniform LBP (`P=8, R=1`) histogram over candidate pixels. |

### Cleaned feature table (`features_v2.csv`) & location breakdown

Without re-extracting images, `clean_features()` produces a **31-feature** cleaned table (`1,998` training rows after dropping `2` near-identical `notumor` measurement pairs, `600` test rows, plus `fp` fingerprint and `location`):

- Adds explicit `center` / `base` / `edge` / `none` location labels (and four `location_*` indicators) using the `candidate_position()` cut-offs (`cy >= 0.65` → `base`, `border_distance < 0.09` → `edge`).
- Clips `circularity` to `1.0` (`39` training rows exceeded `1.0`), replaces `23` no-candidate rows and `15` tiny-candidate (`< 30 px`) GLCM rows with **training-only medians**, and drops saturated `max_int` (`43.3%` at `1.0`) and the `10` LBP bins.
- On 5-fold training CV (Random Forest), cleaning raised balanced accuracy from **76.9%** (`38` raw features) to **77.7%** (`31` cleaned features). **Whole-brain** statistics carry the most signal (`−6.6` points to **71.2%** when dropped; **69.6%** alone), followed by **position** (`−1.9` points to **75.8%**), while dropping **GLCM** raised CV balanced accuracy to **78.6%**.

| Class (train, n = 1,998) | center | base | edge | none |
| --- | ---: | ---: | ---: | ---: |
| glioma | 173 (34.6%) | 260 (52.0%) | 67 (13.4%) | 0 (0.0%) |
| meningioma | 297 (59.4%) | 131 (26.2%) | 72 (14.4%) | 0 (0.0%) |
| pituitary | 232 (46.4%) | 166 (33.2%) | 98 (19.6%) | 4 (0.8%) |
| notumor | 256 (51.4%) | 162 (32.5%) | 61 (12.2%) | 19 (3.8%) |

## Hard rules, data, and limitations

- **Course hard rules:** Classical CV and `scikit-learn` only (no CNNs, pretrained models, Keras, PyTorch, or TensorFlow); classifiers trained only on computed features, never raw pixels; held-out test set untouched during `GridSearchCV`.
- **Classification dataset:** Masoud Nickparvar's [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (CC BY 4.0). Folder labels provide slice classes across mixed axial, coronal, and sagittal views. Patient identifiers are absent from the folder labels, so the split is verified at the perceptual fingerprint level rather than by patient ID.
- **Dice reference masks:** The Dice experiment uses published hand-delineated masks from Jun Cheng's collection ([Figshare dataset](https://doi.org/10.6084/m9.figshare.1512427)) via Srushrey's PNG conversion ([Hugging Face](https://huggingface.co/datasets/Srushrey/Figshare_Brain_Tumor)) on 30 fixed reference IDs (10 per tumor class). The course plan asks for team-drawn masks, so confirm whether these references satisfy that requirement.
- **Educational scope:** This is a course image-classification experiment, not a clinical diagnostic system.
