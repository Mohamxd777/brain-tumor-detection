<div align="center">

# 🧠 Brain Tumor Detection & Classification in MRI

**Classical Digital Image Processing & Two-Stage Machine Learning Pipeline (`CCS4505 · Project 12`)**

*Margin-Cropped Aspect-Preserving Preprocessing • Size-Scaled Skull Removal • High-Percentile Candidate Segmentation • 38 Handcrafted Shape, Intensity, Position, GLCM, LBP & Symmetry Features • Two-Stage Cascade (Tumor Gate → Subtype Classifier) • Robustness & Manual-Mask Dice Evaluation*

[![Course](https://img.shields.io/badge/Course-CCS4505%20Digital%20Image%20Processing-1450E8?style=for-the-badge)](Brain%20Tumor%20Detection%20in%20MRI%20—%20Project%20Requirements%20and%20Task%20Division.pdf)
[![Classical CV](https://img.shields.io/badge/Method-Classical%20CV%20(No%20DL)-2EA44F?style=for-the-badge)](#-hard-rules--constraints)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-image](https://img.shields.io/badge/scikit--image-Regions%20%26%20Texture-E34F26?style=for-the-badge)](https://scikit-image.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RF%20%7C%20SVM%20%7C%20kNN%20%7C%20LR-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Kaggle-Brain%20Tumor%20MRI%20(7%2C023)-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

[Overview](#-overview) • [Current Results](#current-notebook) • [Earlier Results](#-earlier-results-summary) • [Repository Files](#-repository-files) • [Pipeline Architecture](#-pipeline-architecture) • [Notebook Deep Dive](#-earlier-notebook-deep-dive-cell-by-cell) • [Feature Dictionary](#-feature-dictionary-38-features) • [ML & Ablation](#-machine-learning--ablation) • [Robustness & Dice](#-robustness-dice--live-demo) • [Generated Outputs](#-generated-outputs-work) • [Running](#-running-the-notebook) • [Hard Rules & Risks](#-hard-rules-limitations--discussion-notes)

</div>

---

## 📖 Overview

This project implements an end-to-end **classical image-processing and scikit-learn** pipeline to detect and classify brain tumors from MRI slices across **four classes**: `glioma`, `meningioma`, `pituitary`, and `notumor`.

Every step is transparent and inspectable:
- **Zero deep learning** (no CNNs, pretrained backbones, Keras, PyTorch, or TensorFlow).
- **Every intermediate mask and image** is visualized (`original → cropped → denoised → normalized → head mask → eroded brain mask → bright candidate → original-space outline`).
- **Every feature is handcrafted** from classical shape, intensity, relative position, GLCM/LBP texture, and bilateral symmetry measurements.
- **Two-stage classification** first separates `tumor` from `notumor` (**Stage 1 gate**) and then classifies tumor slices into `glioma`, `meningioma`, or `pituitary` (**Stage 2 subtype**), compared directly against a 4-class model and a dataset-cue shortcut baseline.

---

## Current notebook

[Open in Colab](https://colab.research.google.com/github/Mohamxd777/brain-tumor-detection/blob/finished-work/brain_tumor_template.ipynb) and select **Runtime → Run all**.
The notebook downloads the dataset through KaggleHub and saves the sample lists, feature tables, and metrics in `mri_outputs/`.

The notebook keeps the official `Training` and `Testing` folders separate. It selects 500 training and 150 test slices per class. The visual duplicate check found zero matches between the selected training and test rows and 25 repeated fingerprints within the test sample.

| Evaluation | Accuracy | Balanced accuracy |
| --- | ---: | ---: |
| Tumor gate | 89.2% | 87.9% |
| Subtype on true tumor slices | 68.9% | 68.9% |
| Two-stage four-class | 68.8% | 68.8% |
| Direct four-class (random forest) | 72.2% | 72.2% |

The notebook also includes the saved plots, failure gallery, and demo. The earlier results and deep dive below describe the previous 38-feature experiment in the [course report](docs/report.pdf).

## 📊 Earlier Results Summary

Observed metrics from the earlier experiment documented in the course report (`SEED = 42`, `500/class` train, `150/class` test):

| Evaluation | Model / Scope | Key Finding |
| --- | --- | --- |
| **Stage 1 (Binary)** | Two-stage **SVM** (`tumor` vs `notumor`) | **91.8%** binary accuracy |
| **End-to-End (4-Class)** | Two-stage **SVM** (`glioma` / `meningioma` / `pituitary` / `notumor`) | **73.8%** four-class accuracy |
| **Direct 4-Class** | Direct **SVM** | **74.7%** four-class accuracy |
| **Dataset-Cue Shortcut** | `size, crop and global brightness` (RF 5-fold CV) | **75.3%** (shows merged-dataset resolution/brightness cues carry label signal) |
| **Position Ablation** | Random Forest 5-fold CV (`all except position` → `full`) | **75.0% → 77.2%** balanced accuracy |
| **Base-Region Share** | Candidate `ny >= 0.65` across mixed views | **33.5%** of `pituitary` candidates and **52.0%** of `glioma` candidates |

> [!NOTE]
> The Kaggle dataset merges three sources (`figshare`, `SARTAJ`, `Br35H`) with mixed axial, coronal, and sagittal views. Because bright normal structures can outshine a tumor on a slice, the notebook explicitly audits shortcut cues, localization misses on manual masks (e.g., glioma ID `1841` and meningioma ID `287`), and classification failures.

---

## 📁 Repository Files

| File | Purpose & Contents |
| --- | --- |
| [brain_tumor_template.ipynb](brain_tumor_template.ipynb) | Current Colab notebook with direct KaggleHub download, official-folder sampling, image processing, model comparison, and saved test and demo outputs. |
| [Brain Tumor Detection in MRI — Project Requirements and Task Division.pdf](Brain%20Tumor%20Detection%20in%20MRI%20—%20Project%20Requirements%20and%20Task%20Division.pdf) | **11-page project specification** for CCS4505 Project 12 (difficulty 3): hard rules, required deliverables (`.ipynb`, PDF report, `features.csv`, live demo), shared code interface, 5-member task division, 4-week gates, discussion question bank, and risk/mitigation matrix. |
| [README.md](README.md) | This documentation file. |

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A["Raw MRI Slice<br/>(any size / view)"] --> B["1. Preprocess<br/>crop_margins → resize_pad (256×256)<br/>median 3×3 → normalize ('stretch')"]
    B --> C["2. Brain Mask<br/>brain_mask(): Otsu / fallback<br/>fill holes → size-scaled erosion"]
    C --> D["3. Tumor Candidate<br/>segment_tumor(): ≥95th pct in brain<br/>5×5 opening → largest component"]
    D --> E["4. Features (38)<br/>extract_features(): shape, intensity,<br/>position, GLCM, LBP, symmetry"]
    E --> F{"5a. Stage 1 Gate<br/>(SVM / RF)<br/>tumor_prob ≥ 0.5?"}
    F -- "No" --> G["notumor<br/>(1 − tumor_prob)"]
    F -- "Yes" --> H["5b. Stage 2 Subtype<br/>(SVM / RF)<br/>glioma / meningioma / pituitary"]
    H --> I["6. Decision + Outline<br/>predict(path) & show_steps()"]
    G --> I
```

---

## 🔍 Earlier Notebook Deep Dive (Cell by Cell)

### 0. Global Constants & Environment (Cell 2)

| Constant | Value | Meaning |
| --- | --- | --- |
| `SEED` | `42` | Reproducibility seed across splits, CV, RF/SVM, and perturbations |
| `CLASSES` | `["glioma", "meningioma", "pituitary", "notumor"]` | Target classes (`TUMOR_CLASSES = CLASSES[:3]`) |
| `N_TRAIN`, `N_TEST` | `500`, `150` | Seeded images sampled per class (`2,000` train / `600` test) |
| `IMG_SIZE` | `256` | Square padded resolution (`256 × 256`) |
| `CROP_THRESH` | `5` | Binary threshold just above 0 for head margin cropping |
| `NORM_METHOD` | `"stretch"` | Default intensity normalization (`NORM_PERCENTILES = (1, 99)`) |
| `CLAHE_CLIP`, `CLAHE_TILES` | `2.0`, `(8, 8)` | CLAHE parameters tested in the normalization comparison |
| `TUMOR_PERCENTILE` | `95` | Percentile cutoff inside `brain` for candidate segmentation |
| `EROSION_FRAC` | `0.08` | Erosion radius as fraction of $\sqrt{\text{head area}}$ |
| `BRAIN_RATIO_RANGE` | `(0.3, 0.9)` | Acceptable `brain / head` area ratio during skull removal |
| `WORK` | `mri_outputs/` | Output directory for `.npz` caches, `.csv` tables, and `.png` figures |

---

### 1. Data Loading, Perceptual Deduplication & Caching (Cells 1–4)

- **Download:** Uses `kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")`. Scans all **7,200** readable images across `Training` and `Testing`.
- **Deduplication (`fingerprint(gray)`):** Computes a compact perceptual pixel-comparison hash. Before sampling:
  - Removes **3** fingerprints that appear under conflicting class labels.
  - Keeps one copy per fingerprint within each folder.
  - Excludes **284** training fingerprints that also appear in the official `Testing` folder to prevent train/test leakage.
- **Caching (`get_cache(df, name)`):** Preprocesses each split once and stores `denoised`, `normalized`, and metadata as compressed `.npz` archives in `WORK` (versioned by a cache-version integer so algorithm edits automatically invalidate old caches).

---

### 2. Preprocessing & Normalization Comparison (Cells 5–11)

- **`crop_margins(gray)`:** Applies `3×3` Gaussian blur, thresholds at `CROP_THRESH = 5`, runs `3×3` morphological opening (`iterations=2`) to drop background specks, and crops to the bounding box of the largest external contour (`RETR_EXTERNAL`).
- **`resize_pad(img, size=256)`:** Scales the longest side to `256` and zero-pads symmetrically to `256×256` while recording `(scale, x0, y0)` for inverse mapping back to original coordinates.
- **`normalize(img, method="stretch")`:** Supports:
  - `"stretch"`: linear 1–99% percentile stretch on nonzero pixels (`vals = img[img > 0]`) — **selected as default** because a monotonic slice-wide mapping preserves the relative intensity ordering needed by the 95th-percentile tumor threshold.
  - `"hist_eq"`: global histogram equalization (`cv2.equalizeHist`).
  - `"clahe"`: contrast-limited adaptive histogram equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`).
- **`preprocess(gray)`:** Runs `crop_margins` → `resize_pad` → `3×3` `medianBlur` (`denoised`) → `normalize(..., NORM_METHOD)`.
- **Comparison Grid:** Plots 8 sample slices (2 per class) before/after preprocessing alongside `"stretch"`, `"hist_eq"`, and `"clahe"` distributions.

---

### 3. Brain Mask & Candidate Segmentation (Cells 12–14)

- **`brain_mask(denoised)`:**
  - Evaluates Otsu's threshold first, then fallback thresholds `(12, 30, 50, 70)`.
  - Fills interior holes (`ndi.binary_fill_holes`), keeps the largest connected component (`head`), and erodes with an elliptical kernel of radius $\max(1, \lfloor 0.08 \sqrt{\text{head area}} \rfloor)$.
  - Returns the first `(head, brain, ratio)` where `ratio` lies in `[0.3, 0.9]`, or falls back to the threshold whose ratio is closest to `0.6`.
- **`segment_tumor(normalized, brain)`:**
  - Computes the `95th` percentile of `normalized[brain]`, thresholds `normalized >= threshold` inside `brain`, applies a `5×5` elliptical morphological opening (`cv2.MORPH_OPEN`), keeps the largest connected component, and fills interior holes.
- **`candidate_position(brain, candidate)`:**
  - Computes normalized centroid `(nx, ny)` in `[0, 1]` relative to the brain bounding box, plus mean Euclidean distance to the brain boundary (`cv2.distanceTransform`, normalized by $\max(\text{height}, \text{width})$).
  - Assigns `"base"` if `ny >= 0.65`, `"edge"` if `border < 0.09`, `"center"` otherwise, or `"no candidate"` if empty.
- **`to_original(mask, steps)` & `show_steps(steps)`:**
  - Maps the `256×256` candidate mask back through padding and crop offsets to the original image grid, draws the yellow contour (`draw_outline`), and renders the 8-panel pipeline figure (`pipeline.png`).

---

## 📐 Feature Dictionary (38 Features)

`extract_features(steps)` produces **38** numeric features per slice (`features.csv`, with `split` ∈ `{"train", "test"}`). If `candidate` is empty, `has_cand = 0` and all 32 candidate-dependent features are set to `0.0`:

| Group | Count | Feature Names | Definition & Purpose |
| --- | :---: | --- | --- |
| **Whole-Brain** | 4 | `brain_mean`, `brain_std`, `brain_skew`, `brain_entropy` | Intensity mean, std, skewness, and Shannon entropy (bits) over `brain` pixels; helps separate `notumor` slices whose brightest region is normal tissue. |
| **Symmetry** | 2 | `sym_diff`, `sym_cand` | Mean absolute intensity difference between the brain box and its horizontal mirror (`sym_diff` over valid mirrored brain pixels; `sym_cand` over the candidate). |
| **Presence & Shape** | 10 | `has_cand`, `area`, `area_rel`, `perimeter`, `solidity`, `eccentricity`, `extent`, `circularity`, `major_axis`, `minor_axis` | Binary candidate flag (`has_cand`), absolute/relative area, perimeter, convexity (`solidity`), elongation (`eccentricity`, `major_axis`, `minor_axis`), bounding-box `extent`, and $4\pi A / P^2$ `circularity`. |
| **Intensity & Contrast** | 4 | `mean_int`, `max_int`, `std_int`, `ring_contrast` | Candidate intensity statistics plus `mean_int` minus the mean intensity of a 4-iteration dilated surrounding brain ring (`ring_contrast`). |
| **Position** | 4 | `cx`, `cy`, `center_distance`, `border_distance` | Normalized centroid `(cx, cy)` in brain box, Euclidean distance to `(0.5, 0.5)`, and normalized distance to brain border. |
| **GLCM Texture** | 4 | `glcm_contrast`, `glcm_homog`, `glcm_energy`, `glcm_corr` | Gray-level co-occurrence matrix (`GLCM_LEVELS = 16`, distance `1`, averaged over `[0, π/4, π/2, 3π/4]`) on the candidate bounding box. |
| **LBP Texture** | 10 | `lbp_0` … `lbp_9` | Normalized 10-bin uniform Local Binary Pattern histogram (`LBP_P = 8`, `LBP_R = 1`, `method="uniform"`) over candidate pixels. |

---

## 🤖 Machine Learning & Ablation

All models run inside `Pipeline([("scale", StandardScaler()), ("model", ...)])` and are tuned on **training data only** using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizing `balanced_accuracy`:

- **Tuned Models (`tune_model()`):**
  - **Random Forest:** tuned over `max_depth` (`12`, `None`) and `min_samples_leaf` (`1`, `3`).
  - **SVM (RBF):** tuned over `C` (`2`, `8`) and `gamma` (`"scale"`).
- **Extra Baselines:** `KNeighborsClassifier` and `LogisticRegression` for direct 4-class comparison.
- **Two-Stage Routing (`cascade_predict(gate, subtype, X)`):**
  - Stage 1 outputs `tumor_probability`; slices with `tumor_probability >= 0.5` are routed to Stage 2 (`most_likely_subtype`) with combined score `tumor_probability * subtype_probability`.
  - **SVM** is selected for the final demo (`Two-stage family selected for the demo: SVM`).
- **Ablation & Shortcut Audit (Cell 27):**
  - Cumulative feature-group ablation: `shape` → `+intensity` → `+position` → `+texture` → `+symmetry`, plus `all except position` (measuring position's impact: `75.0% → 77.2%`).
  - `shortcut_features(frame)`: evaluates `width`, `height`, `crop_fraction`, foreground `mean`, `std`, and `fill` (achieving **75.3%** CV balanced accuracy, documenting dataset-source bias).
  - Permutation importance plot (`importance.png`) on validation fold.

---

## 🧪 Robustness, Dice & Live Demo

1. **Perturbation Robustness (Cell 34):**
   - Samples **50** held-out test slices and evaluates the final two-stage SVM across **7** conditions: `original`, `Gaussian noise` ($\sigma = 12$), `30% dimmer`, `30% brighter`, `Gaussian blur` (`5×5`), `rotate -10°`, and `rotate +10°`. Saves `robustness.csv`.
2. **Manual-Mask Dice Evaluation (Cells 36–38):**
   - Evaluates `dice_score(candidate, reference)` in **original slice coordinates** (via `to_original()`) against **30 published manual reference masks** (10 per tumor class: `glioma`, `meningioma`, `pituitary`). Saves `dice_cases.csv`, `dice_summary.csv`, and `dice_examples.png`.
3. **Failure Gallery & Live Demo (`predict(path)`, Cells 31–32):**
   - `read_demo_slice(path)` safely loads 8-bit/16-bit grayscale or color images and rejects blank/degenerate inputs.
   - `predict(path)` returns `(label, score, steps)` and `show_steps(steps)` plots all 8 stages with the tumor outline mapped back to the original slice.
   - Failure gallery displays misclassified test slices with true vs. predicted labels and confidence scores.

---

## 💾 Generated Outputs (`WORK`)

Running [brain_tumor_template.ipynb](brain_tumor_template.ipynb) writes the following artifacts into `WORK` (`mri_outputs/`):

| Artifact | Description |
| --- | --- |
| `features.csv` | Combined train + test feature table (38 features + `image`, `label`, `split`). |
| `ablation.csv` | Cumulative feature-group ablation and shortcut baseline balanced accuracies. |
| `robustness.csv` | 50-slice accuracy & balanced accuracy across 7 image perturbations. |
| `dice_cases.csv`, `dice_summary.csv` | Per-image and per-class Dice scores on the 30 manual reference masks. |
| `pipeline.png` | 8-panel step-by-step visualization from `show_steps()`. |
| `importance.png` | Top 10 permutation-importance features bar chart. |
| `dice_examples.png` | Manual reference (green) vs. generated candidate (yellow) contour overlays. |
| `*.npz` | Cached preprocessed train/test arrays (`get_cache()`). |

---

## 🚀 Running the Notebook

### Option A: Google Colab
1. Open [brain_tumor_template.ipynb](brain_tumor_template.ipynb) in Google Colab.
2. Run **Runtime → Run all** (downloads the Kaggle dataset via `kagglehub` automatically).

### Option B: Local Jupyter / Python
1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scipy scikit-image scikit-learn opencv-python kagglehub
   ```
2. Execute [brain_tumor_template.ipynb](brain_tumor_template.ipynb) top-to-bottom. KaggleHub manages the dataset download.

---

## ⚠️ Hard Rules, Limitations & Discussion Notes

- **Hard Rules (CCS4505 Project 12):**
  - No deep learning (no CNNs, pretrained weights, Keras, PyTorch, or TensorFlow).
  - Classifiers from `scikit-learn` only (`RandomForestClassifier`, `SVC`, plus `KNeighborsClassifier` and `LogisticRegression` baselines), trained strictly on handcrafted features.
  - Held-out test set untouched during `GridSearchCV` tuning and model selection.
- **Known Limitations (documented in the notebook & PDF):**
  - **Shortcut cues:** Merged Kaggle sub-datasets differ in image dimensions and brightness (`size, crop and global brightness` alone reaches `75.3%`).
  - **Mixed views & bright normal tissue:** Axial, coronal, and sagittal slices are mixed; high-percentile thresholding can lock onto bright non-tumor structures (e.g., `0.0` Dice on glioma `1841` and meningioma `287` in the Dice examples).
  - **No patient IDs:** Folder labels lack patient identifiers, so perceptual fingerprinting prevents exact/near-duplicate image leakage across splits rather than guaranteeing patient-level separation.

*Educational image-processing and classical ML project — not a clinical diagnostic system.*
