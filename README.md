# Brain Tumor Detection in MRI

**Status:** End-to-end classical pipeline implemented in [brain_tumor_template.ipynb](brain_tumor_template.ipynb).

## Overview

Classical image-processing and machine-learning pipeline for brain MRI slice analysis (`CCS4505 Digital Image Processing — Project 12`). Without using deep learning, the system takes a brain MRI slice of any size or orientation, isolates the brain region, segments a bright tumor candidate, extracts handcrafted shape/intensity/position/texture/symmetry features, and classifies the slice using a two-stage scikit-learn cascade:

1. **Stage 1 (Gate):** tumor versus `notumor`.
2. **Stage 2 (Subtype):** `glioma`, `meningioma`, or `pituitary` (for slices predicted as tumor).

## Repository files

| File | Description |
| --- | --- |
| [brain_tumor_template.ipynb](brain_tumor_template.ipynb) | Main end-to-end Colab/Jupyter notebook containing all 6 pipeline stages, visualizations, feature extraction, model tuning, held-out test evaluation, robustness testing, Dice evaluation, and the `predict(path)` demo. |
| [Brain Tumor Detection in MRI — Project Requirements and Task Division.pdf](Brain%20Tumor%20Detection%20in%20MRI%20—%20Project%20Requirements%20and%20Task%20Division.pdf) | Course project specification: hard rules (classical CV + scikit-learn only, no deep learning), shared function signatures, team task division, discussion prep questions, and risk mitigations. |
| [README.md](README.md) | Project documentation covering repository files, dataset handling, pipeline stages, features, models, and generated outputs. |

## Dataset and deduplication

The pipeline uses the [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (`masoudnickparvar/brain-tumor-mri-dataset`), downloaded via `kagglehub` (or read from `MRI_DATA_DIR` if set).

- **Classes:** `glioma`, `meningioma`, `pituitary`, `notumor`.
- **Perceptual fingerprint deduplication:** `fingerprint(gray)` computes a small perceptual hash across all 7,200 readable images. Conflicting fingerprints across classes (3) and training fingerprints that also appear in the official `Testing` folder (284) are excluded before sampling.
- **Seeded sampling (`SEED = 42`):** **500 images per class** for training (`N_TRAIN = 500`) and **150 images per class** for held-out testing (`N_TEST = 150`).
- **Caching:** `get_cache()` stores preprocessed arrays as `.npz` files in `WORK` (`MRI_WORK_DIR`, defaulting to `mri_outputs`) to avoid recomputing preprocessing across runs.

## Image processing pipeline

1. **Preprocessing (`preprocess()`):**
   - `crop_margins(gray)`: Gaussian blur (`3×3`), binary threshold (`CROP_THRESH = 5`), morphological opening (`3×3`, 2 iterations), and largest external contour bounding box to strip black margins.
   - `resize_pad(img, size=256)`: aspect-preserving resize with zero padding to `256×256`, followed by `3×3` median filtering (`denoised`).
   - `normalize(img, method="stretch")`: compares `"stretch"` (1–99% percentile stretch), `"hist_eq"`, and `"clahe"` (`CLAHE_CLIP = 2.0`, `CLAHE_TILES = (8, 8)`). `"stretch"` is the default because it preserves the intensity ordering of nonzero brain pixels without amplifying background noise.
2. **Brain mask (`brain_mask()`):**
   - Tries Otsu thresholding followed by fallback thresholds `(12, 30, 50, 70)`, fills interior holes, keeps the largest connected component (`head`), and applies size-scaled elliptical erosion (`EROSION_FRAC = 0.08 * sqrt(head_area)`) to drop the outer skull ring.
   - Selects the first mask whose `brain / head` area ratio falls within `BRAIN_RATIO_RANGE = (0.3, 0.9)` (or the closest to `0.6`).
3. **Tumor candidate segmentation (`segment_tumor()`):**
   - Thresholds inside `brain` at `TUMOR_PERCENTILE = 95`, applies a `5×5` elliptical morphological opening, keeps the largest connected component, and fills holes.
4. **Location and visualization (`candidate_position()`, `to_original()`, `show_steps()`):**
   - Maps the candidate centroid relative to the brain bounding box (`nx`, `ny`) and normalized distance to the brain border, assigning `"base"` (`ny >= 0.65`), `"edge"` (`border < 0.09`), `"center"`, or `"no candidate"`.
   - `to_original()` projects the `256×256` mask back to the original slice coordinates, `draw_outline()` draws the colored contour on the original MRI, and `show_steps()` displays all 8 stages in one figure (`pipeline.png`).

## Features

`extract_features(steps)` computes one feature vector per slice (exported to `features.csv`). When no candidate is segmented, candidate-dependent features are set to `0` and `has_cand` records the missing candidate:

- **Whole-brain & symmetry:** `brain_mean`, `brain_std`, `brain_skew`, `brain_entropy`, and left/right brain mirror absolute intensity difference.
- **Shape & presence:** `has_cand`, candidate area (and relative to brain area), solidity, eccentricity, circularity, extent, major/minor axis.
- **Intensity & contrast:** candidate mean, max, std, and contrast against the surrounding brain ring.
- **Position:** normalized centroid coordinates (`nx`, `ny`) inside the brain box and normalized distance to the brain border (used to show pituitary tumors clustering near the base).
- **Texture:** GLCM properties averaged across 4 angles (`GLCM_LEVELS = 16`) and a 10-bin uniform LBP histogram (`LBP_P = 8, LBP_R = 1`).

## Machine learning and evaluation

All classifiers are built from `scikit-learn` using `Pipeline([("scale", StandardScaler()), ("model", ...)])` and tuned with 5-fold `StratifiedKFold` `GridSearchCV` (`balanced_accuracy`) on the training set only:

- **Models:** **Random Forest** and **SVM** (with **kNN** and **Logistic Regression** baselines).
- **Architectures compared:** Two-stage cascade (`cascade_predict()` routing Stage 1 tumor vs `notumor` into Stage 2 subtype classification; `SVM` selected for the demo) versus a direct 4-class classifier.
- **Diagnostics:** Shortcut/brightness-only baseline check, cumulative feature-group ablation, permutation/RF feature importance, held-out test confusion matrices and per-class precision/recall/F1, and a failure gallery of misclassified test slices.

## Robustness, Dice evaluation, and live demo

- **Robustness set:** Evaluates the final cascade on 50 test slices under 7 conditions (original, Gaussian noise, ±30% brightness, `5×5` Gaussian blur, and ±10° rotation), saving results to `robustness.csv`.
- **Dice evaluation (`dice_score()`):** Evaluates segmentation overlap in original slice coordinates against 30 published manual reference masks (10 per tumor class), saving `dice_cases.csv`, `dice_summary.csv`, and `dice_examples.png`.
- **Live demo (`predict(path)`):** Reads any grayscale/color/high-bit-depth slice via `read_demo_slice(path)`, runs the full pipeline, and returns `(label, score, steps)` for display with `show_steps(steps)`.

## Running the notebook

1. Open [brain_tumor_template.ipynb](brain_tumor_template.ipynb) in Google Colab (or Jupyter with `opencv-python`, `scikit-image`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `matplotlib`, and `kagglehub` installed).
2. Optionally set `MRI_DATA_DIR` (local dataset path) and `MRI_WORK_DIR` (output directory, default `mri_outputs`).
3. Run all cells top to bottom. Outputs (`features.csv`, `robustness.csv`, `dice_cases.csv`, `dice_summary.csv`, and report PNG figures such as `pipeline.png` and `dice_examples.png`) are written to `WORK`.

This is an educational image-classification project, not a clinical diagnostic system.
