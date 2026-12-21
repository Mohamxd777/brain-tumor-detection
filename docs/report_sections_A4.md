# Report Sections — Dataset and Features (Pages 1–2, Task A4)

Ready-to-paste replacement text and tables for pages 1–2 of `docs/report.pdf`, aligned with the executed `brain_tumor_template.ipynb` (`features_v2.csv`).

---

## Dataset and split (Page 1)

We screened all **7,200** readable slices from the Kaggle `Training` and `Testing` folders (`0` unreadable) using a perceptual fingerprint (`9 × 8` area-resized horizontal intensity comparison). We removed **3** fingerprints associated with conflicting class labels, kept one image per fingerprint within each folder, and removed **284** training fingerprints that also appeared in the official `Testing` folder before sampling **500** training and **150** test slices per class (`SEED = 42`).

| Class | Eligible train | Selected train | Eligible test | Selected test |
| --- | ---: | ---: | ---: | ---: |
| glioma | 1,387 | 500 | 381 | 150 |
| meningioma | 1,279 | 500 | 389 | 150 |
| pituitary | 1,344 | 500 | 400 | 150 |
| notumor | 712 | 500 | 293 | 150 |

An additional feature-level repeat check on the sampled splits found **0** repeated fingerprints within training or test and **0** train/test fingerprint overlaps, but **2** pairs of `notumor` training slices with identical 38-feature rows (`Tr-no_579` / `Tr-no_1149` and `Tr-no_539` / `Tr-no_674`). Dropping the 2 duplicate rows yields **1,998** cleaned training rows and **600** test rows in `features_v2.csv`, with every row storing its `fp` fingerprint for grouped cross-validation.

> **Validation note:** The dataset provides only `Training` and `Testing` folders, and patient identifiers are unavailable in the folder labels. Model selection, hyperparameter tuning, and feature-cleaning medians used 5-fold stratified cross-validation on the training split (with `fp` stored for fingerprint-grouped validation); the held-out test split was evaluated once.

---

## Features, cleaning, and location (Page 2)

Starting from the 38 extracted measurements, `clean_features()` produces a **31-feature** cleaned table (`features_v2.csv`) without re-extracting any images:

* **Explicit location labels:** Each slice is assigned `center`, `base`, `edge`, or `none` using the cut-offs from `candidate_position()` (`cy >= 0.65` → `base`, else mean normalized mask-boundary distance `< 0.09` → `edge`, else `center`; `has_cand == 0` → `none`), encoded as four binary `location_*` indicators.
* **Impossible circularity capped:** **39** training rows had circularity `> 1.0` (due to pixel-perimeter underestimation on small regions) and were clipped to `1.0`.
* **Missing candidates imputed with training medians:** **23** training rows had no surviving candidate (`has_cand == 0`). Replacing their placeholder zeros with `NaN` and imputing from **training-set medians only** prevents empty candidates from placing a fake centroid at `(0, 0)` while `has_cand` still flags them.
* **Tiny-candidate texture masked:** **15** training candidates had area `< 30 px` (including **6** flat patches with `glcm_energy >= 0.999`). Their GLCM texture values were set to `NaN` and imputed with training medians.
* **Low-information columns dropped:** `max_int` was dropped because percentile stretching saturates it at `1.0` in **43.3%** of training rows. The **10** uniform LBP columns were dropped because removing them raised 5-fold CV balanced accuracy (`0.769` → `0.773`).
* **No test leakage:** All imputation medians were computed exclusively on the 1,998 training rows and applied unchanged to the 600 test rows.

### Candidate location by class (training split, n = 1,998)

| Class | center | base | edge | none | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| glioma | 173 (34.6%) | 260 (52.0%) | 67 (13.4%) | 0 (0.0%) | 500 |
| meningioma | 297 (59.4%) | 131 (26.2%) | 72 (14.4%) | 0 (0.0%) | 500 |
| pituitary | 232 (46.4%) | 166 (33.2%) | 98 (19.6%) | 4 (0.8%) | 500 |
| notumor | 256 (51.4%) | 162 (32.5%) | 61 (12.2%) | 19 (3.8%) | 498 |

These are image-coordinate proxies across mixed axial, coronal, and sagittal views.

### Feature-group ablation on the cleaned table (5-fold CV, Random Forest, 4 classes)

| Feature set | Balanced accuracy | Change vs cleaned |
| --- | ---: | ---: |
| Raw table (38 features) | 0.769 | −0.008 |
| Raw table without LBP (28 features) | 0.773 | −0.004 |
| **Cleaned table, all features (31 features)** | **0.777** | **0.000** |
| Cleaned without whole brain | 0.712 | −0.066 |
| Cleaned without position | 0.758 | −0.019 |
| Cleaned without intensity | 0.770 | −0.008 |
| Cleaned without symmetry | 0.770 | −0.007 |
| Cleaned without GLCM | 0.786 | +0.009 |
| Cleaned without shape | 0.776 | −0.001 |
| Cleaned, whole brain only (4 features) | 0.696 | −0.081 |

**Key takeaway:** Whole-brain intensity statistics carry most of the predictive signal—dropping them lowers balanced accuracy by **6.6 percentage points** (`0.777` → `0.712`), and those 4 features alone reach **0.696**. Position is the next strongest contributor (`−0.019` when omitted). Candidate shape (`−0.001`) and GLCM texture (`+0.009` when omitted) contribute little or add noise, which is consistent with the weak Dice overlap where the bright candidate frequently misses the true tumor region.
