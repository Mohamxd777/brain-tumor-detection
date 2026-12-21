# MRI project methodology and code walkthrough

[Project README](../README.md) · [Colab notebook](../brain_tumor_template.ipynb) · [Report](report.pdf) · [Discussion questions](discussion.md)

The current notebook has **48 executable cells**. The "Cell 1–22" headings below are retained as legacy labels for the original pipeline walkthrough, not absolute cell positions in the expanded notebook. Search by function name or notebook section heading. The final cleaned-feature evaluation is documented separately below and in [the evaluation notes](evaluation.md).

## Evaluation experiment map

| Run | Training input | Validation and gate | What it supports |
| --- | --- | --- | --- |
| Original, Section 6 | `features.csv`: 2,000 slices, 38 features | Stratified five-fold tuning; gate 0.50 | Original classification, `predict()`, saved top-10 failures, and 50-slice stress tests |
| Raw-feature retuning, Section 7.1 | `features.csv`: 2,000 slices, 38 features | Separate search; selected gate 0.425 | Intermediate raw-feature comparison, not the original run or final study |
| Final, Section 7.2 | `features_v2.csv`: 1,998 slices, 31 predictors | `StratifiedGroupKFold`, groups = `fp`; selected gate 0.550 | Final held-out table, bootstrap intervals, and current documentation/website confusion matrices |

All classification runs use the 600 held-out slices. Dice evaluates the fixed image-processing candidate on 30 published reference pairs; it is not a classification score. No new training or final-model robustness evaluation is implied by this documentation revision.

- [Data loading and preprocessing, cells 1–7](#cell-1--setup-and-configuration)
- [Brain mask and candidate, cells 8–9](#cell-8--brain-mask-candidate-and-overlay)
- [Feature extraction, cells 10–12](#cell-10--feature-extraction)
- [Training and experiment design, cells 13–16](#cell-13--inputs-folds-and-model-choices)
- [Test results and demo, cells 17–20](#cell-17--held-out-results)
- [Published masks and Dice, cells 21–22](#cell-21--published-reference-pairs)
- [Final cleaned-feature study, Section 7.2](#final-cleaned-feature-study-section-72)
- [Feature dictionary](#feature-dictionary) · [Runtime files](#runtime-files) · [Repository files](#repository-files)

## The three questions this project answers

| Question | Unit evaluated | Output |
| --- | --- | --- |
| Does the model route a slice to the tumor model? | 600 held-out grayscale slices, with tumor labels grouped together | Binary gate prediction, confusion matrix, accuracy, balanced accuracy and macro F1 |
| Can the model assign the correct final class? | The same 600 slices | Glioma, meningioma, pituitary or no tumor. A separate subtype-only test uses the 450 true tumor slices. |
| Does the bright outline overlap a manual contour? | 30 fixed published image-and-mask pairs, 10 per tumor type | Pixel-level Dice on the original grid. This evaluates the image-processing candidate. |

The classifier takes measurements from the processed image. The stage that draws the outline also runs on no-tumor slices and can select ordinary bright tissue. A correct image label and a correct contour measure different things.

## Cell 1 — Setup and configuration

Find `DATA = Path(dataset_dir or kagglehub.dataset_download(DATASET))` in this cell.

- `Path` handles the dataset and output directories. KaggleHub downloads the archive when `MRI_DATA_DIR` is unset. The extracted dataset must contain the official `Training/` and `Testing/` folders with class subfolders.
- OpenCV reads and transforms images. NumPy works on pixel arrays, SciPy fills holes and dilates masks, and scikit-image measures components and extracts texture. pandas builds the tables and Matplotlib makes the figures. scikit-learn is imported in cell 13.
- `SEED = 42` fixes sampling, fold shuffling, and supported model randomness. `cv2.setNumThreads(1)` limits OpenCV to one processing thread for this run.
- `WORK` defaults to `mri_outputs/` and is created if needed. The folder contains generated results and caches.

| Setting | Saved value | Purpose |
| --- | --- | --- |
| `CLASSES` | `glioma`, `meningioma`, `pituitary`, `notumor` | Defines labels and plotting order. `TUMOR_CLASSES` takes the first three. |
| `N_TRAIN`, `N_TEST` | 500, 150 per class | Fixes the class counts in both splits. |
| `IMG_SIZE`, `CROP_THRESH` | 256, 5 | Sets the square processing canvas and the crop's foreground threshold on an 8-bit intensity scale. |
| `NORM_METHOD`, `NORM_PERCENTILES` | `stretch`, (1, 99) | Chooses contrast stretching and its two endpoints. |
| `CLAHE_CLIP`, `CLAHE_TILES` | 2.0, (8, 8) | Configures adaptive equalization for the comparison plot. |
| `TUMOR_PERCENTILE` | 95 | Sets the initial bright-pixel threshold inside the brain mask. |
| `EROSION_FRAC`, `BRAIN_RATIO_RANGE` | 0.08, (0.3, 0.9) | Sets the erosion radius factor and the accepted fraction of head pixels that remains. |

## Cell 2 — Folder scan, duplicate screening, and sampling

Find `fingerprint(gray)`, `sample_by_class(frame, n)` in this cell.

1. The scan reads every regular file under the eight split-and-class combinations. It records the relative image path, class, folder, and fingerprint. Unreadable files are counted and skipped.
2. `fingerprint()` downsamples to **9 columns × 8 rows** with area interpolation. Each row yields eight comparisons. A bit is one when the right-hand pixel is brighter than its left neighbor. NumPy packs the 64 comparisons into eight bytes and converts them to a hex string. The string summarizes coarse image structure.
3. A fingerprint associated with more than one class is excluded for label ambiguity. Within each folder the code keeps one row per fingerprint. It then excludes remaining training fingerprints that also occur in the test folder.
4. `sample_by_class()` sorts filenames before seeded sampling. It checks each expected class explicitly and stops with the class name if there are too few eligible images. A final assertion checks that the two sampled sets share no fingerprints.

```python
overlap = official_train.fingerprint.isin(official_test.fingerprint)
official_train = official_train.loc[~overlap]
```

The saved scan found 7,200 readable files, three fingerprints with conflicting labels, and 284 remaining training fingerprints also present in the test folder. It saved `train_list.csv`, `test_list.csv`, and `split_counts.csv`. Distinct slices can have the same fingerprint, and some modified copies will differ. Patient identifiers are unavailable in these paths.

## Cell 3 — Crop the margins

Find `crop_margins(gray)` in this cell.

A 3 × 3 Gaussian blur smooths the temporary image used to find the crop. Thresholding at 5 makes a binary foreground mask. A morphological opening with a 3 × 3 square and two iterations suppresses small bright specks. The code finds the largest external contour and gets its bounding rectangle.

```python
x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
return gray[y:y+h, x:x+w], (x, y, w, h)
```

The returned crop uses pixels from the original grayscale image. The `(x, y, w, h)` tuple saves the original coordinates for the overlay. If the contour list is empty, the entire image is returned.

## Cell 4 — Resize and pad

Find `resize_pad(img, size=IMG_SIZE)` in this cell.

Let the crop have height `h` and width `w`. The scale is `s = 256 / max(h, w)`. The code multiplies both dimensions by the same scale, rounds each down to an integer with a minimum of one, and centers the result in a black 256 × 256 array. A 200 × 400 crop therefore becomes 128 × 256 before padding. Using one scale preserves the original proportions up to integer rounding.

The returned metadata is `(scale, x_offset, y_offset)`. The offsets show which rectangle inside the square contains the resized crop.

## Cell 5 — Normalize intensities

Find `normalize(img, method="stretch")` in this cell.

| Option | What it does | Role in this notebook |
| --- | --- | --- |
| `stretch` | Measures the 1st and 99th percentiles of nonzero pixels and maps the interval linearly into [0, 1], clipping outside it. | This is the saved pipeline setting. |
| `hist_eq` | Uses one global histogram equalization on the 8-bit image and scales the output to [0, 1]. | Included in the comparison panels. |
| `clahe` | Uses local histogram equalization with an 8 × 8 tile grid and a clip limit of 2.0. | Included in the comparison panels. |

The stretch calculation is `clip((pixel - lo) / (hi - lo + 1e-6), 0, 1)`. Zero padding is excluded when estimating the percentiles. The small denominator offset also covers flat inputs. The result is a float image. The next cell rounds it back to 8-bit intensities.

## Cell 6 — Preprocessing as one operation

Find `preprocess(gray)`, `read_image(image)`, `save_figure(fig, filename)` in this cell.

- `read_image()` resolves a path relative to the dataset and decodes it in grayscale. It raises an error if decoding fails.
- `preprocess()` checks that its input is a nonempty 2D array. It crops, pads, applies a 3 × 3 median filter, normalizes, and converts the result to 8-bit with `round(255 × normalized)`. Median filtering replaces a pixel with a neighborhood's middle value. The `denoised` image feeds the head mask and the `normalized` image feeds the candidate and its features.
- The returned dictionary contains `original`, `cropped`, `denoised`, `normalized`, `box`, and `pad`. Keeping both arrays and coordinate metadata lets later cells trace the result back through the pipeline.
- `save_figure()` writes the figure to the output folder, displays it, then closes the Matplotlib figure. This cell saves `normalization.png` for one training slice per class, comparing the three normalization choices with the denoised image.

## Cell 7 — Before-and-after plots

The 8 × 4 grid takes the first two sampled training images per class. Each row shows the original slice, normalized slice, and two histograms with 24 bins. Histograms count pixels above zero so black background takes up less of the plot. The figure is `preprocessing.png`.

Read this as a preprocessing check. It shows which visible details and intensity ranges change when pixels are cropped, denoised, and normalized.

## Cell 8 — Brain mask, candidate, and overlay

Find `brain_mask()`, `segment_tumor()`, `candidate_position()`, `to_original()`, `find_candidate()`, `process_image()`, `draw_outline()`, `show_steps()` in this cell.

### Estimate the head and brain region

`brain_mask(denoised)` starts with Otsu's threshold, which partitions the image intensities by maximizing between-group variance. The code thresholds the image, fills enclosed holes, and keeps the largest connected foreground region as the head. It then erodes that region using an ellipse so that the outer edge recedes.

The integer radius is `max(1, int(0.08 × sqrt(head area)))`. The square root converts a pixel area to a length scale. The returned ratio is `brain pixels / head pixels`. The code accepts the first ratio between 0.30 and 0.90, trying thresholds 12, 30, 50, and 70 after Otsu. If none qualifies, it keeps the proposal closest to 0.60. With no foreground region it returns empty masks. This is a rough geometric estimate of the brain region.

### Select a bright candidate

`segment_tumor(normalized, brain)` computes the 95th intensity percentile using only pixels inside the brain mask. It keeps pixels at or above that cutoff, so intensity ties can retain more than 5% of the pixels. The 5 × 5 elliptical opening suppresses thin structures, then the code keeps the largest connected component, fills its holes, and intersects it with the brain mask. An empty or flat brain region, or an opening that removes every component, produces an empty candidate.

### Measure the candidate location and draw it

- `candidate_position()` takes the mean row and column of candidate pixels. It expresses each coordinate relative to the brain mask's bounding rectangle. The distance transform gives each brain pixel's approximate distance to the closest background pixel. The mean over candidate pixels is divided by the larger brain-box span.
- If normalized y is at least 0.65, the location tag is `base`. Otherwise it is `edge` when normalized boundary distance is below 0.09, or `center`. An empty mask gets `no candidate`. The tags refer to image geometry across mixed orientations.
- `to_original()` removes the padding, resizes the binary mask to the saved crop size with nearest-neighbor interpolation, and pastes it at the original crop coordinates. Nearest-neighbor keeps the values binary.
- `find_candidate()` returns the head, brain, candidate, and brain-to-head ratio. `process_image()` combines those with preprocessing outputs and the location tag. Training and the demo call the same mask code.
- `draw_outline()` traces a nonempty candidate in yellow on the original image. `show_steps()` lays out seven intermediate views and the overlay. The saved `pipeline.png` comes from the first sampled pituitary training slice.

## Cell 9 — Mask and outline grids

The cell uses the fixed seed to pick five training images per class. `brain_masks.png` displays a green brain contour and its brain-to-head ratio. `outlines.png` uses the first three images per class from the same sample, showing the yellow candidate returned to original coordinates and its image-position tag. Look across classes for plausible masks, missing masks, and clearly misplaced bright regions.

## Cell 10 — Feature extraction

Find `extract_features(steps)` in this cell.

The function consumes the normalized 8-bit image, the brain mask, and the candidate mask, and produces one dictionary with **38 numeric values**. Whole-brain intensity and symmetry statistics are computed first. If the brain mask is empty, the full image supplies those statistics. All candidate-dependent measurements start at zero. If there is no candidate, `has_cand = 0` makes that situation explicit.

With a candidate present, scikit-image's region properties give its size, axes, and geometry. The local comparison ring is four binary dilations of the candidate, restricted to the brain and excluding the candidate. For texture, the code divides 8-bit intensities into 16 levels for GLCM, and separately computes a uniform LBP histogram. [See every exported feature](#feature-dictionary)

```python
ring = ndi.binary_dilation(cand, iterations=4) & brain & ~cand
patch = (gray[r0:r1, c0:c1] // (256 // GLCM_LEVELS)).astype(np.uint8)
```

The GLCM patch includes pixels in the candidate's bounding rectangle. The LBP histogram counts patterns at candidate pixels. The surrounding pixels can still contribute to a candidate pixel's LBP pattern.

## Cell 11 — Build and cache feature rows

Find `preprocessed_arrays(frame, split)`, `prepare_features(frame, split)` in this cell.

The optional `*_preprocessed.npz` cache stores two `uint8` arrays per split, each shaped `(number_of_images, 256, 256)`. The notebook reuses it when the ordered image paths, fingerprints, and preprocessing settings match. `PREPROCESS_VERSION` is the explicit cache key to update after changing how the preprocessing code works.

On either a cold or warm run, `prepare_features()` recomputes masks and measurements using the denoised and normalized arrays. It joins the numeric rows onto the corresponding image paths and labels. This cell builds the training features and asserts that every numeric entry is finite. The test feature table is built later, in cell 17.

## Cell 12 — Plot positions and feature distributions

`with_candidate` selects the training rows with `has_cand = 1`. The first figure plots `cx` and `cy` by label and marks `cy = 0.65`. The vertical axis goes from 0 at the top to 1 at the bottom. The summary table stores median y and the fraction in that lower box. In this run, **33.5% of pituitary** candidates and **52.0% of glioma** candidates fell there. The positions come from heuristic masks in mixed views.

A second figure compares eight features across the classes with box plots. The cell writes `position.png`, `position_summary.csv`, and `feature_distributions.png`. These are training-set exploration figures.

## Cell 13 — Inputs, folds, and model choices

Find `FEATURES`, `X_train`, `y_train`, `tumor_train`, `StratifiedKFold`, `model_specs` in this cell.

`FEATURES` preserves the exported feature order and excludes the filename and class label. `X_train` is the 2,000 × 38 feature matrix. `y_train` contains the four class names, and `tumor_train` is the Boolean target for the gate. Stratified five-fold cross-validation shuffles with seed 42 and aims to keep the relevant target proportions in each fold.

| Model | Saved configuration and search |
| --- | --- |
| Random Forest | 120 decision trees with balanced class weights. Searches maximum depth 12 or unlimited and minimum leaf size 1 or 3. |
| RBF SVM | RBF kernel, balanced class weights, probability estimates enabled. Searches `C = 0.5, 2, 8` with `gamma="scale"`. Higher `C` applies a larger penalty to training errors. |

A forest combines many trees' predictions. The RBF SVM uses distances in the scaled feature space to fit a nonlinear boundary. Class weighting matters most for the binary gate, whose tumor group contains three classes and therefore three-quarters of the training slices.

## Cell 14 — Fit three classifiers per family

Find `tune_model(model, grid, X, y)` in this cell.

```python
estimator = Pipeline([("scale", StandardScaler()), ("model", model)])
search = GridSearchCV(estimator, grid, cv=cv, scoring="balanced_accuracy", n_jobs=1)
```

`StandardScaler` subtracts a fitted feature mean and divides by its fitted standard deviation. Fitting it inside the pipeline means each fold's validation rows are transformed with statistics learned from that fold's training rows. `GridSearchCV` tries the settings on the training folds and refits the best pipeline on the supplied training data.

| Model in each family | Training input | Target |
| --- | --- | --- |
| Gate | All 2,000 training rows | Tumor or no tumor |
| Subtype | 1,500 true tumor rows | Glioma, meningioma or pituitary |
| Direct | All 2,000 training rows | One of the four final labels |

The winning estimators are stored in `trained`. Direct kNN with 7 neighbors and logistic regression with balanced class weights are additional training-validation comparisons. The final held-out table focuses on the two main families and the shortcut and majority baselines.

## Cell 15 — Route predictions and select the model family

Find `most_likely_subtype(model, X)`, `cascade_predict(gate, subtype, X)` in this cell.

```python
is_tumor = tumor_probability >= 0.5
labels = np.full(len(X), "notumor", dtype=object)
scores = 1 - tumor_probability
```

The code finds the gate probability column for the Boolean class `True`. At 0.50 or higher the slice goes to the subtype model, which chooses the greatest of its three class probabilities. On the tumor route the displayed score is the gate's tumor probability multiplied by the selected subtype probability. For example, 0.72 × 0.80 gives a model score of 57.6%. On the no-tumor route the score is the gate's complement, so 0.28 tumor probability gives 72% for the chosen no-tumor route. These scores have not been calibrated as end-to-end probabilities of a correct label.

To choose a model family, the loop clones the tuned gate and subtype estimators and refits them on each training fold. The subtype is fitted to tumor rows from that fold alone. It gathers one cascade prediction per training row and calculates balanced accuracy. The selected SVM scored 78.1% on this development calculation, compared with 76.4% for Random Forest. This uses settings already tuned using the training data, so the estimate can be optimistic. The official test rows are reserved for cell 17.

## Cell 16 — Ablation, shortcut baseline, and permutation importance

Find `groups`, `shortcut_features(frame)`, `permutation_importance(...)` in this cell.

1. **Feature ablation.** The code fits the fixed reference Random Forest on shape columns, then adds intensity, position, texture, and symmetry in that order. It also evaluates the complete set with the position features removed. Training-fold balanced accuracy was about 77.2% with all features and 75.0% with position removed. This measures the effect of omitting those columns in this setup.
2. **Shortcut baseline.** `shortcut_features()` reads the original grayscale image and measures width, height, crop area divided by original area, the mean and standard deviation of nonzero pixels, and the nonzero fill fraction. The baseline uses the same folds and publishes a held-out score in the next cell. Those columns can capture source or acquisition differences associated with labels.
3. **Permutation importance.** The code fits one forest on the first training fold's fitting rows. On that fold's validation rows it shuffles one feature at a time three times and measures the average loss of balanced accuracy. It plots the ten largest decreases. Correlated features can share an effect, and the plot represents one fold.

Outputs are `ablation.csv` and `importance.png`.

## Cell 17 — Held-out results

**Original experiment, Section 6:** the metrics and output filenames described in this subsection use 38 raw features and a 0.50 gate. For the final cleaned-feature results and the current published matrix image, see [Section 7.2 below](#final-cleaned-feature-study-section-72).

Find `add_result(family, task, actual, predicted)` in this cell.

The cell prepares the test features using the same mask logic, asserts finiteness, and appends the training and test rows into `features.csv`. Each main family gets four scores. The shortcut experiment fits on its separate training columns and predicts on the held-out columns. The binary majority baseline predicts tumor for every row because 75% of the training rows are tumor slices.

The original three-panel plot remains embedded in notebook Section 6. The shared file `images/confusion-matrices.png` has been updated to the final Section 7.2 run, so it must not be used to illustrate the original counts in the following table.

| Panel | Rows tested | How to read it |
| --- | ---: | --- |
| Binary gate | 600 | Compare Boolean predictions with the tumor/no-tumor truth. In the saved SVM run, 414 of 450 tumor slices were routed correctly and 137 of 150 no-tumor slices were rejected by the gate. |
| Subtype on true tumors | 450 | Give the subtype classifier every true tumor row. This measures subtype performance independently of gate failures. |
| Four-class cascade | 600 | Use both stages. A missed tumor remains no tumor, and a no-tumor slice routed to the subtype stage receives a tumor label. |

Row labels are the actual class and column labels are the predicted class. Diagonal counts are correct. The other counts show which labels were confused.

- **Accuracy** divides correct predictions by all rows.
- **Recall** divides true positives for a class by the actual count of that class.
- **Precision** divides true positives by the number predicted as that class.
- **F1** is the harmonic mean of precision and recall. **Macro F1** averages the class F1 values with equal weight.
- **Balanced accuracy** averages class recall with equal weight. It equals accuracy on this balanced four-class test, while the binary test has three times as many tumors as no-tumor slices.

The selected two-stage SVM made **551 / 600** correct binary decisions and **443 / 600** correct final decisions. Direct SVM classified **448 / 600** correctly, while the shortcut baseline classified **452 / 600** correctly. The shortcut baseline scored 1.5 percentage points above the measured-feature cascade. The stage tables, per-class CSVs, and confusion matrices record where the errors occurred.

## Cell 18 — Single-image demo

Find `read_demo_slice(path)`, `predict(path)` in this cell.

**Original-model demo:** `predict()` uses `final_gate`, `final_subtype`, and `FEATURES` (38 predictors, gate 0.50). Section 7.2's `gate_final`, `subtype_final`, and `FEATS` are different variables. Running the final study does not replace this demo's fitted models. The browser bundle also contains 38-feature models fitted on 2,000 training slices, not the final 31-feature models.

`read_demo_slice()` opens a grayscale or color-encoded file in grayscale. If OpenCV returns 8-bit values, it keeps them. Otherwise it scales by `255 / max(1, observed max)`, rounds, clips, and converts to `uint8`. This allows 16-bit reference PNGs and user images to use the same processing path. `predict()` rejects unreadable files, flat images, and images with fewer than two rows or columns.

```python
steps = process_image(gray)
row = pd.DataFrame([extract_features(steps)], columns=FEATURES)
labels, _, scores = cascade_predict(final_gate, final_subtype, row)
```

Explicitly supplying `FEATURES` gives the one-row input the same column order as training. The function returns the label, model score, and intermediate data. The cell demonstrates the first held-out row and saves `demo.png`.

In the saved demo, `Testing/glioma/Te-gl_348.jpg` produced the label `glioma` with a model score of **86.6%**. Its feature row records `has_cand = 1`, `area = 354`, `area_rel ≈ 0.0120`, and `cy ≈ 0.980`. That means the selected patch contains 354 processing-grid pixels, covers about 1.2% of the estimated brain mask, and sits low in the brain bounding box. These values describe the candidate shape in the slice. The score comes from the models using the full feature vector.

## Cell 19 — Failure gallery

**Original-model evidence:** this is the Section 6 SVM gallery, not a new error analysis of the Section 7.2 models. Nine of its ten selected errors are tumor slices rejected as `notumor`; the other is `meningioma → pituitary` with a 99.6% model score. This selected top-10 count is not the proportion of gate errors across all mistakes. [The full gallery and per-case discussion](evaluation.md#original-experiment-failure-gallery) retain that scope.

`np.flatnonzero(predicted != y_test)` first locates every wrong final label. The code sorts those indices by decreasing model score, takes ten, and redraws the original and candidate outline for each. Each case records the actual and predicted labels, whether the error came from the gate or subtype, and measurements such as area fraction, ring contrast, and brain-to-head ratio.

In the saved gallery, `Testing/meningioma/Te-me_169.jpg` passed the gate and was labeled pituitary. `Testing/glioma/Te-gl_103.jpg` was routed to no tumor even though a candidate was drawn. Those examples identify the decision step to inspect. The measurements leave the cause of the classification error open. Outputs are `failures.csv` and `failure_gallery.png`.

## Cell 20 — Image perturbations

**Original-model evidence:** all saved scores in `robustness.csv` use the original 38-feature two-stage SVM and 0.50 gate. They were not rerun with the final cleaned-feature models.

Find `rotate(gray, degrees)` and the `transforms` dictionary in this cell.

The cell samples 13 rows per label from the held-out set, then takes 50 from those 52 with seed 42. Every condition uses the same 50 underlying images and the same trained models. Conditions are the original image, Gaussian noise with standard deviation 12 on the 8-bit scale, 30% dimming, 30% brightening, 5 × 5 Gaussian blur, and rotations of −10° and +10° about the image center. Values are clipped to the image intensity range after brightness or noise changes.

Each transformed image runs through the entire feature pipeline again. The saved accuracy was 78% for the original subset and 56% after +10° rotation. The subset was small, and these synthetic tests measure sensitivity to the specified changes. Results are in `robustness.csv`.

## Cell 21 — Published reference pairs

Find `REFERENCE_IDS`, `public_bytes(url)`, `reference_paths()` in this cell.

The manifest lists ten fixed source IDs for each tumor type. `reference_paths()` first checks whether both images in every pair are cached in `reference_cache/`. If there are gaps, it pages through the public dataset index and downloads the missing `<id>_image.png` and `<id>_mask.png` files. The fetch function uses a time limit and retries transient failures. If the index ends before every requested ID appears, it raises an error listing the missing IDs.

These published masks supply the annotation reference for Dice. The classifiers fit on features from the Kaggle training slices. The published masks enter only the overlap calculation. The course plan calls for team-drawn masks; verify whether published annotations are acceptable for submission. [Original annotations](https://doi.org/10.6084/m9.figshare.1512427), [PNG source used by the notebook](https://huggingface.co/datasets/Srushrey/Figshare_Brain_Tumor)

## Cell 22 — Dice on the original pixel grid

Find `dice_score(candidate, reference)` in this cell.

The image goes through `process_image()`, and `to_original()` maps the candidate back to the same grid as the manual mask. Mask pixels greater than zero count as foreground. The scorer checks that the grids have matching dimensions and the reference contains foreground.

```text
Dice = 2 × overlapping foreground pixels / (candidate foreground pixels + reference foreground pixels)
```

If a 40-pixel candidate overlaps 20 pixels of a 60-pixel reference, Dice is 0.40. An empty candidate against a nonempty reference scores zero. Identical foreground masks score one. The saved mean Dice from 10 slices per type was approximately 0.0005 for glioma, 0.334 for meningioma, and 0.135 for pituitary. In the saved figure, the yellow candidate on glioma case 1841 lies left of the green manual contour. The two outlines do not overlap.

The cell writes the per-slice results, class summary, and a three-image overlay figure. The reference source shares material with the classification release, so these overlap numbers describe the fixed evaluation pairs. The course's team-drawn-mask requirement is not automatically satisfied by using published manual annotations; instructor acceptance remains unconfirmed.

## Final cleaned-feature study (Section 7.2)

Find the notebook heading **7.2 Results on the engineered features (`features_v2.csv`)**, followed by B0–B6. Use headings and function names rather than absolute cell indices, which change as cells are inserted.

The setup reads 1,998 training rows and 600 test rows, selects 31 numeric predictors, and excludes `image`, `label`, `split`, `fp`, and the nonnumeric `location` label from predictors. The four numeric location indicators remain predictors. `fp` is passed as a group label to `StratifiedGroupKFold(5, shuffle=True, random_state=42)`. It is not a patient identifier.

`GridSearchCV` compares Random Forest and SVM independently for the gate, true-tumor subtype, and direct four-class tasks using balanced accuracy. The saved choices are SVM for all three. The gate threshold is selected on training-fold predictions as 0.550. The scaler is inside the fitted model pipeline. Cleaning medians were computed from the full training split before this downstream CV, not refitted within each fold; no test medians are used. Fully fold-isolated imputation and nested selection are future validation improvements.

| Final held-out evaluation | n | Accuracy | Balanced acc | Macro F1 | 95% CI (bal. acc) |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 gate, t = 0.550 | 600 | 92.0% | 92.0% | 89.9% | 89.4%–94.3% |
| Stage 2, true tumors | 450 | 75.6% | 75.6% | 75.4% | 71.7%–79.3% |
| Two-stage, t = 0.50 comparison | 600 | 76.0% | 76.0% | 75.6% | 72.6%–79.3% |
| **Two-stage, t = 0.550 selected** | **600** | **75.3%** | **75.3%** | **74.9%** | **72.0%–78.4%** |
| Direct four-class SVM | 600 | 75.8% | 75.8% | 75.5% | 72.4%–78.9% |

![Final Section 7.2 confusion matrices at selected threshold 0.550](images/confusion-matrices.png)

The final gate correctly routes 414/450 tumor slices and rejects 138/150 no-tumor slices: 552/600 correct. The selected cascade gets 452/600 final labels correct; the 0.50 comparison gets 456/600; the direct SVM gets 455/600. Stage 2 is evaluated independently on all 450 true tumors. Confidence intervals use 1,000 bootstrap resamples of fixed predictions. Overlapping intervals alone do not establish equivalence or replace a paired comparison.

The original size/crop/brightness diagnostic gets 452/600 correct on the same test split, matching the selected final cascade. It is a shortcut diagnostic, not another 31-feature model. The final position ablation is a training-CV result: pituitary recall 70.0% to 75.2%, F1 70.4% to 75.8%, and overall balanced accuracy 76.6% to 79.3%. Keep these values separate from the older Random Forest ablations above.

Section 7 writes `test_results_B.csv` in the current working directory. Section 7.2 reuses that filename after Section 7.1, so a full sequential run leaves the final cleaned-feature results there. The original `WORK/test_results.csv`, `WORK/robustness.csv`, and `WORK/failures.csv` retain their original experiment meanings. The complete final per-class report, original tables, figures, demo script, and limitations are in [the evaluation notes](evaluation.md) and [report pages 3–6](report.pdf).

## Feature dictionary

The CSV has **41 columns**. The 38 features below are joined to `image` (relative source path), `label` (folder label), and `split` (`train` or `test`). Feature distances use the processed 256 × 256 grid or normalized image coordinates. Pixels have not been converted to physical millimeters.

| Family | CSV columns | Calculation |
| --- | --- | --- |
| Brain intensity | `brain_mean`, `brain_std` | Mean and standard deviation of normalized brain-mask pixels on [0, 1]. |
| Brain intensity | `brain_skew` | Mean cubed standardized intensity, with zero for negligible standard deviation. |
| Brain intensity | `brain_entropy` | −Σ p log₂ p over the nonempty bins of a normalized 256-bin intensity histogram. |
| Symmetry | `sym_diff` | Mean absolute intensity difference with the left–right mirrored brain-box image where both brain masks overlap. |
| Presence | `has_cand` | 1 for a nonempty candidate, 0 for an empty candidate. |
| Size | `area`, `area_rel`, `perimeter` | Foreground pixel count, fraction of brain-mask pixels, and estimated boundary length in pixels. |
| Shape | `solidity`, `extent` | Candidate area divided by convex hull area or bounding-box area, respectively. |
| Shape | `major_axis`, `minor_axis`, `eccentricity` | Axis lengths and elongation of the ellipse with matching second moments. Eccentricity approaches zero for a circle. |
| Shape | `circularity` | 4π × area / perimeter², with zero when perimeter is zero. |
| Candidate intensity | `mean_int`, `max_int`, `std_int` | Mean, maximum, and standard deviation inside the candidate, on [0, 1]. |
| Candidate intensity | `ring_contrast` | Candidate mean minus the surrounding ring mean, or zero with an empty ring. |
| Position | `cx`, `cy` | Candidate centroid relative to the brain bounding box. |
| Position | `center_distance` | Euclidean distance from (`cx`, `cy`) to the normalized box center (0.5, 0.5). |
| Position | `border_distance` | Mean candidate-pixel distance to the brain-mask exterior divided by the larger brain-box span. |
| Symmetry | `sym_cand` | Mirrored intensity difference averaged over candidate pixels where both brain masks overlap. |
| GLCM | `glcm_contrast`, `glcm_homog`, `glcm_energy`, `glcm_corr` | Contrast emphasizes large gray-level differences. Homogeneity emphasizes near-equal neighbors. Energy measures concentration of the pair histogram. Correlation measures the linear relationship between neighboring levels. |
| LBP | `lbp_0` through `lbp_9` | Ten normalized counts of uniform local binary patterns using 8 neighbors at radius 1. Bins 0–8 encode the number of brighter-or-equal neighbors for a uniform pattern. Bin 9 groups the remaining patterns. |

GLCM counts pairs one pixel apart at 0°, 45°, 90°, and 135°. The matrices are symmetric and normalized and the four directions are averaged after measuring each property. LBP compares each pixel with its circular neighbors. The uniform encoding groups circular codes with at most two transitions between zero and one.

## Runtime files

Runtime outputs are under `mri_outputs/` by default. In a fresh Colab session that is normally `/content/mri_outputs/`.

| Files | Producer and contents |
| --- | --- |
| `train_list.csv`, `test_list.csv`, `split_counts.csv` | Cell 2 records selected relative paths and class counts before and after sampling. |
| `normalization.png`, `preprocessing.png` | Cells 6–7 compare normalization methods and show before/after pixels and histograms. |
| `pipeline.png`, `brain_masks.png`, `outlines.png` | Cells 8–9 visualize intermediate arrays, mask coverage and original-image outlines. |
| `train_preprocessed.npz`, `test_preprocessed.npz` | Cells 11 and 17 store the cached denoised and normalized stacks, ordered paths, fingerprints, and settings. |
| `position.png`, `position_summary.csv`, `feature_distributions.png` | Cell 12 records the candidate position and selected feature distribution plots. |
| `training_cv.csv` | Cell 15 records the development scores used to select the demo family. |
| `ablation.csv`, `importance.png` | Cell 16 records the feature-subset comparisons and permutation plot. |
| `features.csv`, `test_results.csv`, `confusion_matrices.png`, `stage1_report.csv`, `stage2_report.csv`, `classification_report.csv` | Cell 17 exports the feature table, main metrics, matrices, and the stage-level per-class reports. |
| `demo.png`, `failures.csv`, `failure_gallery.png` | Cells 18–19 export the demo processing panels and top-scoring errors. |
| `robustness.csv` | Cell 20 records one row per image transformation. |
| `reference_cache/`, `dice_cases.csv`, `dice_summary.csv`, `dice_examples.png` | Cells 21–22 cache the published pairs and export overlap results and examples. |

To reuse an extracted dataset or change the output directory in Colab, set these before cell 1. The example paths must exist or be writable, as appropriate.

```python
import os

os.environ["MRI_DATA_DIR"] = "/content/brain-tumor-mri-dataset"
os.environ["MRI_WORK_DIR"] = "/content/mri_outputs"
```

The models are fitted into the session's memory. A fresh runtime needs the training cells before `predict()` can run. Files in Colab's ephemeral storage should be downloaded or copied to a persistent location when needed.

## Repository files

| File | What it contains and where it comes from |
| --- | --- |
| [`brain_tumor_template.ipynb`](../brain_tumor_template.ipynb) | The executable project, narrative, and saved Colab outputs. The `.ipynb` is stored as JSON containing cells and results. Open it in Colab to read the Python and plots together. |
| [`features.csv`](../features.csv) | The export from cell 17. One labeled image per row, plus 38 measurements and split membership. |
| [`README.md`](../README.md) | Project overview, Colab instructions, pipeline, and headline results. |
| [`docs/report.pdf`](report.pdf) | Eleven pages: original shared methods (1–2), final classification (3), original Dice/stress tests (4), original failures (5), demo/limitations (6), and a plain-language technical guide with worked examples and code navigation (7–11). |
| [`docs/evaluation.md`](evaluation.md) | Editable evaluation report source, including separate original/final results and the technical guide. `scripts/build_evaluation_report.py` preserves pages 1–2 and rebuilds pages 3–11. |
| [`docs/discussion.md`](discussion.md) | 40 review questions and a rehearsal checklist. |
| `docs/methodology.md` | This guide. Use the cell headings to match the explanations to the notebook. |
| [`docs/images/mri-pipeline.png`](images/mri-pipeline.png), [`docs/images/confusion-matrices.png`](images/confusion-matrices.png) | Saved original pipeline figure and final Section 7.2 confusion matrices, respectively. The original Section 6 matrix remains embedded in the notebook. |
| [`.gitignore`](../.gitignore) | Excludes the local runtime output directory, the Colab export copy, and root notebook checkpoints from ordinary Git staging. |
| [`.gitattributes`](../.gitattributes) | Declares `docs/report.pdf` binary so Git preserves the bytes and avoids a text diff. |

The separate requirements and task-division PDF in the workspace is the course plan. The project report in `docs/` documents the completed implementation and the measured results.
