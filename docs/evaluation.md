# Final held-out classification

**Experiment boundary.** Pages 1-2 describe the original image-processing and 38-feature pipeline. The final study below uses its cleaned copy, `features_v2.csv`: **1,998 training slices, 31 predictors, and 600 held-out test slices**. The original results, stress tests, and failure gallery are retained on the following pages under their own labels. No models were retrained for this report revision.

## Final study: Section 7.2, cleaned features

Random Forest and RBF SVM were compared using fingerprint-grouped five-fold training cross-validation (`StratifiedGroupKFold`, groups = `fp`). Tuned SVM was selected for the gate, subtype, and direct tasks. The two-stage gate threshold **0.550** was chosen using training-fold predictions; the 0.50 row is a comparison, not a replacement selected after seeing test results.

| Final evaluation | n | Accuracy | Bal. acc | Macro F1 | 95% CI, bal. acc |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage 1: gate, t = 0.550 | 600 | 92.0% | 92.0% | 89.9% | 89.4-94.3% |
| Stage 2: true tumor subtypes | 450 | 75.6% | 75.6% | 75.4% | 71.7-79.3% |
| Two-stage, t = 0.50 comparison | 600 | 76.0% | 76.0% | 75.6% | 72.6-79.3% |
| **Two-stage, t = 0.550 selected** | **600** | **75.3%** | **75.3%** | **74.9%** | **72.0-78.4%** |
| Direct four-class SVM | 600 | 75.8% | 75.8% | 75.5% | 72.4-78.9% |
| Size/crop/brightness diagnostic | 600 | 75.3% | 75.3% | 74.4% | Not estimated |

Stage 2 receives all 450 true tumor slices, independently of the gate. End-to-end evaluation includes gate mistakes on all 600 slices (150 per class). Confidence intervals use 1,000 bootstrap resamples of saved predictions; overlapping intervals alone are not a paired significance test.

![Final Section 7.2 matrices: gate, true-tumor subtypes, and end-to-end at threshold 0.550.](images/confusion-matrices.png)

Figure 4. Final cleaned-feature confusion matrices. Rows are true labels; columns are predictions. The gate correctly routes 414/450 tumors and rejects 138/150 no-tumor slices. The selected cascade gets 452/600 final labels correct.

| Final end-to-end class, t = 0.550 | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| glioma | 76.9% | 62.0% | 68.6% | 150 |
| meningioma | 71.0% | 65.3% | 68.1% | 150 |
| pituitary | 73.7% | 82.0% | 77.6% | 150 |
| notumor | 79.3% | 92.0% | 85.2% | 150 |

The direct SVM gets 455/600 labels correct. The diagnostic baseline matches the selected cascade's 75.3%, so dataset-level cues remain a concern. Final grouped-CV position ablation raises pituitary recall from 70.0% to 75.2% and F1 from 70.4% to 75.8% (overall balanced accuracy 76.6% to 79.3%); these are training-CV results, not held-out improvements.

<!-- pagebreak -->

# Original experiment: classification, Dice and stress tests

**Original run (Section 6).** `features.csv`, 2,000 training slices, 38 features, stratified five-fold tuning, and a 0.50 gate. These are original-model results; Section 7.1 is a separate raw-feature retuning comparison, and Section 7.2 is the final cleaned-feature study.

| Original model: accuracy | Gate, n = 600 | Subtype, n = 450 | Two-stage, n = 600 | Direct, n = 600 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 90.0% | 71.8% | 71.3% | 72.5% |
| RBF SVM | 91.8% | 72.9% | 73.8% | 74.7% |

## Candidate overlap on 30 published manual masks

Dice = 2 x intersection / (candidate area + reference area), computed on the original pixel grid. Ten fixed pairs per tumor class use Jun Cheng's published manual masks via Srushrey's PNG conversion. Each 16-bit image is scaled to 8 bits before processing. These are not team-drawn annotations; instructor acceptance of that substitution is still unconfirmed.

| Tumor type | Masks | Mean Dice | Median | Range |
| --- | ---: | ---: | ---: | --- |
| glioma | 10 | 0.000 | 0.000 | 0.000-0.005 |
| meningioma | 10 | 0.334 | 0.366 | 0.000-0.827 |
| pituitary | 10 | 0.135 | 0.000 | 0.000-0.680 |

![Published manual reference in green and generated candidate in yellow.](images/dice-examples.png)

Figure 5. All three examples have zero overlap; these are not class averages. The glioma mean rounds to 0.000, with maximum 0.005. Shared source material with the classification release prevents an independent-generalization claim.

## Same 50 held-out slices, original two-stage SVM

Each condition starts from the original slice and reruns the full image pipeline. The fitted models are reused; perturbations are not stacked. The subset has slightly unequal class counts.

| Input condition | n | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Original | 50 | 78.0% | 78.5% |
| Gaussian noise, sigma = 12 | 50 | 66.0% | 67.0% |
| 30% dimmer | 50 | 62.0% | 62.8% |
| 30% brighter | 50 | 64.0% | 63.6% |
| Gaussian blur, 5 x 5 | 50 | 72.0% | 71.7% |
| Rotate -10 degrees | 50 | 66.0% | 65.6% |
| Rotate +10 degrees | 50 | 56.0% | 56.3% |

The largest accuracy drop is 22 percentage points under +10-degree rotation. These small synthetic checks do not establish robustness across scanners or hospitals, and were not rerun on the final 31-feature models.

<!-- pagebreak -->

# Original experiment: failure gallery

The ten highest-score incorrect predictions from the original 38-feature two-stage SVM contain **nine gate false negatives and one subtype error**. They are selected examples, not the distribution of every test error. The most confident error is meningioma predicted as pituitary, with a model score of 99.6%.

![Ten original-model failures with generated candidate outlines.](images/failure-gallery.png)

Figure 6. Read left to right, top row then bottom row. Captions show true label, prediction, candidate location, and rounded model score. Image IDs below refer to the Kaggle Testing folders; G = glioma, M = meningioma, P = pituitary, N = no tumor.

| Image ID | True > predicted | Score | Observed candidate / discussion point |
| --- | --- | ---: | --- |
| Te-me_169 | M > P | 99.6% | Subtype error; edge candidate, 1.4% of brain. A bright edge region does not establish subtype. |
| Te-gl_103 | G > N | 98.5% | Gate miss; base candidate, 0.8%. Inspect whether a small basal patch diverts measurements from the visible lesion. |
| Te-gl_15 | G > N | 95.9% | Gate miss; edge candidate, 2.4%. The outline captures a compact bright patch rather than the whole visible mass. |
| Te-gl_170 | G > N | 95.8% | Gate miss; base candidate, 0.5%. The selected low patch is small relative to the visible abnormal region. |
| Te-me_288 | M > N | 95.5% | Gate miss; base candidate, 0.7%. Inspect the selected basal tissue against the visible upper lesion. |
| Te-me_86 | M > N | 94.8% | Gate miss; base candidate, 0.4%, brain/head ratio 0.32. Inspect both mask coverage and candidate placement. |
| Te-me_19 | M > N | 94.4% | Gate miss; base candidate, 2.6%. The bright lower region can dominate the selected component. |
| Te-me_274 | M > N | 94.4% | Gate miss despite an edge candidate covering 2.9% and ring contrast +0.47. Bright contrast alone is insufficient. |
| Te-pi_259 | P > N | 94.3% | Gate miss despite a center candidate, 0.7%, with ring contrast +0.53. Inspect the full feature vector. |
| Te-me_234 | M > N | 94.0% | Gate miss; base candidate, 2.6%, ring contrast +0.39. Compare selected tissue with the upper abnormal region. |

The failed stage and measurements are recorded outputs. The visual interpretations are inspection hypotheses, not proven causes or reference-mask measurements. Correct classification and correct localization are separate questions; no manual contour is supplied for these ten gallery slices.

<!-- pagebreak -->

# Live demo, limitations and future work

## Show the original-model demo honestly

The notebook's `predict()` and MRI Slice Lab use the original 38-feature models, 2,000 training slices, and a 0.50 gate. Running Section 7.2 does not upgrade `predict()` to the final 31-feature models or its selected 0.550 threshold.

Run the notebook through fitting the original models, upload a public or anonymized image, and use its path:

```python
label, score, steps = predict("/content/example.jpg")
print(f"{label} (model score {score:.1%})")
show_steps(steps)
```

1. Show the final study table first, identifying its 0.550 threshold and 31 features.
2. Switch to the original-model demo, select a held-out slice, and show its original image, masks, candidate outline, label, and model score.
3. Apply one perturbation, starting from the original image. Compare the changed outline and prediction; a single slice does not reproduce the 50-slice aggregate.
4. Explain one gate miss and the subtype error from the saved gallery. The browser's three tricky-case presets are different examples.

On the no-tumor route, score = 1 - P(tumor); on a tumor route, score = P(tumor) x P(subtype | tumor). It is a fitted route score, not a calibrated probability that the end-to-end label is correct. Rehearse grayscale, color, unfamiliar sizes, and invalid inputs in a fresh runtime before presenting; this document revision does not claim those rehearsals were performed.

## Limitations

- Patient IDs are absent. Fingerprint screening and grouped CV do not establish a patient-independent split.
- The size/crop/brightness diagnostic reaches 75.3%, matching the selected final cascade. Dataset shortcuts may account for part of the performance.
- Candidate overlap is weak, and position measurements mix axial, coronal, and sagittal views. A bright outline is not a confirmed tumor boundary.
- Thirty reference pairs and 50 perturbed slices are small checks. The published reference masks share source material with the classification release and do not establish external classifier generalization.
- Cleaning medians are fitted on the training split before downstream CV. Scaling is fitted within folds, but a fully fold-isolated imputation and nested model-selection study would strengthen the CV evidence. No test medians are used.
- Bootstrap intervals describe uncertainty for fixed saved predictions. Their overlap does not establish equivalence between classifiers.
- The masks are credited published annotations, not team drawings. Whether they satisfy the course plan remains unresolved. This is an educational project, not a clinical diagnostic system.

## Future work

Evaluate an independent patient-identified dataset and report results by orientation and acquisition source. Improve classical candidate selection and assess it on more annotated slices. Repeat stress tests and regenerate a failure gallery using the final cleaned models, then verify a matching browser export. Fit score calibration using training/validation data and reserve test data for final evaluation.

## Evidence and sources

All metrics and figures are saved notebook outputs (original Section 6; final Section 7.2). No new experiment is claimed. The 75.3% diagnostic is the original shortcut baseline on the same held-out split.

Data: [Nickparvar Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Manual annotations: [Jun Cheng, Figshare](https://doi.org/10.6084/m9.figshare.1512427), via [Srushrey PNG conversion](https://huggingface.co/datasets/Srushrey/Figshare_Brain_Tumor). See the original releases for licensing and attribution.

<!-- pagebreak -->

# Technical guide 1: understand the decisions

This appendix explains the concepts behind Ezzat's results before tracing the website and code. The small invented examples are teaching examples; the measured project results remain in the labeled tables on pages 3-5.

## One image, two possible decisions

Stage 1 decides **tumor or no tumor**. If it predicts tumor, Stage 2 decides **glioma, meningioma, or pituitary**. An image rejected by the gate never reaches Stage 2. The complete process is called the two-stage system or cascade.

For a test image whose known label is glioma: predicting no tumor is a gate mistake; predicting tumor and then pituitary is a subtype mistake; predicting tumor and then glioma is a correct final answer. A no-tumor image needs only a correct gate rejection.

## Features, models and SVM

A feature is a measured number, such as candidate area, mean brightness, texture, symmetry, or position. A feature vector is the ordered row of these numbers for one image. The classical classifiers receive these measurements rather than raw image pixels. A fitted scaler transforms them using training statistics.

A model is a fitted decision rule. SVM means Support Vector Machine: it learns boundaries between labeled examples in feature space. The RBF kernel allows nonlinear boundaries. Random Forest combines decisions from multiple trees. The final study selects separately fitted SVMs for three tasks; using the same learning method does not make them the same fitted model.

| Website row | Fitted decision rule used |
| --- | --- |
| Stage 1: tumor gate | Model A: tumor versus no tumor |
| Stage 2: tumor subtypes | Model B: glioma versus meningioma versus pituitary |
| Two-stage, t = 0.50 | Models A and B together; gate cutoff 50% |
| Two-stage, t = 0.550 | The same A and B; gate cutoff 55% |
| Direct four-class SVM | Model C: glioma, meningioma, pituitary, or no tumor |
| Size/crop/brightness baseline | A separate Random Forest fitted on simple image properties |

The direct model **includes no tumor among its possible answers**. It chooses one of four labels in one decision, rather than first making a separate binary decision. Comparing it with the cascade tests whether splitting the task helps.

## A threshold changes routing, not the fitted models

The gate estimates `P(tumor | features)`. It sends the slice to the subtype model when that estimate is at least threshold `t`. For an illustrative estimate of 53%, a 50% threshold passes the image and a 55% threshold rejects it. Only the cutoff changes between the two reported cascade comparisons; the fitted gate and subtype models are reused.

Raising the threshold makes passing harder. This can reduce false tumor alarms but increase missed tumors. Lowering it allows more images through. A threshold selected using training CV stays selected even if another threshold happens to score higher on the held-out test.

<!-- pagebreak -->

# Technical guide 2: training, testing and table rows

## Practice, validation and the held-out exam

Training images are the practice material: the model receives features and known labels while fitting. Held-out test images are kept out of fitting. For a test image, the program predicts without receiving its correct label as an input; evaluation then compares its prediction with that stored label.

Five-fold cross-validation divides training rows into five groups. Each turn fits on four groups and validates on the remaining group. Every group takes a turn. Tuning compares model settings using these training-validation results. The final fitted models are then evaluated on the reserved test set. The different configurations in the table share that test set; the report does not claim that only one configuration was tested.

Fingerprint-grouped CV keeps rows with the same perceptual image fingerprint in one fold. It helps control repeated-image overlap between fitting and validation rows. A fingerprint summarizes image appearance; it does not identify a patient or guarantee that all related slices are grouped together.

## Original, intermediate and final experiments

The original Section 6 run uses 38 features, 2,000 training slices and gate 0.50. Section 7.1 separately retunes the raw-feature models. The final Section 7.2 run uses the cleaned `features_v2.csv`, 31 predictors, 1,998 training slices, fingerprint-grouped CV, and the selected gate 0.550. The final table and plots describe this last run. The live demo, saved stress scores, and selected failure gallery still describe the original models.

## Read every row of the final website table

The website abbreviation `n` means the number of evaluated slices. The following percentages refer to its balanced-accuracy column. The full accuracy, Macro F1 and confidence-interval values remain on page 3.

| Row | What is tested and how to read it |
| --- | --- |
| Stage 1: 92.0% | All 600 test images. The gate decides tumor/no tumor; it does not name the subtype. |
| Stage 2: 75.6% | All 450 images whose true labels are tumors. The gate is bypassed to evaluate subtype performance independently. |
| Two-stage, t = 0.50: 76.0% | All 600 images through the full cascade with the default cutoff. Both gate and subtype mistakes affect the final labels. |
| Two-stage, t = 0.550: 75.3% | The same fitted models and test images, with the cutoff selected on training-fold predictions. This is the selected cascade result. |
| Direct four-class: 75.8% | One classifier chooses among all four labels, including no tumor, on all 600 images. |
| Simple baseline: 75.3% | The original diagnostic uses dimensions, crop fraction and global intensity properties on the same held-out split. It is not another 31-feature model. |

The baseline helps reveal dataset shortcuts. If image size and brightness predict labels well, acquisition or formatting differences may carry class information. A strong baseline is evidence to investigate; it does not prove that a particular feature caused any individual prediction.

The position-and-pituitary paragraph is an ablation comparison: fit with position features, then without them, and compare training-CV performance. Its recall/F1 changes belong to the direct classifier's CV study, not the held-out cascade result. Position is measured in image coordinates across mixed MRI views.

<!-- pagebreak -->

# Technical guide 3: metrics and uncertainty

## Accuracy and balanced accuracy

Accuracy is the fraction of correct answers. In an invented test of ten images, eight correct answers give 80% accuracy. Now suppose eight images contain tumors and two do not, and a program always predicts tumor. Its accuracy is still 80%, although it misses every no-tumor case.

Balanced accuracy averages the correct-detection rate within each actual class, giving each class equal weight. In that example, tumor recall is 100% and no-tumor recall is 0%, so balanced accuracy is 50%. The binary gate averages two class recalls; the final four-class task averages four.

## Precision, recall, F1 and Macro F1

For the tumor class: a true positive (TP) is a correctly detected tumor; a false negative (FN) is a tumor called no tumor; a false positive (FP) is a no-tumor image called tumor. A true negative (TN) is a correctly rejected no-tumor image. When evaluating another class, treat that class as positive and all others as negative.

- **Recall = TP / (TP + FN):** how many actual members of the class were found.
- **Precision = TP / (TP + FP):** how many predictions for the class were correct.
- **F1 = 2 x precision x recall / (precision + recall):** combines both; a low value for either lowers the combined score.
- **Macro F1:** calculate F1 separately for each class, then average equally. It is a combined score, not a fraction of all predictions that were correct.

## Work through the actual final gate matrix

Rows are actual labels; columns are predictions. Diagonal cells are correct. These counts are the final Section 7.2 gate at threshold 0.550.

| Actual class | Predicted no tumor | Predicted tumor |
| --- | ---: | ---: |
| No tumor | 138 | 12 |
| Tumor | 36 | 414 |

Tumor recall is 414/450 = 92%; no-tumor recall is 138/150 = 92%. Their average gives 92% balanced accuracy. Accuracy also equals (138 + 414)/600 = 92% here; that equality is specific to these counts.

Tumor precision is 414/426, about 97.2%. No-tumor precision is 138/174, about 79.3%, because 36 missed tumors appear among the no-tumor predictions. The class F1 scores are about 94.5% and 85.2%; averaging the unrounded scores gives **89.9% Macro F1**. This explains why the two columns differ in the first row.

## What the 95% confidence interval describes

The interval is for balanced accuracy. The notebook's `boot_ci()` repeatedly resamples saved true-label/prediction pairs with replacement, recalculates balanced accuracy, and takes the 2.5th and 97.5th percentiles across 1,000 resamples. Models are not retrained during this bootstrap.

For the gate, the estimate is 92.0% and the interval is 89.4-94.3%. Under the method's assumptions, about 95% of intervals constructed this way across repeated studies would cover the underlying performance. It describes sampling uncertainty in the metric, not confidence in one image's label. Overlapping intervals alone do not prove equivalence, and this bootstrap does not capture every source of model-training or patient-dependence uncertainty.

<!-- pagebreak -->

# Technical guide 4: masks, stress tests and failures

## Classification and localization are different outputs

Classification assigns a label to an image. Localization selects pixels in the candidate mask. The model can classify an image correctly while the outlined bright region misses the manual tumor contour. Whole-brain and other feature groups can carry class information even when the local candidate is weak.

Dice = 2 x overlap / (candidate area + reference area). As an invented example, a 40-pixel candidate overlapping 20 pixels of a 60-pixel reference gives 2 x 20 / (40 + 60) = 0.40. A Dice score of zero means no foreground overlap; one means identical foreground regions. The implementation requires a nonempty reference.

Both masks must share the same coordinate grid. `to_original()` removes the processed mask's padding, reverses the resize with nearest-neighbor interpolation, and places it back into the saved crop box. The reference mask stays in its original coordinates. Comparing a cropped/resized candidate directly with the original reference would be invalid.

The project's 30 fixed manual-reference pairs test the image-processing rule. They do not test the classifier's tumor/no-tumor decisions. Published annotation sources, shared source data and the unresolved team-drawn-mask requirement must remain explicit.

## How the original-model stress test works

Each transformed image runs through preprocessing, masks, feature extraction, and the same fitted classifier again. Its original class label remains the evaluation reference. The same 50 source slices are reused across conditions, with seeded randomness for reproducibility. Each condition starts from the original image; transformations are not stacked and models are not refitted.

| Perturbation | Why it can change the measurements |
| --- | --- |
| Gaussian noise | Random intensity changes can alter thresholding, texture, and the selected bright region. |
| Brightening or dimming | Clipping, quantization, cropping, and head-mask thresholds can change. Later normalization does not guarantee invariance of the whole pipeline. |
| Gaussian blur | Smoothing changes boundaries, texture and small bright structures. |
| Rotation in either direction | Geometry, interpolation, borders, centroid position and symmetry measurements can change. |

The original subset's accuracy falls from 78% to 56% at +10-degree rotation, a 22-percentage-point drop. This is a small synthetic sensitivity check, not evidence of robustness across scanners or clinical settings. It was not rerun with the final cleaned models. Trying one browser slice illustrates the transformation; it does not reproduce the aggregate experiment or necessarily the batch test's exact noise realization.

## Explain a failure without inventing a cause

The gallery selects wrong final labels, sorts them by descending model score, and displays the top ten. Nine selected cases are gate false negatives; one is subtype confusion. This is not a claim that nine-tenths of all test mistakes are gate misses.

Record the failed decision first. Then inspect the candidate's location, relative area, contrast, and brain-mask coverage. Finally, describe a possible explanation as a hypothesis. A bright basal patch away from a visible lesion is useful evidence to discuss, but those measurements alone do not prove why the multidimensional classifier chose its label. The Dice reference cases are separate images and must not be treated as manual contours for the gallery.

<!-- pagebreak -->

# Technical guide 5: website, demo and code map

## Walk through the local website

Start at Study results: identify the final cleaned-feature table, read the selected threshold, then open the final per-class report. In each confusion matrix, read an actual-label row across to see its predicted labels. The subtype panel isolates true tumors; the end-to-end panel includes gate mistakes. Open the separate original-classification comparison before moving to original-model stress scores and the failure gallery.

In Slice lab, select a held-out sample or upload a public/anonymized image. Keep the default settings for the first run. Show the original image, crop, resize/denoise, normalization, head mask, brain mask, candidate, mapped outline, and output. The candidate outline and final class label are separate outputs. The model-comparison panel shows each family's two-stage and direct predictions; its feature drawer exposes the measurements.

Change one perturbation or normalization method at a time. The models remain fitted to their original training setup; changing image processing does not retrain them. Comparing two methods on one slice is a demonstration, not a replacement for the held-out or aggregate robustness evaluations. The original/outline slider, histogram, zoom and pixel probe help inspect how processing changes the image.

## The returned score is tied to the selected route

On a no-tumor route, score = 1 - P(tumor). On a tumor route, score = P(tumor) x P(selected subtype | tumor). A high score can accompany a wrong answer. It has not been calibrated as an end-to-end probability of correctness. This is separate from the confidence interval around a test metric.

## Find these functions when reading the code

Use notebook headings and function names rather than absolute cell indices. The table is a navigation guide; the runtime and trained models are unchanged by this report update.

| Location | Functions or variables to find | Responsibility |
| --- | --- | --- |
| Notebook, original pipeline | `process_image()`, `extract_features()`, `to_original()` | Images, masks, measurements and original-coordinate outline |
| Notebook, original models | `cascade_predict()`, `final_gate`, `final_subtype`, `FEATURES` | Original 38-feature routing at 0.50 |
| Notebook, original demo | `predict(path)`, `show_steps(steps)` | Return label/score/intermediates, then display the steps |
| Notebook, Section 7.2 | `gate_final`, `subtype_final`, `direct_final`, `FEATS`, `predict_labels()` | Separate final 31-feature models and threshold comparison |
| Notebook, Section 7.2 | `boot_ci()`, `classification_report`, `ConfusionMatrixDisplay` | Metric uncertainty, per-class results and matrices |
| `site/worker.js` | Message handler calling `analyze()` | Run Python processing in a browser worker |
| `site/browser_runtime.py` | `analyze()`, `apply_perturbation()`, `score_models()` | Process one image, score the original browser models, and return display data |
| `site/app.js` | `runPipeline()`, `renderOutput()` | Connect controls to the worker and display labels, scores and features |

In the final notebook, the standalone subtype row calls `subtype_final.predict()`, while cascade routing selects the largest `predict_proba()` output. Read the saved outputs for each path; do not reconstruct end-to-end performance by multiplying the two standalone stage percentages. The test populations and decision paths differ.

The main report's live-demo snippet and limitations remain on page 6. The browser does not automatically switch to Section 7.2's final models when those notebook cells are executed. A matching cleaned-model browser export, final-model stress study and final-model failure gallery remain future work.
