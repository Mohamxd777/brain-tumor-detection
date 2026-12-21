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
