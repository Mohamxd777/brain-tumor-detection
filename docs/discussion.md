# Discussion preparation

Open the notebook and the report during rehearsal. Each teammate should be able to trace an image from the original pixel values to the final label and explain one failure from the gallery.

## Data and preprocessing

1. **What is the unit of prediction?** One two-dimensional MRI slice.
2. **What are the output classes?** Glioma, meningioma, pituitary tumor, and no tumor.
3. **How are splits assigned?** The Kaggle Training and Testing folders define the split. We sample within each class using seed 42.
4. **How are perceptual duplicates detected?** An 8-by-9 thumbnail encodes the direction of each horizontal intensity difference. Matching fingerprints trigger duplicate screening.
5. **Can distinct slices have the same fingerprint?** Yes. Screening may remove distinct slices, and resized or modified copies can also evade the check.
6. **Can the same patient appear across splits?** The Kaggle paths lack patient identifiers, so the fingerprint check alone leaves this possibility open.
7. **Why crop and pad?** Cropping removes black margins. Padding gives the cropped slice fixed dimensions while keeping its aspect ratio.
8. **Why use a median filter and percentile stretch?** The median filter reduces isolated intensity spikes. Stretching expands the useful range while leaving black padding at zero.

## Brain mask and candidate

9. **What does Otsu thresholding optimize?** It selects an intensity threshold that maximizes between-class variance in a two-group histogram.
10. **Why fill holes in the head mask?** A dark patch inside the head should stay inside the estimated head region.
11. **Why does erosion use an image-dependent radius?** The square root of head area gives a rough length scale for the structuring element.
12. **When does the fallback run?** It tries fixed thresholds when the initial brain-to-head ratio falls outside the configured interval.
13. **Why threshold within the brain mask?** It limits the search to the eroded head interior.
14. **What does opening do to the bright candidate?** Erosion removes narrow or isolated structures, and dilation restores surviving regions approximately.
15. **Why keep the largest component?** It supplies one reproducible candidate for feature measurement. The choice may select normal bright tissue.
16. **How does the contour return to original coordinates?** The notebook removes padding, reverses the resize with nearest-neighbor interpolation, and places the mask in the saved crop box.
17. **How are location labels determined?** Normalized y determines the lower-box label. Average mask-boundary distance helps identify an edge candidate.
18. **How is candidate overlap measured?** Dice is twice the intersection area divided by the sum of the predicted and reference areas.

## Feature extraction

19. **What happens with an empty candidate?** Candidate features are zero and the `has_cand` feature records the empty region.
20. **Why divide candidate area by brain area?** It expresses candidate size relative to the estimated brain in the slice.
21. **What is solidity?** Candidate area divided by the area of its convex hull.
22. **What does eccentricity measure?** The elongation of the ellipse with the same second moments as the region.
23. **How is ring contrast measured?** We subtract the surrounding ring's mean intensity from the candidate's mean.
24. **How does GLCM encode texture?** It counts neighboring gray-level pairs at a chosen distance and direction.
25. **How does LBP encode texture?** It compares neighboring pixels with the center pixel and summarizes the resulting local patterns.
26. **How is left-right symmetry approximated?** The gray values within the brain box are mirrored and compared where both masks overlap.
27. **Why include whole-brain statistics?** Global intensity features give the model context when a local candidate is weak or missing.
28. **What does the position ablation measure?** The change in balanced accuracy when centroid and related distance features are excluded.

## Models and evaluation

29. **What does the gate control?** It routes slices to the subtype model. The original demo uses 0.50; the final Section 7.2 study uses 0.550 selected on training-fold predictions. Slices below the relevant threshold are labeled no tumor.
30. **What data trains the subtype model?** Only slices whose training label is a tumor subtype.
31. **What does the direct comparison test?** Whether predicting all four labels with one classifier improves the final result on the same held-out data.
32. **Why standardize inside the pipeline?** Each training fold estimates its own feature scales. SVM distances depend on those scales.
33. **How is the model family chosen?** The original demo selects its family using two-stage balanced accuracy on training-fold predictions. Section 7.2 separately compares tuned models for each task and selects SVM for all three. Reusing tuned settings can make CV estimates optimistic; keep the held-out scores separate.
34. **What is balanced accuracy?** The mean recall across classes, giving every class equal weight.
35. **Why report both subtype and end-to-end matrices?** The former examines subtype errors among true tumor slices. The latter includes gate misses and false positives.
36. **What does the shortcut baseline see?** Original width and height, crop fraction, and simple global intensity statistics.
37. **Why use permutation importance?** Shuffling a feature in a held-out training fold measures how the fitted model's score responds to disturbing that feature.
38. **What does the robustness test control?** Every perturbation starts from the same 50 held-out slices, using the already fitted original 38-feature two-stage SVM and 0.50 gate. The conditions are not stacked, and these are not stress scores for the final 31-feature model.
39. **What does the displayed score represent?** The fitted score for the chosen gate outcome, multiplied by the conditional subtype probability on a tumor route.
40. **How would we improve generalization evidence?** Evaluate on an independent source with patient-level split information and compare performance across orientations.

## Demo rehearsal

Use [the evaluation notes](evaluation.md) and report pages 3–6 for Ezzat's presentation. Read the plain-language technical guide on pages 7–11 first for model differences, validation, metrics, table interpretation, and the website/code map. The source notebook contains the original Section 6 experiment, a separate raw-feature retuning comparison in Section 7.1, and the final cleaned-feature study in Section 7.2.

1. Present final Section 7.2 first: 1,998 training slices, 31 predictors from `features_v2.csv`, fingerprint-grouped five-fold CV (`StratifiedGroupKFold`, groups = `fp`), and a CV-selected 0.550 gate.
2. State the held-out results: gate 92.0%, true-tumor subtype 75.6%, selected two-stage 75.3%, and direct SVM 75.8%. The 76.0% two-stage score uses the comparison threshold of 0.50.
3. Identify the original-model evidence before presenting the 50-slice stress table, top-10 failure gallery, or `predict()` / MRI Slice Lab demo. Those use 38 features and a 0.50 gate.
4. In a fresh runtime, run through model fitting, upload a public grayscale image and a color-encoded slice, and call `label, score, steps = predict(path)` followed by `show_steps(steps)`. Rehearse unfamiliar sizes and invalid inputs. These are rehearsal tasks, not checks claimed completed by the documentation update.
5. Explain one gate miss, the subtype error, a Dice example, and the 75.3% shortcut diagnostic. Close with limitations and future work. Confirm whether the instructor accepts the published manual masks in place of team drawings.

### Evaluation questions for the presentation

- **Why present 75.3% rather than choose the higher 76.0%?** The 0.550 threshold was selected on training folds. Keep that choice after seeing the test results and label 0.50 as a comparison.
- **Do the demo and the final results use the same models?** No. `predict()` uses original `final_gate` / `final_subtype` with 38 features; Section 7.2 uses `gate_final` / `subtype_final` with 31. The browser bundle also uses 38 features. The final models were not exported into the demo in this revision.
- **Does 9/10 mean 90% of all errors are gate misses?** No. It describes only the ten highest-score original-model errors, not every misclassification.
- **What does the worst subtype error show?** Meningioma slice `Te-me_169.jpg` is predicted as pituitary with a 99.6% model score. A high score does not guarantee the label is correct.
- **What is the largest stress-test change?** Original-model accuracy falls from 78% to 56% under +10-degree rotation, a 22-point drop. The same 50 slices are reused.
- **Were the Dice masks drawn by the team?** No. They are published manual annotations from Jun Cheng's collection via Srushrey's PNG conversion. Course acceptance of the substitution remains unresolved.
- **Can classification be correct when Dice is poor?** Yes. Classification uses whole-brain and candidate features, while Dice tests pixel overlap of the heuristic candidate. They measure different outcomes.
- **What do the confidence intervals establish?** They summarize bootstrap uncertainty for fixed held-out predictions. Overlapping intervals alone are not a paired significance test or proof of equivalence.
- **What validation limitation remains despite grouped CV?** `fp` is not a patient ID. Cleaning medians are fitted before downstream folds, and model selection is not a fully nested validation study. Independent patient-level evaluation would strengthen the evidence.
- **Which improvements are future work?** Better classical candidate selection, a larger reference/stress set, score calibration, external patient-level evaluation, and a verified export of the final cleaned models into the browser.
