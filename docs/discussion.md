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

29. **What does the gate control?** It sends slices with an estimated tumor probability of at least 0.5 to the subtype model and assigns the rest to no tumor.
30. **What data trains the subtype model?** Only slices whose training label is a tumor subtype.
31. **What does the direct comparison test?** Whether predicting all four labels with one classifier improves the final result on the same held-out data.
32. **Why standardize inside the pipeline?** Each training fold estimates its own feature scales. SVM distances depend on those scales.
33. **How is the model family chosen?** Two-stage balanced accuracy on training-fold predictions selects the demo family. Those predictions reuse the tuned settings, so the held-out score is the better estimate of performance on unseen slices.
34. **What is balanced accuracy?** The mean recall across classes, giving every class equal weight.
35. **Why report both subtype and end-to-end matrices?** The former examines subtype errors among true tumor slices. The latter includes gate misses and false positives.
36. **What does the shortcut baseline see?** Original width and height, crop fraction, and simple global intensity statistics.
37. **Why use permutation importance?** Shuffling a feature in a held-out training fold measures how the fitted model's score responds to disturbing that feature.
38. **What does the robustness test control?** Every perturbation is applied to the same 50 held-out slices using the already fitted models.
39. **What does the displayed score represent?** The fitted score for the chosen gate outcome, multiplied by the conditional subtype probability on a tumor route.
40. **How would we improve generalization evidence?** Evaluate on an independent source with patient-level split information and compare performance across orientations.

## Demo rehearsal

Run all cells in a fresh runtime, upload a grayscale image and a color-encoded slice, and call `predict(path)` followed by `show_steps(steps)`. Practice explaining one gate error, one subtype error, one Dice example, and the shortcut baseline. Confirm the submission date and whether the instructor accepts the published manual masks for Dice.
