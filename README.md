# Project 12: Brain Tumor Detection in MRI

**Difficulty:** 3  
**Status:** Project description only; implementation has not started.

## Goal

Determine whether a brain MRI slice contains a tumor and classify it as **glioma**, **meningioma**, **pituitary tumor**, or **no tumor** using image processing and classical machine learning.


[Download the Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
## Dataset

Use the **Brain Tumor MRI Dataset**, containing **7,023 MRI images across four classes**. Image dimensions vary, so crop the black margins and resize images before extracting features. Dataset files are not included in this repository.

## Required image processing

1. **Preprocess the MRI:** find the bounding box of the head, crop the black margins, resize to a consistent resolution, and normalize intensity using contrast stretching or histogram equalization.
2. **Remove the skull:** threshold the head and strongly erode the head mask to retain an approximate brain region.
3. **Segment a tumor candidate:** select bright pixels inside the brain using a high intensity percentile, apply morphological opening, and retain the largest connected component as the candidate region. Inspect its compactness and handle images where no candidate remains.
4. **Describe its location:** record whether the candidate lies near the center, near the base, or at the edge of the brain.

The segmented region is a heuristic candidate, not a confirmed tumor. Inspect intermediate masks because bright normal structures and erosion can affect the result.

## Features

- Candidate area, including area relative to the brain mask.
- Solidity and eccentricity.
- Mean and maximum intensity inside the candidate.
- Candidate centroid relative to the brain bounding box.
- Texture within the candidate using gray-level co-occurrence matrices (GLCM) and local binary patterns (LBP).
- Left/right brain symmetry difference.

Define consistent feature values and a missing-candidate indicator when segmentation produces no region.

## Machine learning

Compare **Random Forest** and **Support Vector Machine (SVM)** models on two tasks:

1. **Binary classification:** tumor versus no tumor.
2. **Four-class classification:** glioma, meningioma, pituitary tumor, or no tumor.

Fit preprocessing and feature scaling on training data only. Tune models using validation data and report final performance on held-out test data. Where patient identifiers are available, keep images from the same patient in one split to reduce leakage.

Evaluate accuracy, per-class precision, recall, F1-score, and confusion matrices. Compare the models on the same splits.

## Extra work for full marks

- Draw the candidate tumor outline in color on the original MRI slice, mapping the processed mask back to the original coordinates.
- Visualize candidate positions by class and show how position helps distinguish pituitary tumors near the base of the brain from other classes.
- Compare model performance with and without position features to measure their contribution. Account for image orientation and slice plane when interpreting location.

## Planned deliverables

- An image-processing pipeline with intermediate visualizations.
- A feature extraction pipeline.
- Binary and four-class Random Forest and SVM experiments.
- Evaluation results and confusion matrices.
- Colored tumor-candidate overlays and a position-feature analysis.

This is an educational image-classification project, not a clinical diagnostic system.
