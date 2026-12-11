# Brain Tumor Detection in MRI

**Status:** Planning stage; implementation has not started.

## Overview

Brain tumor detection and classification from MRI slices using image processing and classical machine learning. The project distinguishes tumor from no tumor and classifies slices as **glioma**, **meningioma**, **pituitary tumor**, or **no tumor**.

## Dataset

The [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) contains **7,023 MRI images across four classes**. Image dimensions vary, so black margins are cropped and images are resized before feature extraction. Dataset files are not included in this repository.

## Image processing pipeline

1. **Preprocessing:** find the bounding box of the head, crop black margins, resize to a consistent resolution, and normalize intensity using contrast stretching or histogram equalization.
2. **Skull removal:** threshold the head and strongly erode the head mask to retain an approximate brain region.
3. **Tumor candidate segmentation:** select bright pixels inside the brain using a high intensity percentile, apply morphological opening, and retain the largest connected component. Inspect compactness and handle images where no candidate remains.
4. **Location analysis:** record whether the candidate lies near the center, near the base, or at the edge of the brain.

The segmented region is a heuristic candidate, not a confirmed tumor. Intermediate masks should be inspected because bright normal structures and erosion can affect the result.

## Features

- Candidate area, including area relative to the brain mask.
- Solidity and eccentricity.
- Mean and maximum intensity inside the candidate.
- Candidate centroid relative to the brain bounding box.
- Texture within the candidate using gray-level co-occurrence matrices (GLCM) and local binary patterns (LBP).
- Left/right brain symmetry difference.

Images with no segmented candidate will use consistent feature values and a missing-candidate indicator.

## Machine learning

**Random Forest** and **Support Vector Machine (SVM)** models will be compared on two tasks:

1. **Binary classification:** tumor versus no tumor.
2. **Four-class classification:** glioma, meningioma, pituitary tumor, or no tumor.

Preprocessing and feature scaling will be fitted on training data only. Models will be tuned using validation data and evaluated on held-out test data. Where patient identifiers are available, images from the same patient will stay in one split to reduce leakage.

Evaluation will include accuracy, per-class precision, recall, F1-score, and confusion matrices, using the same splits for both models.

## Visualization and position analysis

- Overlay the candidate tumor outline in color on the original MRI slice by mapping the processed mask back to the original coordinates.
- Visualize candidate positions by class to examine how position helps distinguish pituitary tumors near the base of the brain from other classes.
- Compare model performance with and without position features to measure their contribution. Image orientation and slice plane will be considered when interpreting location.

## Planned deliverables

- An image-processing pipeline with intermediate visualizations.
- A feature extraction pipeline.
- Binary and four-class Random Forest and SVM experiments.
- Evaluation results and confusion matrices.
- Colored tumor-candidate overlays and a position-feature analysis.

This is an educational image-classification project, not a clinical diagnostic system.
