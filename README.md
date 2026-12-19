# Brain Tumor Detection in MRI

CCS4505 Digital Image Processing, Project 12. This classroom project uses classical image processing and scikit-learn to classify MRI slices as glioma, meningioma, pituitary tumor, or no tumor.

## Submission files

- [Colab notebook](brain_tumor_template.ipynb) with saved outputs, from preprocessing through the final evaluation.
- [Project report](docs/report.pdf) with the method, test results, figures, feature table, and failure analysis.
- [Feature table](features.csv) with one row per image, its label and split, and 38 computed features.
- [Discussion preparation](docs/discussion.md) with 40 review questions and a demo walkthrough.

## Run in Colab

1. Open [Google Colab](https://colab.research.google.com/), select **File → Upload notebook**, and choose `brain_tumor_template.ipynb`.
2. Select a CPU runtime and **Runtime → Run all**. KaggleHub fetches the classification images. The last section downloads the published Dice reference images and masks.
3. Generated figures, metrics, split lists, caches, and the feature CSV are available in `/content/mri_outputs/`. To reuse an extracted dataset or persist outputs, set `MRI_DATA_DIR` and `MRI_WORK_DIR` before the setup cell.

The saved Colab run used Python 3.13.18, OpenCV 5.1.0, scikit-learn 1.6.1, and scikit-image 0.25.2.

For the live demo, upload an image in the Colab Files panel. After running the training cells, use:

```python
label, confidence, steps = predict("/content/example.jpg")
print(f"{label} ({confidence:.1%})")
show_steps(steps)
```

## Experiment design

- The official Kaggle folders define the train/test split. Perceptual fingerprint screening removes cross-folder copies from training before sampling 500 training and 150 test images per class.
- The pipeline crops and pads each slice, normalizes intensities, erodes a head mask, then uses a high percentile and morphological opening to select a bright candidate. The notebook draws the candidate outline on the original image.
- Random Forest and RBF SVM are compared as two-stage and direct four-class models. The two-stage gate detects tumor, then its subtype classifier distinguishes the three tumor classes. Hyperparameter selection uses five training folds. Held-out evaluation includes the stage and end-to-end confusion matrices, a shortcut baseline, and controlled image perturbations.
- The 30 Dice references are published hand-delineated masks credited below. The team should confirm with the instructor whether published masks meet the submission requirement for team-drawn masks. The Kaggle folder labels lack patient IDs, and the centroid plots use image coordinates across mixed views. Classifier scores, candidate overlap, and shortcut performance are reported separately.

## Saved results

The selected two-stage SVM reached 91.7% accuracy for tumor detection and 74.2% end to end on 600 held-out images. The direct SVM reached 74.7%. A model using image size, crop and global brightness reached 75.3%, indicating that those dataset cues alone carry substantial label information. The report gives the stage-level metrics, low Dice scores, and failure examples.

## Data credits

- Masoud Nickparvar, [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), CC BY 4.0.
- Jun Cheng, [Brain Tumor Dataset](https://doi.org/10.6084/m9.figshare.1512427), CC BY 4.0. The notebook reads the [PNG conversion by Srushrey](https://huggingface.co/datasets/Srushrey/Figshare_Brain_Tumor) for Dice.
