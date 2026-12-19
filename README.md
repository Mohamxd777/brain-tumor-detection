<div align="center">

<h1>Brain Tumor Detection in MRI</h1>
<p><strong>Classical image processing and two-stage classification of brain MRI slices</strong></p>
<p>CCS4505 Digital Image Processing · Project 12</p>

</div>

[Run in Colab](#run-in-colab) · [How it works](#how-it-works) · [Results](#held-out-results) · [Project files](#project-files) · [Code walkthrough](docs/methodology.md)

![One MRI slice at eight stages, from the original and cropped image to the yellow candidate outline on the original slice](docs/images/mri-pipeline.png)

*An actual output from the notebook. The yellow outline marks the bright region selected by the image-processing rule.*

## Overview

The notebook takes one MRI slice, estimates a brain mask, and measures a bright candidate region. A binary classifier first decides whether to send the slice to a tumor subtype classifier. The four final labels are **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**.

The saved experiment uses **2,000 training slices**, **600 held-out slices**, and **38 hand-engineered features**. It compares a two-stage Random Forest and RBF SVM against direct four-class models and a baseline built from image size, crop, and brightness. This is a course experiment on image slices.

## Run in Colab

1. Download [`brain_tumor_template.ipynb`](brain_tumor_template.ipynb) from this branch. On GitHub, open the notebook and use **Download raw file**.
2. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select the downloaded file.
3. Choose a **CPU** runtime and **Runtime → Run all**. The first run needs internet access for the Kaggle images and the published reference masks.
4. Open `/content/mri_outputs/` in the Files panel for the generated CSVs, figures, and cached arrays. Download any files you want to keep before closing the runtime.

The saved run used Python 3.13.18, OpenCV 5.1.0, scikit-learn 1.6.1, and scikit-image 0.25.2. The dataset and output paths can be set with `MRI_DATA_DIR` and `MRI_WORK_DIR`. [Runtime paths and generated files](docs/methodology.md#runtime-files)

### Try one slice

After the models have fitted, upload a grayscale or color image in Colab's Files panel and run this in a new cell. Use the path shown next to your uploaded file.

```python
label, score, steps = predict("/content/example.jpg")
print(f"{label} (model score {score:.1%})")
show_steps(steps)
```

`label` is the predicted class. `score` comes from the fitted models' chosen route. `steps` contains the images, masks, and geometry used to draw the panels above. [Demo input, output, and score calculation](docs/methodology.md#cell-18--single-image-demo)

## How it works

```mermaid
flowchart LR
    A["MRI slice"] --> B["Crop, resize, denoise, normalize"]
    B --> C["Brain mask and bright candidate"]
    C --> D["38 measured features"]
    D --> E{"Tumor probability ≥ 0.50?"}
    E -->|Yes| F["Subtype model"]
    E -->|No| G["No tumor"]
    F --> H["Glioma · Meningioma · Pituitary"]
    C --> I["Candidate outline on the original slice"]
```

| Step | What the notebook does |
| --- | --- |
| Dataset | Screens for matching perceptual fingerprints, preserves the original Kaggle train/test folders, and samples 500 training and 150 test slices per class. |
| Preprocessing | Crops black margins, preserves aspect ratio in a 256 × 256 canvas, applies a median filter, and stretches the nonzero intensity range. |
| Candidate selection | Estimates the head and brain masks, applies a 95th-percentile threshold inside the brain, and keeps the largest surviving bright region after opening. |
| Features | Measures shape, brightness, texture, position, and left–right intensity differences. |
| Models | Fits a binary gate, a tumor-only subtype model, and a direct four-class model for each model family. |
| Evaluation | Uses held-out confusion matrices, a shortcut baseline, synthetic perturbations, and a separate Dice experiment against published contours. |

[Read the methodology, code snippets, formulas, and feature dictionary](docs/methodology.md)

## Held-out results

| Model | Tumor detection, 600 slices | Subtype only, 450 tumor slices | Two-stage, 4 classes | Direct, 4 classes |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 90.0% | 71.8% | 71.3% | 72.5% |
| RBF SVM | 91.8% | 72.9% | 73.8% | 74.7% |
| Size, crop, and brightness baseline | — | — | — | 75.3% |

Cells show accuracy. The subtype-only test gives that model all 450 true tumor slices. The two-stage result includes errors from the binary gate on all 600 slices. The shortcut baseline scored highest on this test, so image appearance and dimensions carry substantial class information. Candidate localization was weak on the 30 published reference masks, with mean Dice of about **0.0005** for glioma, **0.334** for meningioma, and **0.135** for pituitary.

[Read the five-page report](docs/report.pdf) · [See the confusion matrices and how to interpret them](docs/methodology.md#cell-17--held-out-results)

## Project files

| File | What to use it for |
| --- | --- |
| [`brain_tumor_template.ipynb`](brain_tumor_template.ipynb) | Run the full pipeline, inspect saved figures, or classify one uploaded slice. |
| [`features.csv`](features.csv) | Inspect the 2,600 labeled feature rows and their split membership. |
| [`docs/methodology.md`](docs/methodology.md) | Follow all 22 code cells and see where every feature and metric comes from. |
| [`docs/report.pdf`](docs/report.pdf) | Read the submission report with experiment design, results, limitations, and error examples. |
| [`docs/discussion.md`](docs/discussion.md) | Rehearse the demo and review 40 oral-discussion questions. |

## Data and limitations

- The classification data is Masoud Nickparvar's Brain Tumor MRI Dataset on Kaggle, CC BY 4.0. Folder labels provide slice classes. Patient identifiers are absent from the folder labels, so the split is verified at the fingerprint level. [Classification dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- The Dice experiment uses published hand-delineated masks from Jun Cheng's collection, via Srushrey's PNG conversion. The notebook fixes the 30 reference IDs. The course plan asks for team-drawn masks, so confirm whether these references satisfy that requirement. [Original dataset](https://doi.org/10.6084/m9.figshare.1512427), [PNG conversion](https://huggingface.co/datasets/Srushrey/Figshare_Brain_Tumor)
