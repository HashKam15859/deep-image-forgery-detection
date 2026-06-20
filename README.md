# Deep Image Forgery Detection using Hybrid RGB-SRM Features

## Overview

This project presents a deep learning framework for image forgery detection that combines RGB image information with Spatial Rich Model (SRM) residual features. The system is designed to identify manipulated images by learning both semantic content and subtle forensic artifacts introduced during image editing.

The framework employs patch-based learning, a modified ResNet18 architecture, and a Top-K aggregation strategy to improve detection of localized manipulations.

## Key Features

* Hybrid RGB + SRM feature representation
* Modified ResNet18 supporting 6-channel input
* Patch-based image analysis (64×64 patches)
* Top-K aggregation for image-level classification
* Dual-model comparison system
* Streamlit-based user interface
* Cross-dataset evaluation using CASIA and IMD2020

## Methodology

1. Input image acquisition
2. Patch extraction
3. SRM residual feature extraction
4. RGB-SRM feature fusion
5. Deep learning inference using modified ResNet18
6. Patch-level prediction
7. Top-K aggregation
8. Final image classification

## Datasets

This project was developed using:

* CASIA
* IMD2020

Datasets are not included in this repository due to size and licensing constraints.

## Results

| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 82.85% |
| Precision | 72.13% |
| Recall    | 99.79% |
| F1 Score  | 83.73% |
| AUC       | 96.74% |

## Project Structure

```text
README.md
requirements.txt
prepare_dataset.py

src/
├── app.py
├── dataset.py
├── evaluate.py
├── inference.py
├── model.py
├── train.py
├── combined_model.pth
└── casia_model.pth
```

## Running the Application

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

## Limitations

* Weakly supervised training
* Dataset bias between CASIA and IMD2020
* Potential false positives due to sensitivity of SRM features
* No pixel-level localization supervision

## Future Improvements

* Manipulation localization using segmentation
* Attention-based aggregation
* Transformer-based architectures
* Improved cross-dataset generalization
* Explainable forensic visualizations

```
```
