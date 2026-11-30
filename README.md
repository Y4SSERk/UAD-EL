# UAD-EL
### Unsupervised Anomaly Detection in Photovoltaic Electroluminescence Images

UAD-EL is a classical computer vision and machine learning project focused on detecting visual anomalies in photovoltaic (PV) solar cells using electroluminescence (EL) imaging.

The project explores an unsupervised anomaly detection approach in which machine learning models learn the visual characteristics of healthy solar cells and identify potentially defective cells based on deviations from learned normal patterns.

Rather than relying on deep learning architectures, UAD-EL investigates traditional computer vision techniques and machine learning algorithms to build a lightweight, interpretable, and computationally efficient detection pipeline.

## Objectives

- Analyze electroluminescence images of photovoltaic cells.
- Apply image preprocessing techniques to improve visual consistency.
- Extract meaningful visual representations using local image descriptors and intensity histograms.
- Learn normal image patterns using healthy samples only.
- Detect anomalous images using One-Class SVM and Isolation Forest.
- Compare feature representations and anomaly detection models through quantitative evaluation.

## Methodology

The project follows four main stages:

1. **Image Preprocessing:** Image inspection, grayscale conversion, and selective enhancement when justified.
2. **Feature Extraction:** SIFT-based Bag of Visual Words and zonal grayscale intensity histograms.
3. **Unsupervised Learning:** Training One-Class SVM and Isolation Forest models using healthy images.
4. **Anomaly Recognition and Evaluation:** Predicting anomalous images, selecting thresholds using validation data, and evaluating performance on an independent test set.

## Technology Stack

- **Language:** Python
- **Computer Vision:** OpenCV
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Development Environment:** Google Colab
- **Version Control:** Git and GitHub

## Dataset

The primary dataset is PVEL-AD, a photovoltaic electroluminescence image dataset containing healthy and defective solar cell samples.

Dataset source: [PVEL-AD](https://github.com/binyisu/PVEL-AD)

The dataset is maintained separately from this repository due to its size and access conditions.

## Project Scope

UAD-EL focuses on image-level anomaly detection using classical computer vision and unsupervised machine learning.

It does not aim to perform pixel-level defect segmentation, real-time inspection, or autonomous solar farm monitoring.

## Expected Outcome

A reproducible experimental pipeline capable of learning healthy photovoltaic cell patterns, assigning anomaly scores to unseen electroluminescence images, and comparing the effectiveness of different classical feature extraction and anomaly detection approaches.

This project serves as the classical computer vision foundation for potential future extensions involving deep learning and broader solar energy intelligence applications.
