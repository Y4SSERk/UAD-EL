# Dataset

This directory contains documentation about the datasets used in UAD-EL.

## Primary Dataset

**PVEL-AD — Photovoltaic Electroluminescence Anomaly Detection Dataset**

Source: https://github.com/binyisu/PVEL-AD

The dataset contains electroluminescence images of photovoltaic cells, including healthy and defective samples.

## Storage

Due to its size, the dataset is stored separately in Google Drive rather than committed to this repository.

Expected Google Drive structure:

```text
UAD-EL-Data/
├── raw/
├── processed/
├── features/
└── splits/
```

## Data Management

- Original downloaded files are preserved.
- Processed images and extracted features are stored separately.
- Dataset partitions and metadata are documented for reproducibility.
- Large datasets and generated artifacts are excluded from Git version control.