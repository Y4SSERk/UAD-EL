# UAD-EL
### Unsupervised Anomaly Detection in Photovoltaic Electroluminescence Images

UAD-EL is a lightweight, CPU-only pipeline that learns what healthy photovoltaic (PV) cells look like in electroluminescence (EL) images and flags cells that deviate from it. It uses classical computer vision (OpenCV, NumPy) and unsupervised models from scikit-learn. No deep learning and no GPU are involved.

## Problem statement

EL imaging shows defects in solar cells (cracks, interrupted fingers, inactive regions) as dark structures. Labelled defect data is expensive to collect, while healthy cells are plentiful. The goal is therefore **image-level unsupervised anomaly detection**:

* train only on healthy cells,
* give every image an anomaly score,
* classify it as *Normal* or *Anomalous* with a threshold calibrated on a validation set,
* measure performance on a separate labelled test set.

The project does **not** localise defects, segment them or classify defect types.

## Dataset

[PVEL-AD](https://github.com/binyisu/PVEL-AD) (EL2021), stored locally under `data/raw/` (not versioned):

```text
data/raw/
├── solar_cell_EL_image/PVELAD/EL2021/
│   ├── othertypes/good/          11,353 images, no annotation   -> healthy
│   ├── othertypes/meterial/       1,540 images, no annotation   -> unlabelled, excluded
│   ├── trainval/JPEGImages/       4,500 images  ┐ every image has >= 1
│   ├── trainval/Annotations/      VOC XML       │ defect box -> defective
│   └── test/JPEGImages/          19,150 images  ┘
└── test_annotation/test_annotation/test/   VOC XML for test/JPEGImages
```

* Square 8-bit JPEGs at 1024 × 1024 or 512 × 512 px, stored with three identical channels (grayscale).
* 12 annotated defect classes, very imbalanced: finger interruption (in 57% of defective images), black core, crack, thick line, short circuit, dislocations, and rare classes (< 20 images each).
* The official `trainval`/`test` split has no healthy images, so a new split is used:

| Split | Healthy | Defective | Used for |
|---|---:|---:|---|
| train | 6,812 | 0 | fitting the detector |
| val | 2,271 | 2,000 | representation, hyperparameters, threshold |
| test | 2,270 | 2,000 | final evaluation only |

Healthy images are split 60/20/20 with a fixed seed; validation and test receive two disjoint random samples of 2,000 defective images. The split is stored in `data/metadata/splits.csv`.

## Methodology

```text
JPEG ──> grayscale 256×256 ──> 7 global intensity stats (raw image)          ┐
                                10 stats × 8×8 zones (normalised image)      ┘ 647 features (cached)
                                        │
             fitted on healthy training images only
                                        ▼
        ZoneDeviation: |z-score| of each zone vs healthy zones at the same position,
        keep max and top-3 mean per statistic  ──> 27 features
                                        ▼
        StandardScaler ──> One-Class SVM (RBF) ──┐
        strip deviation (interrupted fingers) ───┴─ max ──> anomaly score ──> threshold ──> Normal / Anomalous
```

1. **Preprocessing.** Decode as grayscale and resize to 256 px by area averaging, identically for every image. Normalise each image by its 90th-percentile intensity for the zone features, because healthy cell brightness varies with acquisition. No histogram equalisation, which would alter the local contrast of dark regions. Two standard steps were tested and left out: *spatial alignment* is unnecessary because the cells are already aligned (shift below 0.6 px and rotation of at most about 0.25° on 1,000 healthy images, notebook 02), and a *3 × 3 median filter* made the results slightly worse (validation ROC-AUC 0.930 without, 0.922 with; notebook 03).
2. **Features.** *Global:* mean, std and percentiles of raw intensity, which catch globally dark cells. *Zonal:* per 32 × 32 px zone, the mean, std and median brightness, dark-pixel fraction, morphological black-hat (thin dark structures of any shape), a strip filter that keeps only thin, straight, vertical dark strips (interrupted fingers), the darkest-row dip, and gradients.
3. **Zone deviation.** Each zone is compared with healthy zones at the same position, and only the largest deviations are kept. A single defective zone then dominates the descriptor instead of being averaged out.
4. **Detection.** Isolation Forest and One-Class SVM are trained on healthy images only. Scores follow one convention everywhere: higher means more anomalous.
5. **Strip alarm.** An interrupted finger changes only one of the 27 inputs, too little to move the detector. `StripAlarm` therefore lets the strip deviation raise the alarm by itself: score = max(½ × detector score, strip deviation), both in standard deviations from the healthy mean.
6. **Threshold.** Maximise Youden's J (TPR − FPR) on the validation set. F1-optimal and label-free (95th percentile of healthy scores) thresholds are reported for comparison.

## Algorithms evaluated (validation set)

| Representation | Isolation Forest ROC-AUC / PR-AUC | One-Class SVM ROC-AUC / PR-AUC |
|---|---|---|
| 7 global statistics | 0.678 / 0.721 | 0.686 / 0.736 |
| global + 640 zone stats, PCA 95% | 0.809 / 0.825 | 0.819 / 0.837 |
| global + zone deviation (27) | 0.812 / 0.812 | 0.862 / 0.886 |
| **global + zone deviation + strip alarm** | 0.929 / 0.941 | **0.929 / 0.942** |
| dense SIFT Bag of Visual Words* | 0.649 / 0.667 | 0.649 / 0.662 |

\*SIFT-BoVW was evaluated on a 2,000-train / 1,000-validation subset, where zone deviation without the strip alarm scored 0.798 / 0.786 (IF) and 0.853 / 0.869 (OCSVM). SIFT is also more than 10× slower. LBP texture and whole-image black-hat features were tried during development and did not improve results.

After a small hyperparameter search, both detectors reach a validation ROC-AUC of 0.930 (95% interval of the difference: −0.002 to +0.002). The **One-Class SVM (`nu = 0.01`, `gamma = 0.1`)** was selected because its saved model is about 60× smaller (0.13 MB vs 7.9 MB). It keeps 8% of the training images as support vectors. From `gamma = 1` on, more than 85% become support vectors, which means the model memorises the training set, and the ROC-AUC falls to 0.87. `nu` has almost no effect.

## Results (test set)

| ROC-AUC | PR-AUC | Precision | Recall | F1 | False positive rate |
|---:|---:|---:|---:|---:|---:|
| 0.930 | 0.941 | 0.933 | 0.799 | 0.861 | 0.050 |

Confusion matrix: TP 1,598, FP 114, FN 402, TN 2,156 (threshold 1.878). A random scorer would reach ROC-AUC 0.50 and PR-AUC ≈ 0.47.

| Defect class (test) | Images | ROC-AUC vs healthy | Recall |
|---|---:|---:|---:|
| finger | 1,118 | 0.952 | 0.814 |
| black_core | 420 | 0.995 | 0.998 |
| crack | 261 | 0.856 | 0.625 |
| thick_line | 177 | 0.702 | 0.333 |
| short_circuit | 131 | 0.995 | 1.000 |
| horizontal_dislocation | 77 | 0.995 | 1.000 |

**Reading the results.** Large defects (black core, short circuit, dislocations) are almost all detected, at a 5% false alarm rate. Finger interruptions, present in more than half of the defective images, are detected in 81% of cases thanks to the strip alarm. Cracks (62%) and above all thick lines (33%) are missed more often, because pale marks resemble the normal texture of multicrystalline cells.

**How the test set was used.** All settings and the threshold were chosen on the validation set. The strip alarm itself was added after a first version (ROC-AUC 0.701, recall 0.399) had been scored on this test set and had missed most finger interruptions. Validation and test scores agree (ROC-AUC 0.930 on both).

Metrics and figures are written to `results/metrics/` and `results/figures/` when notebooks 03 and 04 run.

## Installation

Python 3.12. With [uv](https://docs.astral.sh/uv/) (recommended, uses `uv.lock`):

```bash
uv sync
```

or with pip:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -e . ipykernel nbconvert pytest
```

Then place the extracted PVEL-AD folders under `data/raw/` as shown above.

## Running the notebooks

Run in order from the `notebooks/` folder (the `uad_el` package in `src/` must be installed, which `uv sync` or `pip install -e .` does):

| Notebook | Content | Run time* |
|---|---|---|
| `01_dataset_exploration.ipynb` | structure, labels, statistics, split, image cache | ~10 min first run, 1 min after |
| `02_preprocessing_and_features.ipynb` | preprocessing, feature design, feature cache | ~1 min |
| `03_anomaly_detection.ipynb` | representation and model comparison, tuning, threshold, model saving | ~4 min |
| `04_evaluation_and_results.ipynb` | test metrics, curves, per-class results, error examples | ~1 min |

\*Measured on a 4-core laptop CPU (i5-8365U, 16 GB RAM). The first run is dominated by reading ~24k XML files and ~15k JPEGs from disk. Results are cached in `data/metadata/`, `data/processed/` (~1 GB) and `data/features/`. After changing `feature_extraction.py`, delete `data/features/` and run notebooks 02–04 again; otherwise the old features are reused.

Saved artifacts: `models/final_model.joblib` is the full fitted pipeline and `models/final_model.json` holds the threshold and selection details.

## Using the trained model

The saved model scores any EL cell image, and you don't need the dataset or the notebooks to use it. From the project root:

```bash
uv run uad-el path/to/cell.jpg                  # one or more images
uv run uad-el path/to/folder --csv scores.csv   # every .jpg in a folder, saved as CSV
```

Output: one row per image with its anomaly `score` (higher = more anomalous) and the `prediction` (*Normal* / *Anomalous*, using the threshold from `models/final_model.json`). Images are read one by one, so large folders do not fill the memory. From Python:

```python
from uad_el.predict import predict
predict(["path/to/cell.jpg"])        # pandas DataFrame: path, score, prediction
```

## Testing

```bash
uv run pytest
```

The tests use synthetic images, so they run without the dataset. One extra test, skipped when the caches under `data/` are missing, checks that the saved model reproduces `results/metrics/test_metrics.json`.

To re-run every notebook headless (needs the dataset):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## Project structure

```text
src/uad_el/
├── data_loader.py         project paths, manifest (labels from folders + VOC XML), train/val/test split
├── preprocessing.py       grayscale 256 px loading, intensity normalisation, median filter, shift measurement, image cache
├── feature_extraction.py  7 global + 8x8x10 zone features, dense SIFT / BoVW (compared in notebook 03), feature cache
├── anomaly_detection.py   ZoneDeviation transformer, Isolation Forest / One-Class SVM pipelines, StripAlarm
├── evaluation.py          threshold rules (Youden, F1), metrics, per-defect-class report
├── visualization.py       image grid, ROC/PR curves, score histogram (used by the notebooks)
└── predict.py             score new images with the saved model; the `uad-el` command
tests/test_pipeline.py     pytest suite (see Testing)
notebooks/                 01-04, the main presentation of the project; run in order
data/metadata/splits.csv   the fixed train/val/test split (versioned; everything else in data/ is not)
models/                    final_model.joblib (fitted pipeline), final_model.json (threshold + selection details)
results/                   figures/ and metrics/ written by notebooks 01-04
pyproject.toml, uv.lock    dependencies and locked versions
```

## Limitations and future work

* **Pale defects are still missed.** Thick lines (33% detected) and pale cracks (62% of all cracks detected) look like the normal texture of healthy cells to these hand-crafted features.
* **Resolution is a confound.** Only 1.5% of healthy training images are 512 px, so the healthy 512 px test cells are flagged more often (12 of 34), while 512 px defective images are mostly easy cases. The effect is small: on 1024 px test images only, ROC-AUC is 0.925.
* **Evaluation set composition.** The test set is ≈47% defective, far more than in production, so precision and F1 depend on this ratio. ROC-AUC and per-class recall do not. Rare classes have too few images for reliable estimates.
* **Labels come from folders.** The `good` images have no annotation file and may contain a few unannotated defects. The `meterial` images are unlabelled and excluded; the model flags all of them.
* **Future work:** filters made for wide pale patches and for pale cracks in any direction; separate handling of image sources and resolutions; pretrained CNN embeddings with a nearest-neighbour detector as a stronger baseline.

## License

MIT, see `LICENSE`.
