"""Score new EL images with the saved model.

Command line (after ``uv sync`` or ``pip install -e .``)::

    uad-el path/to/cell.jpg other/cell.jpg     # one or more images
    uad-el path/to/folder                      # every .jpg in a folder
    uad-el path/to/folder --csv scores.csv     # also save the table

Python::

    from uad_el.predict import predict
    predict(["path/to/cell.jpg"])              # -> DataFrame: path, score, prediction

Images go through the same steps as the healthy training images: full
grayscale decode resized to 256 px, global + zone features, then the saved
``Pipeline`` (zone deviation, scaler, One-Class SVM). The threshold is read
from ``models/final_model.json``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .anomaly_detection import anomaly_scores, load_model
from .data_loader import MODELS_DIR
from .feature_extraction import extract_features
from .preprocessing import load_image


def predict(paths: list[str | Path], models_dir: Path = MODELS_DIR) -> pd.DataFrame:
    """Anomaly score and Normal/Anomalous label of each image (higher score = more anomalous)."""
    model = load_model(models_dir / "final_model.joblib")
    threshold = json.loads((models_dir / "final_model.json").read_text(encoding="utf-8"))["threshold"]
    images = np.stack([load_image(path) for path in paths])
    scores = anomaly_scores(model, extract_features(images))
    return pd.DataFrame({
        "path": [str(path) for path in paths],
        "score": scores,
        "prediction": np.where(scores >= threshold, "Anomalous", "Normal"),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag anomalous photovoltaic EL cell images.")
    parser.add_argument("inputs", nargs="+", type=Path, help="image files and/or folders of .jpg images")
    parser.add_argument("--csv", type=Path, help="optional path to save the results as CSV")
    args = parser.parse_args()

    paths = [p for item in args.inputs for p in (sorted(item.glob("*.jpg")) if item.is_dir() else [item])]
    if not paths:
        parser.error("no .jpg images found")
    results = predict(paths)
    print(results.to_string(index=False, float_format="{:.4f}".format))
    print(f"\n{(results['prediction'] == 'Anomalous').sum()} of {len(results)} images flagged as anomalous.")
    if args.csv:
        results.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
