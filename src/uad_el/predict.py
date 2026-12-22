"""Score new EL images with the saved model: ``uad-el IMAGE_OR_FOLDER... [--csv FILE]``."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .anomaly_detection import anomaly_scores
from .data_loader import MODELS_DIR
from .feature_extraction import extract_features
from .preprocessing import read_image, resize


def predict(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Anomaly score (higher = more anomalous) and Normal/Anomalous label of each image."""
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    threshold = json.loads((MODELS_DIR / "final_model.json").read_text(encoding="utf-8"))["threshold"]
    scores = anomaly_scores(model, extract_features(paths, lambda path: resize(read_image(Path(path).resolve()))))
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
