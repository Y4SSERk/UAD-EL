"""Threshold calibration and evaluation metrics.

Convention: label 1 = anomalous (positive class), higher score = more anomalous.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)


def f1_optimal_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold that maximises F1 on a labelled (validation) set.

    A sample is predicted anomalous when ``score >= threshold``.
    """
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # the last precision/recall pair has no threshold
    return float(thresholds[np.argmax(f1[:-1])])


def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold that maximises Youden's J = TPR - FPR on a labelled (validation) set.

    Unlike F1, J does not depend on the share of anomalous samples, so it does
    not drift towards "flag everything" when anomalies are frequent.
    """
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return float(thresholds[np.argmax(tpr - fpr)])


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Threshold-free (ROC-AUC, PR-AUC) and thresholded metrics."""
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "pr_auc": average_precision_score(labels, scores),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "false_positive_rate": fp / (fp + tn),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": threshold,
    }


def per_class_report(table: pd.DataFrame, scores: np.ndarray, threshold: float | None = None) -> pd.DataFrame:
    """Detection performance per defect class against all healthy images of ``table``.

    An image with several defect classes counts for each of them. ROC-AUC
    compares the class's images with the healthy images; recall is the share of
    the class's images scored at or above ``threshold``.
    """
    healthy = (table["label"] == 0).to_numpy()
    contains = table["defect_classes"].str.get_dummies(sep=";").astype(bool)
    rows = []
    for defect in contains.columns:
        mask = contains[defect].to_numpy()
        row = {"defect_class": defect, "n_images": int(mask.sum()),
               "roc_auc_vs_healthy": roc_auc_score(mask[mask | healthy], scores[mask | healthy])}
        if threshold is not None:
            row["recall"] = float((scores[mask] >= threshold).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_images", ascending=False, ignore_index=True)
