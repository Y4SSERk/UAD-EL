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


def healthy_quantile_threshold(healthy_scores: np.ndarray, target_fpr: float = 0.05) -> float:
    """Threshold that flags ``target_fpr`` of healthy samples (needs no anomaly labels)."""
    return float(np.quantile(healthy_scores, 1 - target_fpr))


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
    healthy = scores[table["label"].to_numpy() == 0]
    classes = sorted({c for value in table["defect_classes"] if value for c in value.split(";")})
    rows = []
    for defect in classes:
        mask = table["defect_classes"].str.split(";").apply(lambda names: defect in names).to_numpy()
        defect_scores = scores[mask]
        row = {"defect_class": defect, "n_images": int(mask.sum())}
        row["roc_auc_vs_healthy"] = roc_auc_score(
            np.r_[np.zeros(len(healthy)), np.ones(len(defect_scores))], np.r_[healthy, defect_scores])
        if threshold is not None:
            row["recall"] = float((defect_scores >= threshold).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_images", ascending=False).reset_index(drop=True)
