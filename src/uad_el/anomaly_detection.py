"""Unsupervised detectors trained on healthy images only.

Every model is a scikit-learn ``Pipeline`` whose input is the feature matrix of
``feature_extraction.extract_features`` (7 global + 640 zone values). Anything
that is *fitted* (zone reference statistics, scaler, PCA, detector) is fitted
on the healthy training images only and saved together with the detector.

Score convention used everywhere: **higher score = more anomalous**.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import OneClassSVM

from .data_loader import RANDOM_STATE
from .feature_extraction import GRID, N_GLOBAL, N_ZONE


class ZoneDeviation(BaseEstimator, TransformerMixin):
    """Compare each zone with healthy zones at the same position.

    ``fit`` stores the mean and std of every (zone, statistic) over healthy
    training images. ``transform`` converts zone statistics into absolute
    z-scores and keeps, for each statistic, the largest and the mean of the
    ``top_k`` largest deviations over the 64 zones. A small local defect thus
    produces a large value instead of being averaged away. The global
    statistics are passed through unchanged.

    Output: ``N_GLOBAL + 2 * N_ZONE`` = 27 features.
    """

    def __init__(self, top_k: int = 3):
        self.top_k = top_k

    def _zones(self, X):
        return np.asarray(X)[:, N_GLOBAL:].reshape(len(X), GRID * GRID, N_ZONE)

    def fit(self, X, y=None):
        zones = self._zones(X)
        self.zone_mean_ = zones.mean(0)
        self.zone_std_ = zones.std(0) + 1e-6
        return self

    def transform(self, X):
        deviation = np.sort(np.abs((self._zones(X) - self.zone_mean_) / self.zone_std_), axis=1)
        return np.hstack([np.asarray(X)[:, :N_GLOBAL], deviation[:, -1], deviation[:, -self.top_k:].mean(1)])


def select_global(X):
    """Keep only the 7 global intensity statistics."""
    return np.asarray(X)[:, :N_GLOBAL]


REPRESENTATIONS = {
    # 7 global intensity statistics only
    "global": lambda: [("select", FunctionTransformer(select_global))],
    # global + all 640 zone statistics, compressed by PCA
    "global+zones": lambda: [("scaler_in", StandardScaler()), ("pca", PCA(0.95, random_state=RANDOM_STATE))],
    # global + zone deviations from the healthy reference (27 values)
    "zone_deviation": lambda: [("zone_deviation", ZoneDeviation())],
}


def build_isolation_forest(representation: str = "zone_deviation", n_estimators: int = 300,
                           max_samples: int | str = "auto", max_features: float = 1.0) -> Pipeline:
    """Isolation Forest. Tree splits are scale-invariant; the scaler only keeps pipelines uniform."""
    return Pipeline(REPRESENTATIONS[representation]() + [
        ("scaler", StandardScaler()),
        ("model", IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                                  max_features=max_features, random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def build_one_class_svm(representation: str = "zone_deviation", nu: float = 0.05,
                        gamma: float | str = "scale") -> Pipeline:
    """RBF One-Class SVM. Distance-based, so standardised inputs are required."""
    return Pipeline(REPRESENTATIONS[representation]() + [
        ("scaler", StandardScaler()),
        ("model", OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)),
    ])


def anomaly_scores(model: Pipeline, features: np.ndarray) -> np.ndarray:
    """Anomaly score of each sample (higher = more anomalous)."""
    return -model.decision_function(features)


def save_model(model: Pipeline, path: Path) -> None:
    """Pickle a fitted pipeline with joblib, creating the parent folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Pipeline:
    """Load a pipeline saved by ``save_model``."""
    if not path.is_file():
        raise FileNotFoundError(f"No saved model at {path}. Run notebook 03 first.")
    return joblib.load(path)
