"""Unsupervised detectors trained on healthy images only.

Every model is a scikit-learn ``Pipeline``, optionally wrapped in ``StripAlarm``.
Its input is the feature matrix of ``feature_extraction.extract_features``
(7 global + 640 zone values). Anything that is *fitted* (zone reference
statistics, scaler, PCA, detector) is fitted on the healthy training images
only and saved together with the detector.

Score convention used everywhere: **higher score = more anomalous**.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import OneClassSVM

from .data_loader import RANDOM_STATE
from .feature_extraction import GRID, N_GLOBAL, N_ZONE, ZONE_FEATURE_NAMES


class ZoneDeviation(BaseEstimator, TransformerMixin):
    """Compare each zone with healthy zones at the same position.

    ``fit`` stores the mean and std of every (zone, statistic) over healthy
    training images. A std below the median zone's is raised to it, so that very
    uniform zones do not turn noise into large deviations. ``transform``
    converts zone statistics into absolute z-scores and keeps, for each
    statistic, the largest and the mean of the ``top_k`` largest deviations
    over the 64 zones. A small local defect thus produces a large value instead
    of being averaged away. The global statistics are passed through unchanged.

    Output: ``N_GLOBAL + 2 * N_ZONE`` = 27 features.
    """

    def __init__(self, top_k: int = 3):
        self.top_k = top_k

    def _zones(self, X):
        return np.asarray(X)[:, N_GLOBAL:].reshape(len(X), GRID * GRID, N_ZONE)

    def fit(self, X, y=None):
        zones = self._zones(X)
        self.zone_mean_ = zones.mean(0)
        std = zones.std(0)
        self.zone_std_ = np.maximum(std, np.median(std, axis=0)) + 1e-6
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


class StripAlarm(BaseEstimator):
    """Add a second alarm, for thin dark strips, to a ``zone_deviation`` pipeline.

    One weak strip among 27 inputs barely moves the detector's score, so the
    strip deviation also gets its own say: the final score is the stronger of
    the two alarms, both in standard deviations from the healthy training mean.
    ``weight`` scales the detector's alarm.
    """

    COLUMN = N_GLOBAL + N_ZONE + ZONE_FEATURE_NAMES.index("strip")  # top-k mean of the strip deviations

    def __init__(self, detector: Pipeline, weight: float = 0.5):
        self.detector = detector
        self.weight = weight

    def fit(self, X, y=None):
        scores = anomaly_scores(self.detector.fit(X), X)
        self.mean_, self.std_ = scores.mean(), scores.std()
        return self

    def decision_function(self, X):
        general = self.weight * (anomaly_scores(self.detector, X) - self.mean_) / self.std_
        strip = self.detector[:-1].transform(X)[:, self.COLUMN]
        return -np.maximum(general, strip)


def anomaly_scores(model: Pipeline | StripAlarm, features: np.ndarray) -> np.ndarray:
    """Anomaly score of each sample (higher = more anomalous)."""
    return -model.decision_function(features)
