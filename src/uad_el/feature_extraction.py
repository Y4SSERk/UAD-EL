"""Deterministic hand-crafted features for EL cell images.

Two complementary groups are extracted per image (no fitting involved, so they
can be computed once for every image and cached):

* Global intensity statistics (7 values) on the *raw* image: mean, std and the
  5/25/50/75/95th percentiles. They capture cells that are globally dark or
  have large dark areas (short circuits, black cores).
* Zone statistics on the *normalised* image: the cell is divided into an
  8 x 8 grid and 10 statistics are computed per zone (640 values). They
  describe local brightness, dark-area fraction, thin dark structures
  (black-hat) and directional gradients, i.e. where in the cell something looks
  different.

How zone statistics are turned into a compact image descriptor (comparison with
healthy zones at the same position) is a *fitted* step and lives in
``anomaly_detection.ZoneDeviation``.

Dense SIFT + Bag of Visual Words is also provided because it was evaluated as
an alternative representation in notebook 03.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .data_loader import FEATURES_DIR
from .preprocessing import normalize_intensity

GRID = 8
GLOBAL_FEATURE_NAMES = ["mean", "std", "p5", "p25", "p50", "p75", "p95"]
ZONE_FEATURE_NAMES = [
    "mean",             # average normalised brightness
    "std",              # brightness variation
    "median",
    "dark_fraction",    # share of pixels darker than 60% of the cell reference
    "blackhat_mean",    # thin dark structures (cracks, interrupted fingers)
    "blackhat_max",
    "column_dip",       # darkest column vs zone median: vertical dark bars
    "row_dip",          # darkest row vs zone median: horizontal dark bars
    "gradient_x",       # mean |d/dx|
    "gradient_y",       # mean |d/dy|
]
N_GLOBAL = len(GLOBAL_FEATURE_NAMES)
N_ZONE = len(ZONE_FEATURE_NAMES)

_BLACKHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


def global_intensity_features(image: np.ndarray) -> np.ndarray:
    """Brightness statistics of the raw (not normalised) image."""
    return np.array([image.mean(), image.std(), *np.percentile(image, [5, 25, 50, 75, 95])],
                    dtype=np.float32)


def zone_features(image: np.ndarray, grid: int = GRID) -> np.ndarray:
    """``(grid, grid, N_ZONE)`` statistics of the intensity-normalised image."""
    normalized = normalize_intensity(image)
    size = normalized.shape[0]
    zone = size // grid

    as_uint8 = np.clip(normalized * 200, 0, 255).astype(np.uint8)
    blackhat = cv2.morphologyEx(as_uint8, cv2.MORPH_BLACKHAT, _BLACKHAT_KERNEL).astype(np.float32) / 255
    grad_x = np.abs(cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3))
    grad_y = np.abs(cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3))

    def zones(array):  # -> (grid, grid, zone, zone)
        return array[: grid * zone, : grid * zone].reshape(grid, zone, grid, zone).transpose(0, 2, 1, 3)

    pixels, blackhat_zones = zones(normalized), zones(blackhat)
    median = np.median(pixels.reshape(grid, grid, -1), axis=-1)
    return np.stack([
        pixels.mean((2, 3)),
        pixels.std((2, 3)),
        median,
        (pixels < 0.6).mean((2, 3)),
        blackhat_zones.mean((2, 3)),
        blackhat_zones.max((2, 3)),
        median - pixels.mean(2).min(-1),
        median - pixels.mean(3).min(-1),
        zones(grad_x).mean((2, 3)),
        zones(grad_y).mean((2, 3)),
    ], axis=-1).astype(np.float32)


def extract_features(images: np.ndarray, grid: int = GRID, n_workers: int = 8) -> np.ndarray:
    """Feature matrix ``(n, N_GLOBAL + grid*grid*N_ZONE)``: global stats, then flattened zones.

    OpenCV and NumPy release the GIL, so a thread pool gives a ~2.5x speed-up on
    a 4-core CPU with byte-identical output.
    """
    features = np.empty((len(images), N_GLOBAL + grid * grid * N_ZONE), dtype=np.float32)

    def work(i: int) -> None:
        features[i, :N_GLOBAL] = global_intensity_features(images[i])
        features[i, N_GLOBAL:] = zone_features(images[i], grid).ravel()

    with ThreadPoolExecutor(n_workers) as pool:
        list(pool.map(work, range(len(images))))
    return features


def dense_sift_descriptors(image: np.ndarray, step: int = 16, patch: int = 16) -> np.ndarray:
    """128-d SIFT descriptors on a regular grid.

    A dense grid is used because keypoint detection on EL texture fires mostly
    on random grain boundaries, giving a varying number of keypoints per image.
    """
    sift = cv2.SIFT_create()
    size = image.shape[0]
    keypoints = [cv2.KeyPoint(float(x), float(y), patch)
                 for y in range(patch // 2, size - patch // 2 + 1, step)
                 for x in range(patch // 2, size - patch // 2 + 1, step)]
    _, descriptors = sift.compute(image, keypoints)
    return descriptors


def bovw_histograms(descriptor_sets: list[np.ndarray], vocabulary) -> np.ndarray:
    """Square-rooted, L1-normalised visual-word histograms (Hellinger mapping)."""
    n_words = vocabulary.n_clusters
    histograms = np.zeros((len(descriptor_sets), n_words), dtype=np.float32)
    for i, descriptors in enumerate(descriptor_sets):
        counts = np.bincount(vocabulary.predict(descriptors), minlength=n_words)
        histograms[i] = np.sqrt(counts / counts.sum())
    return histograms


def extract_features_cached(table: pd.DataFrame, images: np.ndarray, name: str) -> np.ndarray:
    """``extract_features`` with a cache in ``data/features`` keyed by ``table.image_id``."""
    features_path = FEATURES_DIR / f"{name}_features.npy"
    index_path = FEATURES_DIR / f"{name}_index.csv"
    if features_path.is_file() and index_path.is_file():
        if pd.read_csv(index_path)["image_id"].tolist() == table["image_id"].tolist():
            return np.load(features_path)
    features = extract_features(images)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(features_path, features)
    table[["image_id"]].to_csv(index_path, index=False)
    return features
