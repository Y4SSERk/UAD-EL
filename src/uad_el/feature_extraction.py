"""Deterministic hand-crafted features (nothing here is fitted, so they can be cached).

* 7 global intensity statistics of the raw image: globally dark cells.
* 10 statistics in each zone of an 8 x 8 grid on the normalised image: local defects.

Dense SIFT + Bag of Visual Words is the alternative evaluated in notebook 03.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .data_loader import FEATURES_DIR
from .preprocessing import normalize_intensity

GRID = 8
GLOBAL_FEATURE_NAMES = ["mean", "std", "p5", "p25", "p50", "p75", "p95"]
ZONE_FEATURE_NAMES = [
    "mean",
    "std",
    "median",
    "dark_fraction",    # share of pixels darker than 60% of the cell reference
    "blackhat_mean",    # thin dark structures of any shape (cracks)
    "blackhat_max",
    "strip",            # thin, straight, vertical dark strips (interrupted fingers)
    "row_dip",          # darkest row vs zone median: horizontal dark bars
    "gradient_x",
    "gradient_y",
]
N_GLOBAL = len(GLOBAL_FEATURE_NAMES)
N_ZONE = len(ZONE_FEATURE_NAMES)

_BLACKHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_STRIP_WIDTH = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
_STRIP_LENGTH = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))


def global_features(image: np.ndarray) -> np.ndarray:
    """Brightness statistics of the raw (not normalised) image."""
    return np.array([image.mean(), image.std(), *np.percentile(image, [5, 25, 50, 75, 95])])


def strip_filter(image: np.ndarray) -> np.ndarray:
    """Keep only what is dark, under 5 px wide and at least 15 px tall: the shape of an interrupted finger."""
    narrow = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, _STRIP_WIDTH)
    return cv2.morphologyEx(narrow, cv2.MORPH_OPEN, _STRIP_LENGTH)


def zone_features(image: np.ndarray) -> np.ndarray:
    """``(GRID, GRID, N_ZONE)`` statistics of the intensity-normalised image."""
    normalized = normalize_intensity(image)
    as_uint8 = np.clip(normalized * 200, 0, 255).astype(np.uint8)
    blackhat = cv2.morphologyEx(as_uint8, cv2.MORPH_BLACKHAT, _BLACKHAT_KERNEL).astype(np.float32) / 255
    strip = strip_filter(as_uint8).astype(np.float32) / 255
    gradient_x = np.abs(cv2.Sobel(normalized, cv2.CV_32F, 1, 0))
    gradient_y = np.abs(cv2.Sobel(normalized, cv2.CV_32F, 0, 1))

    def zones(array):  # -> (GRID, GRID, zone height, zone width)
        side = len(array) // GRID
        return array.reshape(GRID, side, GRID, side).swapaxes(1, 2)

    pixels, blackhat = zones(normalized), zones(blackhat)
    median = np.median(pixels.reshape(GRID, GRID, -1), axis=-1)
    return np.stack([
        pixels.mean((2, 3)),
        pixels.std((2, 3)),
        median,
        (pixels < 0.6).mean((2, 3)),
        blackhat.mean((2, 3)),
        blackhat.max((2, 3)),
        zones(strip).max((2, 3)),
        median - pixels.mean(3).min(-1),
        zones(gradient_x).mean((2, 3)),
        zones(gradient_y).mean((2, 3)),
    ], axis=-1)


def extract_features(items: Sequence, to_image: Callable = lambda image: image) -> np.ndarray:
    """One row per item: ``N_GLOBAL`` global values, then the flattened zone values.

    ``to_image`` turns an item (path, index...) into an image inside the worker
    thread, so a large set never has to fit in memory.
    """
    def work(item):
        image = to_image(item)
        return np.r_[global_features(image), zone_features(image).ravel()].astype(np.float32)

    with ThreadPoolExecutor() as pool:  # OpenCV and NumPy release the GIL
        return np.stack(list(pool.map(work, items)))


def extract_features_cached(table: pd.DataFrame, images: np.ndarray, name: str) -> np.ndarray:
    """``extract_features`` cached in ``data/features`` for the image ids of ``table``."""
    features_path = FEATURES_DIR / f"{name}_features.npy"
    index_path = FEATURES_DIR / f"{name}_index.csv"
    if (features_path.is_file() and index_path.is_file()
            and pd.read_csv(index_path)["image_id"].tolist() == table["image_id"].tolist()):
        return np.load(features_path)
    features = extract_features(images)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(features_path, features)
    table[["image_id"]].to_csv(index_path, index=False)
    return features


def dense_sift_descriptors(image: np.ndarray, step: int = 16) -> np.ndarray:
    """128-d SIFT descriptors on a regular grid.

    Keypoint detection would fire mostly on random grain boundaries.
    """
    centres = range(step // 2, len(image), step)
    keypoints = [cv2.KeyPoint(x, y, step) for y in centres for x in centres]
    return cv2.SIFT_create().compute(image, keypoints)[1]


def bovw_histograms(descriptor_sets: list[np.ndarray], vocabulary) -> np.ndarray:
    """Square-rooted, L1-normalised visual-word histograms (Hellinger mapping)."""
    counts = np.stack([np.bincount(vocabulary.predict(descriptors), minlength=vocabulary.n_clusters)
                       for descriptors in descriptor_sets])
    return np.sqrt(counts / counts.sum(axis=1, keepdims=True)).astype(np.float32)
