"""Image loading and preprocessing (choices justified in notebook 02)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data_loader import PROCESSED_DIR, PROJECT_ROOT

IMAGE_SIZE = 256


def read_image(path: str | Path) -> np.ndarray:
    """Read a square EL image as grayscale. Relative paths start at the project root."""
    image = cv2.imread(str(PROJECT_ROOT / path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image (missing or corrupted): {path}")
    if image.shape[0] != image.shape[1]:
        raise ValueError(f"Expected a square cell image, got {image.shape}: {path}")
    return image


def resize(image: np.ndarray) -> np.ndarray:
    """Resize to ``IMAGE_SIZE`` x ``IMAGE_SIZE`` by area averaging."""
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def load_images_cached(table: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Resized images of ``table`` and their original side lengths, cached in ``data/processed``."""
    images_path = PROCESSED_DIR / f"{name}_images.npy"
    index_path = PROCESSED_DIR / f"{name}_index.csv"
    if images_path.is_file() and index_path.is_file():
        index = pd.read_csv(index_path)
        if index["image_id"].tolist() == table["image_id"].tolist():
            return np.load(images_path, mmap_mode="r"), index["original_side"].to_numpy()

    images = np.empty((len(table), IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    def load(item: tuple[int, str]) -> int:
        i, path = item
        image = read_image(path)
        images[i] = resize(image)
        return len(image)

    with ThreadPoolExecutor() as pool:
        sides = np.array(list(pool.map(load, enumerate(table["path"]))))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(images_path, images)
    pd.DataFrame({"image_id": table["image_id"], "original_side": sides}).to_csv(index_path, index=False)
    return images, sides


def normalize_intensity(image: np.ndarray) -> np.ndarray:
    """Scale an image so that its bright cell area has intensity ~1.

    The 90th percentile is robust to saturated pixels and still lies in the
    active area when much of the cell is dark. The floor of 10 grey levels
    avoids amplifying noise in nearly black images.
    """
    return image.astype(np.float32) / max(float(np.percentile(image, 90)), 10.0)


def median_filter(image: np.ndarray) -> np.ndarray:
    """3 x 3 median noise filter. Evaluated in notebook 03, not used by the final model."""
    return cv2.medianBlur(image, 3)


def measure_shift(image: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Spatial misalignment (dx, dy) in pixels between two float32 images, by phase correlation."""
    window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
    return cv2.phaseCorrelate(np.ascontiguousarray(reference), np.ascontiguousarray(image), window)[0]
