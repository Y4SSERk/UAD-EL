"""Image loading and preprocessing.

Pipeline (justified in notebooks 01-02):

1. Decode as grayscale. The JPEGs are stored with 3 identical channels.
2. Decode directly at reduced resolution (JPEG DCT scaling), then resize to a
   fixed ``IMAGE_SIZE`` x ``IMAGE_SIZE`` with area interpolation. Cells are
   stored at 1024 or 512 px; 256 px keeps busbars, cracks and dark regions
   visible while making feature extraction ~16x cheaper.
3. Optionally normalise intensity: EL brightness depends on the injected
   current and camera exposure, so it varies strongly between healthy cells.
   Dividing by a robust brightness reference removes this global factor while
   keeping relative dark regions (the defects) intact.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data_loader import DATA_DIR, PROJECT_ROOT

IMAGE_SIZE = 256

_REDUCED_FLAGS = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
                  4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}


# JPEG start-of-frame markers (they hold the image size); C4, C8 and CC are other segments
_SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def jpeg_side(path: str | Path) -> int | None:
    """Width of a JPEG read from its header, without decoding; ``None`` if not a readable JPEG.

    Used when the original size is not known in advance (healthy images have no
    annotation file, new images given to ``uad-el``), so that every image goes
    through the same reduced decode.
    """
    with open(path, "rb") as file:
        data = file.read(1 << 16)
        if data[:2] != b"\xff\xd8":
            return None
        i = 2
        while True:
            if i + 9 > len(data):
                more = file.read(1 << 16)
                if not more:
                    return None
                data += more
                continue
            if data[i] != 0xFF:
                return None
            marker = data[i + 1]
            if marker == 0xFF:  # fill byte
                i += 1
                continue
            if marker in _SOF_MARKERS:
                return int.from_bytes(data[i + 7:i + 9], "big")
            i += 2 + int.from_bytes(data[i + 2:i + 4], "big")


def _read_resized(path: str | Path, size: int, original_size: float | None) -> tuple[np.ndarray, int]:
    """Decode, validate and resize one image; also return its original side length."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not original_size or np.isnan(original_size):
        original_size = jpeg_side(path) if path.is_file() else None
    factor = 1
    if original_size:
        while factor < 8 and original_size // (factor * 2) >= size:
            factor *= 2
    image = cv2.imread(str(path), _REDUCED_FLAGS[factor])
    if image is None:
        raise ValueError(f"Could not read image (missing or corrupted): {path}")
    if image.shape[0] != image.shape[1]:
        raise ValueError(f"Expected a square cell image, got {image.shape}: {path}")
    side = image.shape[0] * factor
    if image.shape != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image, side


def load_image(path: str | Path, size: int = IMAGE_SIZE, original_size: float | None = None) -> np.ndarray:
    """Load an EL image as a ``size`` x ``size`` uint8 grayscale array.

    ``path`` may be relative to the project root. The JPEG is decoded at the
    largest reduction that stays >= ``size`` (much faster than decoding the full
    image and downscaling). The original side length is taken from
    ``original_size`` if given, otherwise read from the JPEG header, so the same
    image always gives the same pixels.
    """
    return _read_resized(path, size, original_size)[0]


def load_images(table: pd.DataFrame, size: int = IMAGE_SIZE, n_workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Load all images listed in ``table`` (columns ``path`` and ``width``).

    Returns a ``(n, size, size)`` uint8 array and the original side lengths.
    Reading is I/O bound, so a thread pool is used.
    """
    images = np.empty((len(table), size, size), dtype=np.uint8)
    sides = np.empty(len(table), dtype=np.int32)

    def work(i: int) -> None:
        images[i], sides[i] = _read_resized(table["path"].iat[i], size, table["width"].iat[i])

    with ThreadPoolExecutor(n_workers) as pool:
        list(pool.map(work, range(len(table))))
    return images, sides


def load_images_cached(table: pd.DataFrame, name: str, size: int = IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """``load_images`` with an on-disk cache in ``data/processed``.

    The cache is tied to ``table``'s image ids; it is rebuilt if they differ.
    """
    cache_dir = DATA_DIR / "processed"
    images_path = cache_dir / f"{name}_images_{size}.npy"
    index_path = cache_dir / f"{name}_index.csv"
    if images_path.is_file() and index_path.is_file():
        index = pd.read_csv(index_path)
        if index["image_id"].tolist() == table["image_id"].tolist():
            return np.load(images_path, mmap_mode="r"), index["original_side"].to_numpy()
    images, sides = load_images(table, size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(images_path, images)
    pd.DataFrame({"image_id": table["image_id"], "original_side": sides}).to_csv(index_path, index=False)
    return images, sides


def normalize_intensity(image: np.ndarray) -> np.ndarray:
    """Scale an image so that its bright cell area has intensity ~1.

    The reference is the 90th percentile: robust to a few saturated pixels, and
    still taken from the active cell area when a large part of the cell is dark.
    A floor of 10 grey levels avoids amplifying sensor noise in nearly black images.
    """
    reference = max(float(np.percentile(image, 90)), 10.0)
    return image.astype(np.float32) / reference


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Median noise filter. Evaluated in notebook 03; not part of the final pipeline."""
    return cv2.medianBlur(image, kernel_size)
