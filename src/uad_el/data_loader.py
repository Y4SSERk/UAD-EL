"""Dataset indexing and train/validation/test splitting for PVEL-AD (EL2021).

Labels are derived from the dataset layout, which was verified in notebook 01:

* ``othertypes/good``     -> healthy cells, no annotation          -> label 0
* ``trainval/JPEGImages`` -> every image has >= 1 defect box       -> label 1
* ``test/JPEGImages``     -> every image has >= 1 defect box       -> label 1
* ``othertypes/meterial`` -> unannotated "material" images         -> label NaN
  (excluded from training and from the labelled evaluation)

The raw dataset is only read, never modified.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EL2021_DIR = RAW_DIR / "solar_cell_EL_image" / "PVELAD" / "EL2021"
TEST_ANNOTATION_DIR = RAW_DIR / "test_annotation" / "test_annotation" / "test"
METADATA_DIR = DATA_DIR / "metadata"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RANDOM_STATE = 42

# (source name, image folder, annotation folder or None)
SOURCES = [
    ("good", EL2021_DIR / "othertypes" / "good", None),
    ("material", EL2021_DIR / "othertypes" / "meterial", None),
    ("trainval", EL2021_DIR / "trainval" / "JPEGImages", EL2021_DIR / "trainval" / "Annotations"),
    ("test", EL2021_DIR / "test" / "JPEGImages", TEST_ANNOTATION_DIR),
]


def parse_annotation(xml_path: Path) -> dict:
    """Read a Pascal-VOC annotation: image size and the defect classes it contains."""
    root = ET.parse(xml_path).getroot()
    names = [obj.findtext("name") for obj in root.findall("object")]
    return {
        "width": int(root.findtext("size/width")),
        "height": int(root.findtext("size/height")),
        "n_defects": len(names),
        "defect_classes": ";".join(sorted(set(names))),
    }


def build_manifest() -> pd.DataFrame:
    """Index every image of the dataset with its source folder and image-level label."""
    records = []
    for source, image_dir, annotation_dir in SOURCES:
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected dataset folder not found: {image_dir}")
        for image_path in sorted(image_dir.glob("*.jpg")):
            record = {
                "image_id": image_path.stem,
                "source": source,
                "path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "width": np.nan,
                "height": np.nan,
                "n_defects": 0,
                "defect_classes": "",
            }
            if annotation_dir is not None:
                xml_path = annotation_dir / f"{image_path.stem}.xml"
                if not xml_path.is_file():
                    raise FileNotFoundError(f"Missing annotation for {image_path.name}: {xml_path}")
                record.update(parse_annotation(xml_path))
            records.append(record)

    manifest = pd.DataFrame(records)
    manifest["label"] = manifest["source"].map({"good": 0, "trainval": 1, "test": 1, "material": np.nan})
    return manifest


def load_manifest() -> pd.DataFrame:
    """Return the cached manifest, building it on first use (parsing ~24k XML files)."""
    manifest_path = METADATA_DIR / "manifest.csv"
    if manifest_path.is_file():
        return pd.read_csv(manifest_path, keep_default_na=False, na_values={"label": [""], "width": [""], "height": [""]})
    manifest = build_manifest()
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    return manifest


def make_splits(
    manifest: pd.DataFrame,
    healthy_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    n_anomalous_val: int = 2000,
    n_anomalous_test: int = 2000,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Assign images to train / val / test.

    * Healthy images are shuffled and split by ``healthy_fractions``.
    * Training uses healthy images only.
    * Two disjoint random samples of defective images form the anomalous part of
      validation and test. Unsampled defective and "material" images are left out.
    """
    rng = np.random.default_rng(seed)
    labelled = manifest[manifest["label"].notna()]
    healthy_idx = rng.permutation(labelled.index[labelled["label"] == 0])
    anomalous_idx = rng.permutation(labelled.index[labelled["label"] == 1])
    if n_anomalous_val + n_anomalous_test > len(anomalous_idx):
        raise ValueError("Requested more anomalous images than the dataset contains.")

    n_train = int(round(healthy_fractions[0] * len(healthy_idx)))
    n_val = int(round(healthy_fractions[1] * len(healthy_idx)))

    split = pd.Series(index=manifest.index, dtype=object)
    split[healthy_idx[:n_train]] = "train"
    split[healthy_idx[n_train:n_train + n_val]] = "val"
    split[healthy_idx[n_train + n_val:]] = "test"
    split[anomalous_idx[:n_anomalous_val]] = "val"
    split[anomalous_idx[n_anomalous_val:n_anomalous_val + n_anomalous_test]] = "test"

    splits = manifest.assign(split=split).dropna(subset=["split"])
    return splits.reset_index(drop=True)


def load_splits() -> pd.DataFrame:
    """Return the cached split table, creating it from the manifest on first use."""
    splits_path = METADATA_DIR / "splits.csv"
    if splits_path.is_file():
        return pd.read_csv(splits_path, keep_default_na=False, na_values={"width": [""], "height": [""]})
    splits = make_splits(load_manifest())
    splits.to_csv(splits_path, index=False)
    return splits
