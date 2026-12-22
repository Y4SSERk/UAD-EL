"""Tests for the uad_el package. Run with ``uv run pytest``.

Most tests use small synthetic images and need no dataset. Tests marked
"needs dataset" are skipped automatically when ``data/`` caches are missing.
"""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from uad_el.anomaly_detection import (ZoneDeviation, anomaly_scores, build_isolation_forest,
                                      build_one_class_svm, load_model, save_model)
from uad_el.data_loader import DATA_DIR, METADATA_DIR, METRICS_DIR, MODELS_DIR, load_splits
from uad_el.evaluation import (compute_metrics, f1_optimal_threshold, healthy_quantile_threshold,
                               per_class_report, youden_threshold)
from uad_el.feature_extraction import GRID, N_GLOBAL, N_ZONE, extract_features
from uad_el.predict import predict
from uad_el.preprocessing import IMAGE_SIZE, jpeg_side, load_image, median_filter, normalize_intensity

N_FEATURES = N_GLOBAL + GRID * GRID * N_ZONE


def healthy_cells(n: int, seed: int = 0) -> np.ndarray:
    """Synthetic 'healthy' cells: uniform brightness that varies per image, plus noise."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(120, 200, size=(n, 1, 1))
    return np.clip(base + rng.normal(0, 8, (n, IMAGE_SIZE, IMAGE_SIZE)), 0, 255).astype(np.uint8)


def with_dark_blob(images: np.ndarray) -> np.ndarray:
    """Add a large dark region (like a black core) to each image."""
    images = images.copy()
    images[:, 64:160, 64:160] //= 5
    return images


# --- preprocessing ----------------------------------------------------------

def test_normalize_intensity_removes_global_brightness():
    image = healthy_cells(1)[0]
    darker = (image * 0.5).astype(np.uint8)
    assert np.isclose(normalize_intensity(image).mean(), normalize_intensity(darker).mean(), atol=0.02)


@pytest.mark.parametrize("side", [1024, 512, 300])
def test_load_image_returns_fixed_size_grayscale(tmp_path, side):
    path = tmp_path / "cell.jpg"
    cv2.imwrite(str(path), cv2.resize(healthy_cells(1)[0], (side, side)))
    for image in (load_image(path), load_image(path, original_size=side)):
        assert image.shape == (IMAGE_SIZE, IMAGE_SIZE) and image.dtype == np.uint8


@pytest.mark.parametrize("side", [1024, 512, 300])
def test_decoding_does_not_depend_on_known_size(tmp_path, side):
    """Healthy images (size unknown) and defective ones (size from XML) must get identical pixels."""
    path = tmp_path / "cell.jpg"
    cv2.imwrite(str(path), cv2.resize(healthy_cells(1)[0], (side, side)))
    assert jpeg_side(path) == side
    assert np.array_equal(load_image(path), load_image(path, original_size=side))
    assert np.array_equal(load_image(path), load_image(path, original_size=float("nan")))


def test_load_image_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError):
        load_image(tmp_path / "missing.jpg")


def test_median_filter_removes_isolated_noise():
    image = np.full((IMAGE_SIZE, IMAGE_SIZE), 150, dtype=np.uint8)
    noisy = image.copy()
    noisy[10:-10:20, 10:-10:20] = 0
    assert np.array_equal(median_filter(noisy), image)


# --- features and models ----------------------------------------------------

def test_feature_matrix_shape_and_values():
    features = extract_features(healthy_cells(5))
    assert features.shape == (5, N_FEATURES) and np.isfinite(features).all()


def test_zone_deviation_output_size():
    transformed = ZoneDeviation().fit(extract_features(healthy_cells(20))).transform(extract_features(healthy_cells(3, 1)))
    assert transformed.shape == (3, N_GLOBAL + 2 * N_ZONE)


@pytest.mark.parametrize("builder", [build_one_class_svm, build_isolation_forest])
def test_detectors_score_defects_higher(builder):
    train = extract_features(healthy_cells(150))
    healthy_test = extract_features(healthy_cells(20, seed=1))
    defect_test = extract_features(with_dark_blob(healthy_cells(20, seed=2)))
    model = builder().fit(train)
    assert anomaly_scores(model, defect_test).min() > anomaly_scores(model, healthy_test).max()


def test_save_and_load_model(tmp_path):
    features = extract_features(healthy_cells(50))
    model = build_one_class_svm().fit(features)
    save_model(model, tmp_path / "m" / "model.joblib")
    assert np.allclose(anomaly_scores(load_model(tmp_path / "m" / "model.joblib"), features),
                       anomaly_scores(model, features))


# --- evaluation -------------------------------------------------------------

def test_thresholds_and_metrics_on_separable_scores():
    labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
    scores = np.r_[np.linspace(0, 1, 50), np.linspace(2, 3, 50)]
    for threshold in (youden_threshold(labels, scores), f1_optimal_threshold(labels, scores)):
        metrics = compute_metrics(labels, scores, threshold)
        assert metrics["f1"] == 1 and metrics["fp"] == 0 and metrics["fn"] == 0
    assert np.isclose(healthy_quantile_threshold(scores[:50], 0.1), np.quantile(scores[:50], 0.9))


def test_per_class_report():
    table = pd.DataFrame({"label": [0, 0, 1, 1], "defect_classes": ["", "", "crack", "crack;finger"]})
    report = per_class_report(table, np.array([0.0, 0.1, 1.0, 0.05]), threshold=0.5).set_index("defect_class")
    assert report.loc["crack", "n_images"] == 2 and report.loc["crack", "recall"] == 0.5
    assert report.loc["finger", "roc_auc_vs_healthy"] == 0.5


# --- saved artifacts (versioned in the repo) --------------------------------

def test_saved_split_is_valid():
    splits = load_splits()
    assert splits["image_id"].is_unique
    assert splits.loc[splits["split"] == "train", "label"].eq(0).all()


def test_predict_on_synthetic_images(tmp_path):
    for i, image in enumerate([healthy_cells(1)[0], with_dark_blob(healthy_cells(1))[0]]):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), image)
    results = predict(sorted(tmp_path.glob("*.jpg")))
    assert list(results.columns) == ["path", "score", "prediction"]
    assert set(results["prediction"]) <= {"Normal", "Anomalous"}


@pytest.mark.skipif(not (DATA_DIR / "features" / "splits_features.npy").is_file(), reason="needs dataset")
def test_saved_model_reproduces_reported_test_metrics():
    splits = pd.read_csv(METADATA_DIR / "splits.csv", usecols=["split", "label"])
    features = np.load(DATA_DIR / "features" / "splits_features.npy", mmap_mode="r")
    test = (splits["split"] == "test").to_numpy()
    config = json.loads((MODELS_DIR / "final_model.json").read_text(encoding="utf-8"))
    scores = anomaly_scores(load_model(MODELS_DIR / "final_model.joblib"), features[test])
    metrics = compute_metrics(splits.loc[test, "label"].to_numpy().astype(int), scores, config["threshold"])
    reported = json.loads((METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    assert np.isclose(metrics["roc_auc"], reported["roc_auc"]) and metrics["tp"] == reported["tp"]
