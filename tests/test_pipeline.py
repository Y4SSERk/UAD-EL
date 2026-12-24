"""Tests for the uad_el package. Run with ``uv run pytest``.

Most tests use small synthetic images and need no dataset. Tests marked
"needs dataset" are skipped automatically when ``data/`` caches are missing.
"""

import json

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import MiniBatchKMeans

from uad_el.anomaly_detection import (StripAlarm, ZoneDeviation, anomaly_scores, build_isolation_forest,
                                      build_one_class_svm)
from uad_el.data_loader import FEATURES_DIR, METRICS_DIR, MODELS_DIR, load_splits
from uad_el.evaluation import compute_metrics, f1_optimal_threshold, per_class_report, youden_threshold
from uad_el.feature_extraction import (GRID, N_GLOBAL, N_ZONE, bovw_histograms, dense_sift_descriptors,
                                       extract_features, strip_filter)
from uad_el.predict import predict
from uad_el.preprocessing import IMAGE_SIZE, measure_shift, median_filter, normalize_intensity, read_image, resize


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


def with_strip(images: np.ndarray) -> np.ndarray:
    """Add one faint 4 x 30 px vertical strip (like an interrupted finger) to each image."""
    images = images.copy()
    images[:, 100:130, 120:124] = images[:, 100:130, 120:124] * 0.85
    return images


# --- preprocessing ----------------------------------------------------------

def test_normalize_intensity_removes_global_brightness():
    image = healthy_cells(1)[0]
    darker = (image * 0.5).astype(np.uint8)
    assert np.isclose(normalize_intensity(image).mean(), normalize_intensity(darker).mean(), atol=0.02)


@pytest.mark.parametrize("side", [1024, 512, 300])
def test_images_become_fixed_size_grayscale(tmp_path, side):
    path = tmp_path / "cell.jpg"
    cv2.imwrite(str(path), cv2.resize(healthy_cells(1)[0], (side, side)))
    image = resize(read_image(path))
    assert image.shape == (IMAGE_SIZE, IMAGE_SIZE) and image.dtype == np.uint8


def test_read_image_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError):
        read_image(tmp_path / "missing.jpg")


def test_measure_shift_finds_known_shift():
    image = cv2.GaussianBlur(healthy_cells(1)[0], (9, 9), 0).astype(np.float32)
    assert np.allclose(measure_shift(np.roll(image, (3, -2), axis=(0, 1)), image), (-2, 3), atol=0.1)


def test_median_filter_removes_isolated_noise():
    image = np.full((IMAGE_SIZE, IMAGE_SIZE), 150, dtype=np.uint8)
    noisy = image.copy()
    noisy[10:-10:20, 10:-10:20] = 0
    assert np.array_equal(median_filter(noisy), image)


# --- features and models ----------------------------------------------------

def test_feature_matrix_shape_and_values():
    features = extract_features(healthy_cells(5))
    assert features.shape == (5, N_GLOBAL + GRID * GRID * N_ZONE) and np.isfinite(features).all()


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


def test_strip_filter_keeps_only_thin_vertical_strips():
    image = np.full((IMAGE_SIZE, IMAGE_SIZE), 200, dtype=np.uint8)
    image[20:50, 40:44] = 150                               # strip: kept
    image[100:104, 40:70] = image[150:190, 100:140] = 150   # horizontal bar and large dark area: removed
    expected = np.zeros_like(image)
    expected[20:50, 40:44] = 50
    assert np.array_equal(strip_filter(image), expected)


def test_strip_alarm_finds_strips_and_large_defects():
    train, healthy = extract_features(healthy_cells(150)), extract_features(healthy_cells(20, seed=1))
    model = StripAlarm(build_one_class_svm()).fit(train)
    highest_healthy = anomaly_scores(model, healthy).max()
    for add_defect in (with_strip, with_dark_blob):
        assert anomaly_scores(model, extract_features(add_defect(healthy_cells(20, seed=2)))).min() > highest_healthy


def test_sift_histograms_are_normalised():
    descriptors = [dense_sift_descriptors(image) for image in healthy_cells(3)]
    vocabulary = MiniBatchKMeans(n_clusters=8, n_init=1, random_state=0).fit(np.concatenate(descriptors))
    histograms = bovw_histograms(descriptors, vocabulary)
    assert histograms.shape == (3, 8) and np.allclose((histograms ** 2).sum(axis=1), 1)


# --- evaluation -------------------------------------------------------------

def test_thresholds_and_metrics_on_separable_scores():
    labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
    scores = np.r_[np.linspace(0, 1, 50), np.linspace(2, 3, 50)]
    for threshold in (youden_threshold(labels, scores), f1_optimal_threshold(labels, scores)):
        metrics = compute_metrics(labels, scores, threshold)
        assert metrics["f1"] == 1 and metrics["fp"] == 0 and metrics["fn"] == 0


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


@pytest.mark.skipif(not (FEATURES_DIR / "splits_features.npy").is_file(), reason="needs dataset")
def test_saved_model_reproduces_reported_test_metrics():
    splits = load_splits()
    features = np.load(FEATURES_DIR / "splits_features.npy", mmap_mode="r")
    test = (splits["split"] == "test").to_numpy()
    config = json.loads((MODELS_DIR / "final_model.json").read_text(encoding="utf-8"))
    scores = anomaly_scores(joblib.load(MODELS_DIR / "final_model.joblib"), features[test])
    metrics = compute_metrics(splits.loc[test, "label"].to_numpy().astype(int), scores, config["threshold"])
    reported = json.loads((METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    assert np.isclose(metrics["roc_auc"], reported["roc_auc"]) and metrics["tp"] == reported["tp"]
