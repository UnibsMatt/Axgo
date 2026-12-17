"""End-to-end predictions for every task with real ONNX models."""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from conftest import build_classification_onnx, solid, write_package, base_manifest
from vision_runtime import (
    AnomalyResult,
    ClassificationResult,
    InputError,
    SegmentationResult,
    VisionModel,
)


# ---- classification -----------------------------------------------------------------------------
def test_classification_path_pil_numpy_bgr(classification_pkg, tmp_path):
    model = VisionModel.load(classification_pkg, device="cpu")
    path = tmp_path / "green.png"
    solid((0, 240, 0)).save(path)

    r_path = model.predict(str(path))
    assert isinstance(r_path, ClassificationResult)
    assert r_path.label == "green" and r_path.class_id == 1
    assert 0.99 < sum(p.confidence for p in r_path.predictions) < 1.01

    assert model.predict(solid((240, 0, 0))).label == "red"

    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    rgb[..., 2] = 240
    assert model.predict(rgb).label == "blue"
    # The same buffer interpreted as OpenCV BGR is red.
    assert model.predict(rgb, color_order="BGR").label == "red"
    # Float arrays in [0, 1]
    assert model.predict(rgb.astype(np.float32) / 255.0).label == "blue"


def test_classification_softmax_matches_numpy(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cpu")
    img = np.full((8, 8, 3), (100, 50, 25), dtype=np.uint8)
    result = model.predict(img)
    logits = 10 * np.array([100, 50, 25]) / 255.0
    expected = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    np.testing.assert_allclose(result.scores, expected, rtol=1e-4)
    assert [p.class_name for p in result.predictions] == ["red", "green", "blue"]


def test_top_k_override(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cpu")
    result = model.predict(solid((200, 100, 0)), top_k=2)
    assert len(result.predictions) == 2


def test_classification_to_dict(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cpu")
    d = model.predict(solid((240, 0, 0))).to_dict()
    assert d["task"] == "classification"
    assert d["predictions"][0] == {"class_id": 0, "class_name": "red", "confidence": pytest.approx(d["predictions"][0]["confidence"])}
    assert "scores" not in d
    json.dumps(model.predict(solid((240, 0, 0))).to_dict(include_arrays=True))


def test_multilabel_sigmoid(tmp_path):
    pkg = write_package(tmp_path / "ml", base_manifest(postprocessing={"type": "sigmoid", "threshold": 0.9}))
    build_classification_onnx(pkg / "model.onnx")
    model = VisionModel.load(pkg, device="cpu")
    result = model.predict(solid((255, 255, 0)))  # red and green high → sigmoid(10) ≈ 1
    assert result.multi_label
    assert {p.class_name for p in result.predictions} == {"red", "green"}
    assert model.predict(solid((255, 255, 0)), threshold=0.99999).predictions == []


def test_batch_prediction_dynamic(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cpu")
    images = [solid((240, 0, 0)), solid((0, 240, 0)), solid((0, 0, 240)), solid((240, 0, 0))]
    results = model.predict_batch(images=images)
    assert [r.label for r in results] == ["red", "green", "blue", "red"]
    assert [r.label for r in model.predict_batch(images, batch_size=3)] == ["red", "green", "blue", "red"]
    assert model.predict_batch([]) == []


def test_input_validation(classification_pkg, tmp_path):
    model = VisionModel.load(classification_pkg, device="cpu")
    with pytest.raises(InputError, match="not found"):
        model.predict(tmp_path / "missing.png")
    with pytest.raises(InputError):
        model.predict(np.zeros((4, 4, 5), dtype=np.uint8))
    with pytest.raises(InputError):
        model.predict(np.full((4, 4, 3), np.nan, dtype=np.float32))
    with pytest.raises(InputError):
        model.predict(12345)
    with pytest.raises(InputError, match="predict_batch"):
        model.predict([solid((1, 2, 3))])
    with pytest.raises(TypeError, match="Unknown prediction option"):
        model.predict(solid((1, 2, 3)), temperature=3)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(InputError, match="Cannot read image"):
        model.predict(bad)


def test_grayscale_and_rgba_inputs(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cpu")
    gray = model.predict(np.full((6, 6), 200, dtype=np.uint8))
    assert len(gray.predictions) == 3
    rgba = Image.new("RGBA", (6, 6), (0, 0, 255, 255))
    assert model.predict(rgba).label == "blue"


def test_warmup_and_metadata(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cpu", warmup=True)
    meta = model.metadata
    assert meta["task"] == "classification" and meta["backend"]["backend"] == "onnxruntime"
    assert model.input_spec.name == "images"


# ---- anomaly ------------------------------------------------------------------------------------
def test_anomaly_min_max_normalization(anomaly_pkg):
    model = VisionModel.load(anomaly_pkg, device="cpu")
    normal = model.predict(solid((0, 0, 0), size=(32, 24)))
    assert isinstance(normal, AnomalyResult)
    assert normal.anomaly_score == pytest.approx(0.0)
    assert not normal.is_anomalous

    anomalous = model.predict(solid((255, 255, 255), size=(32, 24)))
    assert anomalous.anomaly_score == pytest.approx(1.0)
    assert anomalous.is_anomalous
    # Maps and masks come back at the original resolution (H=24, W=32).
    assert anomalous.anomaly_map.shape == (24, 32) and anomalous.anomaly_map.dtype == np.float32
    assert anomalous.predicted_mask.shape == (24, 32) and anomalous.predicted_mask.dtype == np.bool_
    assert anomalous.predicted_mask.all()

    # raw mean intensity 0.5 → normalized (0.5-0.2)/0.6 = 0.5
    mid = model.predict(np.full((16, 16, 3), 0.5, dtype=np.float32))
    assert mid.raw_score == pytest.approx(0.5, abs=1e-2)
    assert mid.anomaly_score == pytest.approx(0.5, abs=2e-2)


def test_anomaly_localized_defect_and_threshold_override(anomaly_pkg):
    model = VisionModel.load(anomaly_pkg, device="cpu")
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:32, :32] = 255  # defect in the top-left quadrant
    result = model.predict(img)
    assert result.is_anomalous
    assert result.predicted_mask[:28, :28].all()
    assert not result.predicted_mask[40:, 40:].any()
    assert result.predicted_mask.mean() == pytest.approx(0.25, abs=0.06)
    # Raising the threshold flips the decision without reloading.
    assert not model.predict(np.full((16, 16, 3), 140, dtype=np.uint8), threshold=0.9).is_anomalous


def test_anomalib_style_static_batch(anomalib_pkg):
    model = VisionModel.load(anomalib_pkg, device="cpu")
    assert model.input_spec.batch_size == 1
    images = [solid((0, 0, 0)), solid((255, 255, 255)), solid((10, 10, 10))]
    results = model.predict_batch(images)
    assert [r.is_anomalous for r in results] == [False, True, False]
    assert results[1].anomaly_score == pytest.approx(1.0)
    assert results[1].predicted_mask.all() and results[1].predicted_mask.shape == (30, 20)
    d = results[1].to_dict()
    assert d["anomaly_map"] == {"shape": [30, 20], "dtype": "float32"}
    assert d["is_anomalous"] is True


# ---- segmentation -------------------------------------------------------------------------------
def test_segmentation_argmax(segmentation_pkg):
    model = VisionModel.load(segmentation_pkg, device="cpu")
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :20] = (250, 0, 0)
    img[:, 20:] = (0, 0, 250)
    result = model.predict(img)
    assert isinstance(result, SegmentationResult)
    assert result.mask.shape == (40, 40) and result.mask.dtype == np.int32
    assert (result.mask[:, :15] == 0).all() and (result.mask[:, 25:] == 2).all()
    assert result.present_classes == [0, 2]
    assert result.classes == ["red", "green", "blue"]
    assert len(result.scores) == 3
    assert result.to_dict()["mask"] == {"shape": [40, 40], "dtype": "int32"}


def test_segmentation_batch(segmentation_pkg):
    model = VisionModel.load(segmentation_pkg, device="cpu")
    results = model.predict_batch([solid((0, 250, 0)), solid((250, 0, 0))])
    assert (results[0].mask == 1).all() and (results[1].mask == 0).all()
