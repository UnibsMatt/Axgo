from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from conftest import base_manifest
from vision_runtime import UnsupportedModelError, parse_manifest, visualization as viz
from vision_runtime.postprocessing import (
    anomaly_normalizers,
    get_postprocessor,
    min_max_normalize,
    register_postprocessor,
    registered_postprocessors,
    sigmoid,
    softmax,
)
from vision_runtime.preprocessing import Geometry, preprocess_image, resize_to_original
from vision_runtime.results import AnomalyResult, ClassificationResult, PredictionResult, SegmentationResult


def test_softmax_and_sigmoid_are_stable():
    x = np.array([1000.0, 1001.0, 999.0])
    p = softmax(x)
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)
    ref = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    np.testing.assert_allclose(p, ref, rtol=1e-6)
    s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0], atol=1e-6)


def test_min_max_normalization():
    np.testing.assert_allclose(min_max_normalize(np.array([0.0, 5.0, 10.0, 20.0]), 0, 10), [0, 0.5, 1, 1])
    np.testing.assert_allclose(min_max_normalize(np.array([1.0, 3.0]), 2, 2), [0, 1])
    score_n, map_n = anomaly_normalizers({"normalization": {"method": "min_max", "score_min": 0, "score_max": 4,
                                                            "map_min": 0, "map_max": 2}})
    assert float(score_n(np.float32(2))) == pytest.approx(0.5)
    assert float(map_n(np.float32(2))) == pytest.approx(1.0)
    with pytest.raises(UnsupportedModelError):
        anomaly_normalizers({"normalization": {"method": "zscore"}})


def test_registry_is_extensible():
    assert {"softmax", "sigmoid", "identity", "anomaly", "segmentation_argmax",
            "segmentation_sigmoid"} <= set(registered_postprocessors())

    @register_postprocessor("my_custom")
    def custom(outputs, manifest, geometry, options):
        return PredictionResult(task="classification", image_size=geometry.original_size)

    assert get_postprocessor("my_custom") is custom
    with pytest.raises(UnsupportedModelError):
        get_postprocessor("does-not-exist")


def test_preprocessing_normalization_and_layouts():
    m = parse_manifest(base_manifest(preprocessing={"resize": [4, 6], "normalization": {
        "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}}))
    tensor, geo = preprocess_image(np.full((10, 20, 3), 255, dtype=np.uint8), m)
    assert tensor.shape == (3, 4, 6) and tensor.dtype == np.float32
    np.testing.assert_allclose(tensor, 2.0, atol=1e-5)
    assert geo.original_size == (10, 20)

    nhwc = parse_manifest(base_manifest(input={"name": "images", "shape": [1, 8, 8, 3], "dtype": "uint8",
                                               "layout": "NHWC", "color_space": "BGR"}))
    t, _ = preprocess_image(np.full((8, 8, 3), (10, 20, 30), dtype=np.uint8), nhwc)
    assert t.shape == (8, 8, 3) and t.dtype == np.uint8 and tuple(t[0, 0]) == (30, 20, 10)


def test_letterbox_and_center_crop_geometry():
    letter = parse_manifest(base_manifest(preprocessing={"resize": [10, 10], "resize_mode": "letterbox"}))
    _, geo = preprocess_image(np.zeros((10, 20, 3), dtype=np.uint8), letter)
    assert geo.content_box == (2, 0, 5, 10) or geo.content_box[2] in (5, 6)
    full = resize_to_original(np.ones((10, 10), dtype=np.float32), geo)
    assert full.shape == (10, 20)

    crop = parse_manifest(base_manifest(preprocessing={"resize": [10, 10], "resize_mode": "center_crop"}))
    _, geo = preprocess_image(np.zeros((10, 20, 3), dtype=np.uint8), crop)
    back = resize_to_original(np.ones((10, 10), dtype=np.float32), geo)
    assert back.shape == (10, 20) and back[:, :4].sum() == 0 and back[:, 6:14].all()


def test_resize_to_original_handles_lower_resolution_maps():
    geo = Geometry(original_size=(30, 40), input_size=(16, 16))
    out = resize_to_original(np.ones((4, 4), dtype=np.float32), geo)
    assert out.shape == (30, 40)
    mask = resize_to_original(np.eye(4, dtype=np.int32), geo, nearest=True)
    assert mask.dtype == np.int32 and set(np.unique(mask)) == {0, 1}


def test_visualization_helpers():
    image = Image.new("RGB", (32, 24), (100, 100, 100))
    amap = np.linspace(0, 1, 24 * 32, dtype=np.float32).reshape(24, 32)
    heat = viz.anomaly_heatmap(amap)
    assert heat.size == (32, 24) and heat.mode == "RGB"
    np.testing.assert_array_equal(viz.jet_colormap(np.array([0.0]))[0], [0, 0, 127])

    result = AnomalyResult(anomaly_score=0.9, is_anomalous=True, anomaly_map=amap, predicted_mask=amap > 0.5,
                           image_size=(24, 32))
    over = viz.overlay_anomaly(image, result)
    assert over.size == (32, 24) and over.mode == "RGB"

    mask = np.zeros((24, 32), dtype=bool)
    mask[5:10, 5:10] = True
    arr = np.asarray(viz.overlay_mask(image, mask, color=(255, 0, 0), alpha=1.0))
    assert tuple(arr[7, 7]) == (255, 0, 0) and tuple(arr[0, 0]) == (100, 100, 100)

    seg = SegmentationResult(mask=np.tile(np.array([0, 1, 2, 2], dtype=np.int32), (24, 8)), classes=["bg", "a", "b"])
    s = np.asarray(viz.overlay_segmentation(image, seg, alpha=1.0))
    assert tuple(s[0, 0]) == (100, 100, 100) and tuple(s[0, 1]) != (100, 100, 100)

    cls = ClassificationResult(predictions=[], image_size=(24, 32))
    lab = viz.draw_classification_label(np.zeros((24, 32, 3), dtype=np.uint8), cls)
    assert lab.size == (32, 24)
