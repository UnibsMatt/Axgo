"""Fixtures building tiny, deterministic exported model packages at test time (CPU only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

OPSET = 17


def _save_model(graph, path: Path) -> None:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def base_manifest(**overrides: Any) -> dict[str, Any]:
    manifest = {
        "manifest_version": "1.0",
        "model_id": "test-model",
        "model_version": "1",
        "name": "test",
        "task": "classification",
        "framework": "pytorch",
        "architecture": "toy",
        "export_format": "onnx",
        "model_file": "model.onnx",
        "input": {"name": "images", "shape": ["batch", 3, 8, 8], "dtype": "float32", "layout": "NCHW",
                  "color_space": "RGB", "dynamic_batch": True},
        "preprocessing": {"resize": [8, 8], "resize_mode": "stretch", "interpolation": "bilinear",
                          "scale": 1 / 255, "normalization": None},
        "outputs": [{"name": "logits", "kind": "logits"}],
        "postprocessing": {"type": "softmax"},
        "classes": ["red", "green", "blue"],
        "runtime": {"backend": "onnxruntime", "opset": OPSET},
    }
    manifest.update(overrides)
    return manifest


def write_package(directory: Path, manifest: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return directory


def build_classification_onnx(path: Path, num_classes: int = 3, size: int = 8) -> None:
    """logits = 10 * mean over pixels of each RGB channel (class i = dominant channel i)."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, size, size])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", num_classes])
    weight = np.eye(3, num_classes, dtype=np.float32) * 10.0
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "W"], ["logits"]),
    ]
    graph = helper.make_graph(nodes, "cls", [x], [y], [numpy_helper.from_array(weight, "W")])
    _save_model(graph, path)


def build_anomaly_onnx(path: Path, size: int = 16) -> None:
    """anomaly_map = channel mean; anomaly_score = max of map."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, size, size])
    amap = helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, ["batch", 1, size, size])
    score = helper.make_tensor_value_info("anomaly_score", TensorProto.FLOAT, ["batch"])
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["anomaly_map"], axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["anomaly_map"], ["anomaly_score"], axes=[1, 2, 3], keepdims=0),
    ]
    _save_model(helper.make_graph(nodes, "anomaly", [x], [amap, score]), path)


def build_anomalib_style_onnx(path: Path, size: int = 16) -> None:
    """Static batch 1, Anomalib-like output names, outputs already normalized to [0, 1]."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])
    outs = [
        helper.make_tensor_value_info("pred_score", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("pred_label", TensorProto.BOOL, [1]),
        helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, size, size]),
        helper.make_tensor_value_info("pred_mask", TensorProto.BOOL, [1, 1, size, size]),
    ]
    half = numpy_helper.from_array(np.array(0.5, dtype=np.float32), "half")
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["anomaly_map"], axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["anomaly_map"], ["pred_score"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("GreaterOrEqual", ["pred_score", "half"], ["pred_label"]),
        helper.make_node("GreaterOrEqual", ["anomaly_map", "half"], ["pred_mask"]),
    ]
    _save_model(helper.make_graph(nodes, "anomalib", [x], outs, [half]), path)


def build_segmentation_onnx(path: Path, size: int = 8) -> None:
    """logits[c] = 10 * channel c  → per-pixel argmax = dominant channel."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, size, size])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3, size, size])
    ten = numpy_helper.from_array(np.array(10.0, dtype=np.float32), "ten")
    nodes = [helper.make_node("Mul", ["images", "ten"], ["logits"])]
    _save_model(helper.make_graph(nodes, "seg", [x], [y], [ten]), path)


def solid(color: tuple[int, int, int], size: tuple[int, int] = (20, 30)) -> Image.Image:
    """PIL image of size (width, height)."""
    return Image.new("RGB", size, color)


@pytest.fixture
def classification_pkg(tmp_path: Path) -> Path:
    pkg = write_package(tmp_path / "cls", base_manifest())
    build_classification_onnx(pkg / "model.onnx")
    return pkg


@pytest.fixture
def anomaly_pkg(tmp_path: Path) -> Path:
    manifest = base_manifest(
        task="anomaly", architecture="feature_gaussian", classes=[],
        input={"name": "images", "shape": ["batch", 3, 16, 16], "dtype": "float32", "color_space": "RGB",
               "dynamic_batch": True},
        preprocessing={"resize": [16, 16], "scale": 1 / 255, "normalization": None},
        outputs=[{"name": "anomaly_map", "kind": "anomaly_map"}, {"name": "anomaly_score", "kind": "anomaly_score"}],
        postprocessing={"type": "anomaly", "threshold": 0.5,
                        "params": {"normalization": {"method": "min_max", "score_min": 0.2, "score_max": 0.8,
                                                     "map_min": 0.2, "map_max": 0.8},
                                   "pixel_threshold": 0.5}},
    )
    pkg = write_package(tmp_path / "anomaly", manifest)
    build_anomaly_onnx(pkg / "model.onnx")
    return pkg


@pytest.fixture
def anomalib_pkg(tmp_path: Path) -> Path:
    manifest = base_manifest(
        task="anomaly", framework="anomalib", architecture="padim", classes=[],
        input={"name": "input", "shape": [1, 3, 16, 16], "dtype": "float32", "color_space": "RGB",
               "dynamic_batch": False},
        preprocessing={"resize": [16, 16], "scale": 1 / 255, "normalization": None},
        outputs=[{"name": "pred_score", "kind": "anomaly_score"}, {"name": "pred_label", "kind": "anomaly_label"},
                 {"name": "anomaly_map", "kind": "anomaly_map"}, {"name": "pred_mask", "kind": "anomaly_mask"}],
        postprocessing={"type": "anomaly", "threshold": 0.5, "params": {"normalization": {"method": "none"}}},
    )
    pkg = write_package(tmp_path / "anomalib", manifest)
    build_anomalib_style_onnx(pkg / "model.onnx")
    return pkg


@pytest.fixture
def segmentation_pkg(tmp_path: Path) -> Path:
    manifest = base_manifest(
        task="segmentation", architecture="unet",
        outputs=[{"name": "logits", "kind": "segmentation_logits"}],
        postprocessing={"type": "segmentation_argmax"},
        classes=["red", "green", "blue"],
    )
    pkg = write_package(tmp_path / "seg", manifest)
    build_segmentation_onnx(pkg / "model.onnx")
    return pkg
