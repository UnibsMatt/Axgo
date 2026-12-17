from __future__ import annotations

import json

import pytest

from conftest import base_manifest, solid
from vision_runtime import BackendUnavailableError, UnsupportedModelError, VisionModel, parse_manifest
from vision_runtime.backends import ONNXRuntimeBackend, PyTorchBackend, available_backends, select_backend
from vision_runtime.backends import onnx as onnx_backend


def test_available_backends_reports_onnx():
    assert available_backends()["onnxruntime"] is True


def test_selection_follows_manifest():
    m = parse_manifest(base_manifest())
    assert isinstance(select_backend(m), ONNXRuntimeBackend)
    ts = parse_manifest(base_manifest(export_format="torchscript", model_file="model.pt",
                                      runtime={"backend": "pytorch"}))
    if PyTorchBackend.available():
        assert isinstance(select_backend(ts), PyTorchBackend)


def test_preferred_backend_incompatible_format():
    m = parse_manifest(base_manifest())
    with pytest.raises(UnsupportedModelError):
        select_backend(m, preferred="pytorch")
    with pytest.raises(BackendUnavailableError, match="Unknown backend"):
        select_backend(m, preferred="tensorrt")


def test_missing_backend_names_the_extra(monkeypatch):
    monkeypatch.setattr(ONNXRuntimeBackend, "available", classmethod(lambda cls: False))
    m = parse_manifest(base_manifest())
    with pytest.raises(BackendUnavailableError, match=r"vision-runtime\[onnx\]"):
        select_backend(m)


def test_missing_torch_names_the_extra(monkeypatch):
    monkeypatch.setattr(PyTorchBackend, "available", classmethod(lambda cls: False))
    m = parse_manifest(base_manifest(export_format="torchscript", model_file="model.pt",
                                     runtime={"backend": "pytorch"}))
    with pytest.raises(BackendUnavailableError, match=r"vision-runtime\[pytorch\]"):
        select_backend(m)


def test_provider_resolution(monkeypatch):
    monkeypatch.setattr(onnx_backend, "available_providers", lambda: ["CPUExecutionProvider"])
    assert onnx_backend.resolve_providers("auto") == (["CPUExecutionProvider"], "cpu")
    assert onnx_backend.resolve_providers("cpu") == (["CPUExecutionProvider"], "cpu")
    with pytest.raises(BackendUnavailableError, match=r"vision-runtime\[onnx-gpu\]"):
        onnx_backend.resolve_providers("cuda")
    with pytest.raises(BackendUnavailableError, match="not available"):
        onnx_backend.resolve_providers("auto", providers=["CUDAExecutionProvider"])
    with pytest.raises(BackendUnavailableError, match="Unknown device"):
        onnx_backend.resolve_providers("tpu")

    monkeypatch.setattr(onnx_backend, "available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert onnx_backend.resolve_providers("auto") == (["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda:0")
    providers, device = onnx_backend.resolve_providers("cuda:1")
    assert device == "cuda:1" and providers[0] == ("CUDAExecutionProvider", {"device_id": 1})
    assert onnx_backend.resolve_providers("auto", providers=["CPUExecutionProvider"]) == (["CPUExecutionProvider"], "cpu")


def test_cuda_request_without_gpu_gives_clear_error(classification_pkg, monkeypatch):
    monkeypatch.setattr(onnx_backend, "available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(BackendUnavailableError, match="CUDAExecutionProvider"):
        VisionModel.load(classification_pkg, device="cuda")


def test_explicit_providers_and_device_switch(classification_pkg):
    model = VisionModel.load(classification_pkg, providers=["CPUExecutionProvider"])
    assert model.device == "cpu"
    assert model.backend.info()["providers"] == ["CPUExecutionProvider"]
    result = model.predict(solid((240, 0, 0)), device="cpu")
    assert result.label == "red"
    assert model.to("auto").device in ("cpu", "cuda:0")


def test_unknown_postprocessor(classification_pkg):
    manifest = json.loads((classification_pkg / "manifest.json").read_text())
    manifest["postprocessing"]["type"] = "identity"
    (classification_pkg / "manifest.json").write_text(json.dumps(manifest))
    # identity is valid: logits are reported as-is
    model = VisionModel.load(classification_pkg, device="cpu")
    assert model.predict(solid((255, 0, 0))).confidence == pytest.approx(10.0, rel=1e-3)
