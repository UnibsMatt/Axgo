from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import base_manifest, solid, write_package
from vision_runtime import UnsupportedModelError, VisionModel

torch = pytest.importorskip("torch")


class _Toy(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3)) * 10.0


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="this PyTorch build has no TorchScript")
def test_torchscript_classification(tmp_path):
    pkg = write_package(tmp_path / "ts", base_manifest(export_format="torchscript", model_file="model.pt",
                                                       runtime={"backend": "pytorch"}))
    traced = torch.jit.trace(_Toy().eval(), torch.zeros(1, 3, 8, 8))
    traced.save(str(pkg / "model.pt"))
    model = VisionModel.load(pkg, device="cpu")
    assert model.backend.name == "pytorch"
    assert model.predict(solid((0, 250, 0))).label == "green"
    assert [r.label for r in model.predict_batch([solid((250, 0, 0)), solid((0, 0, 250))])] == ["red", "blue"]


def test_torch_onnx_export_matches_runtime(tmp_path):
    """A model exported with torch.onnx (as the platform does) loads and gives the same numbers."""
    pytest.importorskip("onnxruntime")
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                              torch.nn.Flatten(), torch.nn.Linear(4, 2)).eval()
    pkg = write_package(tmp_path / "onnx", base_manifest(
        architecture="tiny", classes=["a", "b"],
        preprocessing={"resize": [8, 8], "normalization": {"mean": [0.485, 0.456, 0.406],
                                                           "std": [0.229, 0.224, 0.225]}}))
    kwargs = dict(input_names=["images"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(net, torch.zeros(1, 3, 8, 8), str(pkg / "model.onnx"), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(net, torch.zeros(1, 3, 8, 8), str(pkg / "model.onnx"), **kwargs)
    model = VisionModel.load(pkg, device="cpu")
    img = (np.random.default_rng(0).random((8, 8, 3)) * 255).astype(np.uint8)
    result = model.predict(img)
    x = (torch.from_numpy(img).float().permute(2, 0, 1) / 255.0 - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) \
        / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    expected = torch.softmax(net(x[None]), 1)[0].detach().numpy()
    np.testing.assert_allclose(result.scores, expected, atol=1e-5)


def test_state_dict_torchvision_classifier(tmp_path):
    torchvision = pytest.importorskip("torchvision")
    net = torchvision.models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, 2)
    manifest = base_manifest(
        export_format="pytorch_state_dict", model_file="model_state_dict.pt", runtime={"backend": "pytorch"},
        architecture="resnet18", classes=["ok", "ko"],
        input={"name": "images", "shape": ["batch", 3, 32, 32], "dtype": "float32", "color_space": "RGB",
               "dynamic_batch": True},
        preprocessing={"resize": [32, 32], "normalization": None},
        extra={"builder": "classification", "architecture_kwargs": {"num_classes": 2, "dropout": 0.0}},
    )
    pkg = write_package(tmp_path / "sd", manifest)
    torch.save(net.state_dict(), pkg / "model_state_dict.pt")
    model = VisionModel.load(pkg, device="cpu")
    result = model.predict(solid((10, 200, 30), size=(40, 40)))
    expected = torch.softmax(net.eval()(torch.from_numpy(
        np.asarray(solid((10, 200, 30), size=(32, 32)), dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)), 1)[0]
    np.testing.assert_allclose(result.scores, expected.detach().numpy(), atol=1e-4)


def test_state_dict_unknown_builder(tmp_path):
    manifest = base_manifest(export_format="pytorch_state_dict", model_file="m.pt", runtime={"backend": "pytorch"},
                             extra={"builder": "segmentation"})
    pkg = write_package(tmp_path / "sd2", manifest)
    torch.save({}, pkg / "m.pt")
    with pytest.raises(UnsupportedModelError, match="ONNX or TorchScript"):
        VisionModel.load(pkg, device="cpu")
    manifest["extra"] = {"builder": "classification"}
    manifest["architecture"] = "tiny_cnn"
    (pkg / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(UnsupportedModelError, match="No state_dict builder"):
        VisionModel.load(pkg, device="cpu")


def test_torchscript_unavailable_gives_clear_error(tmp_path, monkeypatch):
    pkg = write_package(tmp_path / "ts2", base_manifest(export_format="torchscript", model_file="model.pt",
                                                        runtime={"backend": "pytorch"}))
    (pkg / "model.pt").write_bytes(b"x")
    monkeypatch.delattr(torch.jit, "load", raising=False)
    with pytest.raises(UnsupportedModelError, match="TorchScript"):
        VisionModel.load(pkg, device="cpu")
