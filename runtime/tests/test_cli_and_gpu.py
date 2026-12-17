from __future__ import annotations

import json

import pytest

from conftest import solid
from vision_runtime import VisionModel
from vision_runtime.cli import main


def test_cli_predict_json(classification_pkg, tmp_path, capsys):
    img = tmp_path / "red.png"
    solid((240, 0, 0)).save(img)
    assert main(["predict", str(classification_pkg), str(img), "--device", "cpu", "--json",
                 "--save-overlay", str(tmp_path / "viz")]) == 0
    line = json.loads(capsys.readouterr().out.strip())
    assert line["predictions"][0]["class_name"] == "red"
    assert (tmp_path / "viz" / "red_overlay.png").exists()


def test_cli_info_and_errors(classification_pkg, tmp_path, capsys):
    assert main(["info", str(classification_pkg)]) == 0
    assert json.loads(capsys.readouterr().out)["task"] == "classification"
    assert main(["predict", str(tmp_path / "missing"), "x.png"]) == 2
    assert "error:" in capsys.readouterr().err


def _has_cuda_provider() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda_provider(), reason="CUDAExecutionProvider not available")
def test_gpu_inference(classification_pkg):
    model = VisionModel.load(classification_pkg, device="cuda")
    assert model.device.startswith("cuda")
    assert model.predict(solid((240, 0, 0))).label == "red"
