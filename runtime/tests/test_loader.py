from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from conftest import solid
from vision_runtime import ManifestError, ModelLoadError, VisionModel
from vision_runtime.loader import extract_zip, open_package


def _zip_dir(src: Path, dest: Path, prefix: str = "") -> Path:
    with zipfile.ZipFile(dest, "w") as zf:
        for f in src.iterdir():
            zf.write(f, f"{prefix}{f.name}")
    return dest


def test_load_directory_and_manifest_path(classification_pkg):
    m1 = VisionModel.load(classification_pkg, device="cpu")
    m2 = VisionModel.load(classification_pkg / "manifest.json", device="cpu")
    assert m1.task == m2.task == "classification"
    assert m1.class_names == ["red", "green", "blue"]
    assert "VisionModel(task='classification'" in repr(m1)


def test_load_zip_at_root(classification_pkg, tmp_path):
    archive = _zip_dir(classification_pkg, tmp_path / "bundle.zip")
    model = VisionModel.load(archive, device="cpu")
    assert model.predict(solid((250, 0, 0))).label == "red"


def test_load_zip_with_single_top_folder(classification_pkg, tmp_path):
    archive = _zip_dir(classification_pkg, tmp_path / "bundle.zip", prefix="resnet18_v1/")
    model = VisionModel.load(archive, device="cpu")
    assert model.predict(solid((0, 0, 250))).label == "blue"


def test_zip_slip_is_rejected(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", "{}")
        zf.writestr("../../escape.txt", "pwned")
    with pytest.raises(ModelLoadError, match="Unsafe path"):
        extract_zip(archive, tmp_path / "out")
    assert not (tmp_path.parent / "escape.txt").exists()


def test_absolute_path_in_zip_is_rejected(tmp_path):
    archive = tmp_path / "evil.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("/etc/evil", "x")
    archive.write_bytes(buf.getvalue())
    with pytest.raises(ModelLoadError):
        extract_zip(archive, tmp_path / "out")


def test_missing_model_file(classification_pkg):
    (classification_pkg / "model.onnx").unlink()
    with pytest.raises(ModelLoadError, match="missing"):
        open_package(classification_pkg)


def test_model_file_escaping_package(classification_pkg):
    manifest = json.loads((classification_pkg / "manifest.json").read_text())
    manifest["model_file"] = "../model.onnx"
    (classification_pkg / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelLoadError):
        open_package(classification_pkg)


def test_no_manifest(tmp_path):
    (tmp_path / "pkg").mkdir()
    with pytest.raises(ModelLoadError, match="No manifest.json"):
        open_package(tmp_path / "pkg")


def test_invalid_manifest_surfaces_manifest_error(classification_pkg):
    manifest = json.loads((classification_pkg / "manifest.json").read_text())
    manifest["task"] = "detection"
    (classification_pkg / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ManifestError):
        VisionModel.load(classification_pkg)


def test_output_name_mismatch_is_detected(classification_pkg):
    manifest = json.loads((classification_pkg / "manifest.json").read_text())
    manifest["outputs"] = [{"name": "scores", "kind": "logits"}]
    (classification_pkg / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelLoadError, match="not produced"):
        VisionModel.load(classification_pkg, device="cpu")


def test_not_a_model_path(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hello")
    with pytest.raises(ModelLoadError):
        VisionModel.load(f)
    with pytest.raises(ModelLoadError, match="does not exist"):
        VisionModel.load(tmp_path / "nope")


def test_metadata_json_is_exposed(classification_pkg):
    (classification_pkg / "metadata.json").write_text(json.dumps({"metrics": {"accuracy": 0.9}}))
    model = VisionModel.load(classification_pkg, device="cpu")
    assert model.metadata["package_metadata"]["metrics"]["accuracy"] == 0.9
    assert model.metadata["architecture"] == "toy"
    shutil.rmtree(classification_pkg)
