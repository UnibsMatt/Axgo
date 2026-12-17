from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from conftest import base_manifest
from vision_runtime import ManifestError, load_manifest, parse_manifest
from vision_runtime.manifest import bundled_schema, validate_manifest_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_SCHEMA = REPO_ROOT / "shared" / "schemas" / "model-manifest.schema.json"
PACKAGE_SCHEMA = REPO_ROOT / "runtime" / "src" / "vision_runtime" / "schemas" / "model-manifest.schema.json"


def test_valid_manifest_parses():
    m = parse_manifest(base_manifest())
    assert m.task == "classification"
    assert m.input.dynamic_batch is True and m.input.batch_size is None
    assert m.preprocessing.resize == (8, 8)
    assert m.classes == ("red", "green", "blue")
    assert m.output_by_kind("logits").name == "logits"


def test_example_from_requirements_is_valid():
    example = {
        "manifest_version": "1.0", "model_id": "model_001", "model_version": "1", "task": "classification",
        "framework": "pytorch", "architecture": "resnet18", "export_format": "onnx", "model_file": "model.onnx",
        "input": {"name": "images", "shape": [1, 3, 224, 224], "dtype": "float32", "color_space": "RGB"},
        "preprocessing": {"resize": [224, 224], "normalization": {"mean": [0.485, 0.456, 0.406],
                                                                  "std": [0.229, 0.224, 0.225]}},
        "outputs": [{"name": "logits", "kind": "logits"}],
        "postprocessing": {"type": "softmax"}, "classes": ["normal", "defective"],
        "runtime": {"backend": "onnxruntime"},
    }
    m = parse_manifest(example)
    assert m.input.batch_size == 1 and not m.input.dynamic_batch


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d.pop("model_file"), "model_file: is required"),
        (lambda d: d.update(task="detection"), "task: must be one of"),
        (lambda d: d["input"].update(shape=[3, 224, 224]), "input.shape"),
        (lambda d: d["input"].update(dtype="int64"), "input.dtype"),
        (lambda d: d["preprocessing"].update(resize=[224]), "preprocessing.resize"),
        (lambda d: d["preprocessing"].update(normalization={"mean": [0.5], "std": [0]}), "std"),
        (lambda d: d.update(outputs=[]), "outputs"),
        (lambda d: d.update(outputs=[{"name": "x", "kind": "boxes"}]), "outputs[0].kind"),
        (lambda d: d["postprocessing"].update(type="nms"), "postprocessing.type"),
        (lambda d: d["runtime"].update(backend="tensorflow"), "runtime.backend"),
        (lambda d: d.update(unexpected=1), "unexpected: unknown property"),
        (lambda d: d.update(export_format="tflite"), "export_format"),
    ],
)
def test_invalid_manifests_are_rejected(mutate, fragment):
    data = copy.deepcopy(base_manifest())
    mutate(data)
    errors = validate_manifest_dict(data)
    assert any(fragment in e for e in errors), errors
    with pytest.raises(ManifestError):
        parse_manifest(data)


def test_unsupported_major_version_has_clear_message():
    with pytest.raises(ManifestError, match="Unsupported manifest_version '2.0'"):
        parse_manifest(base_manifest(manifest_version="2.0"))


def test_minor_versions_are_accepted():
    assert parse_manifest(base_manifest(manifest_version="1.3")).manifest_version == "1.3"


def test_extra_postprocessing_keys_land_in_params():
    m = parse_manifest(base_manifest(postprocessing={"type": "softmax", "temperature": 2.0, "params": {"a": 1}}))
    assert m.postprocessing.params == {"a": 1, "temperature": 2.0}


def test_load_manifest_errors(tmp_path):
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "missing.json")
    bad = tmp_path / "manifest.json"
    bad.write_text("{not json")
    with pytest.raises(ManifestError, match="not valid JSON"):
        load_manifest(bad)


def test_manual_validation_agrees_with_jsonschema():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(bundled_schema())
    good = base_manifest()
    assert not list(validator.iter_errors(good))
    assert validate_manifest_dict(good) == []
    bad = base_manifest(task="detection")
    assert list(validator.iter_errors(bad)) and validate_manifest_dict(bad)


@pytest.mark.skipif(not SHARED_SCHEMA.exists(), reason="shared schema not available (installed package)")
def test_bundled_schema_is_identical_to_shared_contract():
    assert PACKAGE_SCHEMA.read_bytes() == SHARED_SCHEMA.read_bytes()
    assert bundled_schema() == json.loads(SHARED_SCHEMA.read_text())
