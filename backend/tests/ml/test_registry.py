from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from app.core.exceptions import NotFoundError, ValidationFailed
from app.ml.contracts import DatasetRequirements, ModelAdapter, ModelFamily, ModelInfo, TensorSpec
from app.ml.registry import ModelRegistry, get_registry

BACKEND = Path(__file__).resolve().parents[2]


def test_builtin_models_discovered():
    reg = get_registry().discover()
    keys = {a.info.key for a in reg.list()}
    for key in ("classification/resnet18", "classification/resnet50", "classification/efficientnet_b0",
                "classification/mobilenet_v3_large", "classification/tiny_cnn", "anomaly/patchcore",
                "anomaly/padim", "anomaly/efficient_ad", "anomaly/draem", "anomaly/feature_gaussian",
                "segmentation/unet", "segmentation/deeplabv3_resnet50"):
        assert key in keys
    assert not reg.load_errors


def test_describe_exposes_schema_and_capabilities():
    desc = get_registry().discover().get("classification", "resnet18").describe()
    assert desc["config_schema"]["properties"]["learning_rate"]["exclusiveMinimum"] == 0
    assert desc["default_config"]["epochs"] == 20
    assert "onnx" in desc["export_formats"]
    assert desc["dataset_requirements"]["min_classes"] == 2
    tiny = get_registry().get("classification", "tiny_cnn").default_config()
    assert tiny["image_size"] == 64 and tiny["pretrained"] is False


def test_config_validation_errors():
    adapter = get_registry().discover().get("classification", "resnet18")
    with pytest.raises(ValidationFailed) as err:
        adapter.validate_config({"learning_rate": -1, "optimizer": "nope"})
    assert len(err.value.details) == 2


def test_custom_plugin_registration_without_core_changes():
    class Cfg(BaseModel):
        depth: int = 3

    class MyAdapter(ModelAdapter):
        info = ModelInfo(family=ModelFamily.CLASSIFICATION, name="my_net", display_name="My Net", framework="custom",
                         dataset_requirements=DatasetRequirements(task=ModelFamily.CLASSIFICATION),
                         input_spec=TensorSpec(name="x", shape=[1, 3, 8, 8]))
        config_model = Cfg

        def create_trainer(self, config):
            raise NotImplementedError

    reg = ModelRegistry()
    reg.register(MyAdapter)
    assert reg.get("classification", "my_net") is MyAdapter
    with pytest.raises(NotFoundError):
        reg.get("classification", "missing")


def test_plugins_import_without_torch():
    """The API image has no torch: plugin discovery must not import heavy frameworks."""
    code = (
        "import sys; sys.modules['torch']=None; sys.modules['torchvision']=None; sys.modules['anomalib']=None\n"
        "from app.ml.registry import get_registry\n"
        "r=get_registry().discover(); assert not r.load_errors, r.load_errors\n"
        "d=[a.describe() for a in r.list()]; print(len(d))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert int(out.stdout.strip()) >= 12
