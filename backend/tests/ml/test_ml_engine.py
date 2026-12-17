"""End-to-end ML engine tests on synthetic data: train → evaluate → export → ONNX inference."""
from __future__ import annotations

import importlib.util
import json
import zipfile

import numpy as np
import pytest

from app.ml.contracts import ConsoleReporter, JobCancelled, RunWorkspace
from app.ml.engine import TrainingEngine
from app.ml.exporters.manifest import manifest_base
from tests.synthetic import anomaly_snapshot, classification_snapshot, segmentation_snapshot

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def engine():
    return TrainingEngine()


def _base(task: str, arch: str) -> dict:
    return manifest_base(model_id="m1", model_version=1, name=arch, task=task, framework="pytorch", architecture=arch)


def test_classification_train_eval_export(engine, tmp_path):
    ds = classification_snapshot(tmp_path / "data")
    rep = ConsoleReporter()
    result = engine.train(job_id="j1", family="classification", architecture="tiny_cnn",
                          params={"epochs": 4, "image_size": 32, "batch_size": 8, "num_workers": 0},
                          dataset=ds, workspace=RunWorkspace(tmp_path / "run"), device="cpu", reporter=rep)
    assert result.outcome.checkpoint_path.exists()
    assert result.evaluation is not None and result.evaluation.split == "test"
    assert result.evaluation.metrics["accuracy"] >= 0.75  # trivially separable colors
    assert any(h.get("phase") == "epoch" for h in rep.history)
    assert (tmp_path / "run" / "config.json").exists() and (tmp_path / "run" / "metrics.json").exists()

    formats = ["onnx", "pytorch_state_dict"] + (["torchscript"] if hasattr(torch.jit, "trace") else [])
    for fmt in formats:
        out = tmp_path / "exports" / fmt
        res, bundle = engine.export(family="classification", architecture="tiny_cnn", fmt=fmt,
                                    checkpoint_path=result.outcome.checkpoint_path,
                                    model_meta=result.outcome.model_meta, params=result.config, output_dir=out,
                                    manifest_base=_base("classification", "tiny_cnn"))
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["export_format"] == fmt and manifest["classes"] == ["red", "blue"]
        assert all(c["passed"] for c in res.validation["checks"])
        assert "manifest.json" in zipfile.ZipFile(bundle).namelist()

    sess = ort.InferenceSession(str(tmp_path / "exports" / "onnx" / "model.onnx"))
    logits = sess.run(None, {"images": np.random.rand(3, 3, 32, 32).astype(np.float32)})[0]
    assert logits.shape == (3, 2)


def test_classification_cancellation(engine, tmp_path):
    ds = classification_snapshot(tmp_path / "data")
    with pytest.raises(JobCancelled):
        engine.train(job_id="j2", family="classification", architecture="tiny_cnn",
                     params={"epochs": 50, "image_size": 32, "num_workers": 0}, dataset=ds,
                     workspace=RunWorkspace(tmp_path / "run"), device="cpu",
                     reporter=ConsoleReporter(cancel_after_steps=3))


def test_feature_gaussian_anomaly(engine, tmp_path):
    ds = anomaly_snapshot(tmp_path / "data")
    result = engine.train(job_id="j3", family="anomaly", architecture="feature_gaussian",
                          params={"image_size": 64, "pretrained": False, "batch_size": 8},
                          dataset=ds, workspace=RunWorkspace(tmp_path / "run"), device="cpu",
                          reporter=ConsoleReporter())
    ev = result.evaluation
    assert ev is not None and "image_auroc" in ev.metrics and ev.metrics["image_auroc"] > 0.7
    res, _ = engine.export(family="anomaly", architecture="feature_gaussian", fmt="onnx",
                           checkpoint_path=result.outcome.checkpoint_path, model_meta=result.outcome.model_meta,
                           params=result.config, output_dir=tmp_path / "exp",
                           manifest_base=_base("anomaly", "feature_gaussian"))
    m = res.manifest
    assert m["postprocessing"]["type"] == "anomaly"
    assert m["postprocessing"]["params"]["normalization"]["method"] == "min_max"
    assert {o["kind"] for o in m["outputs"]} == {"anomaly_map", "anomaly_score"}


def test_unet_segmentation(engine, tmp_path):
    ds = segmentation_snapshot(tmp_path / "data")
    result = engine.train(job_id="j4", family="segmentation", architecture="unet",
                          params={"epochs": 3, "image_size": 48, "batch_size": 4, "num_workers": 0},
                          dataset=ds, workspace=RunWorkspace(tmp_path / "run"), device="cpu",
                          reporter=ConsoleReporter())
    assert "mean_iou" in result.evaluation.metrics
    res, _ = engine.export(family="segmentation", architecture="unet", fmt="onnx",
                           checkpoint_path=result.outcome.checkpoint_path, model_meta=result.outcome.model_meta,
                           params=result.config, output_dir=tmp_path / "exp",
                           manifest_base=_base("segmentation", "unet"))
    assert res.manifest["outputs"][0]["kind"] == "segmentation_logits"


def test_invalid_dataset_rejected(engine, tmp_path):
    from app.core.exceptions import ValidationFailed

    ds = classification_snapshot(tmp_path / "data", per_class=1)
    ds.classes = ds.classes[:1]
    with pytest.raises(ValidationFailed):
        engine.train(job_id="j5", family="classification", architecture="tiny_cnn", params={}, dataset=ds,
                     workspace=RunWorkspace(tmp_path / "run"), device="cpu", reporter=ConsoleReporter())


@pytest.mark.skipif(importlib.util.find_spec("anomalib") is None, reason="anomalib not installed")
def test_anomalib_padim_train_and_export(engine, tmp_path):
    ds = anomaly_snapshot(tmp_path / "data", normals=12, anomalies=4)
    result = engine.train(job_id="j6", family="anomaly", architecture="padim",
                          params={"image_size": 64, "batch_size": 4, "pre_trained": False, "num_workers": 0},
                          dataset=ds, workspace=RunWorkspace(tmp_path / "run"), device="cpu",
                          reporter=ConsoleReporter())
    assert result.outcome.checkpoint_path.exists()
    assert any("AUROC" in k for k in result.evaluation.metrics), result.evaluation.metrics
    res, _ = engine.export(family="anomaly", architecture="padim", fmt="onnx",
                           checkpoint_path=result.outcome.checkpoint_path, model_meta=result.outcome.model_meta,
                           params=result.config, output_dir=tmp_path / "exp",
                           manifest_base={**_base("anomaly", "padim"), "framework": "anomalib"})
    kinds = {o["kind"] for o in res.manifest["outputs"]}
    assert "anomaly_score" in kinds and "anomaly_map" in kinds
    sess = ort.InferenceSession(str(tmp_path / "exp" / "model.onnx"))
    inp = res.manifest["input"]
    h, w = inp["shape"][2], inp["shape"][3]
    outs = sess.run(None, {inp["name"]: np.random.rand(1, 3, h, w).astype(np.float32)})
    assert len(outs) == len(res.manifest["outputs"])
