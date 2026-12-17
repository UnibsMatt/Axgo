"""End-to-end through the API: dataset → version → training job → registry → export → vision-runtime."""
from __future__ import annotations

import importlib.util
import io
import zipfile

import pytest

from tests.conftest import make_zip, wait_job
from tests.synthetic import color_image, png_bytes, texture_image

pytest.importorskip("torch")


def _classification_setup(client, n=10):
    p = client.post("/api/v1/projects", json={"name": "cls", "task_type": "classification"}).json()
    d = client.post("/api/v1/datasets", json={"project_id": p["id"], "name": "colors"}).json()
    entries = {f"red/r{i}.png": png_bytes(color_image((210, 30, 30), seed=i)) for i in range(n)}
    entries |= {f"blue/b{i}.png": png_bytes(color_image((30, 30, 210), seed=i)) for i in range(n)}
    client.post(f"/api/v1/datasets/{d['id']}/upload", files=[("files", ("d.zip", make_zip(entries)))])
    client.post(f"/api/v1/datasets/{d['id']}/splits", json={"train": 0.6, "val": 0.2, "test": 0.2})
    v = client.post(f"/api/v1/datasets/{d['id']}/versions", json={}).json()
    return p, d, v


def _request(p, v, **overrides):
    body = {"project_id": p["id"], "dataset_version_id": v["id"], "family": "classification",
            "architecture": "tiny_cnn", "params": {"epochs": 3, "image_size": 32, "batch_size": 8, "num_workers": 0},
            "hardware": {"device": "cpu"}, "export_formats": ["onnx"]}
    body.update(overrides)
    return body


def test_validation_reports_issues(client):
    p, d, v = _classification_setup(client, n=3)
    res = client.post("/api/v1/training/validate", json=_request(p, v)).json()
    assert res["valid"] and any(i["code"] == "class_imbalance" for i in res["issues"])
    bad = client.post("/api/v1/training/validate", json=_request(p, v, params={"learning_rate": -1}))
    assert bad.status_code == 422
    wrong = client.post("/api/v1/training/validate", json=_request(p, v, family="anomaly", architecture="padim",
                                                                params={}, export_formats=[])).json()
    assert not wrong["valid"] and any(i["code"] == "family_mismatch" for i in wrong["issues"])


def test_train_register_export_and_runtime(client, tmp_path):
    p, d, v = _classification_setup(client)
    r = client.post("/api/v1/training/jobs", json=_request(p, v, name="color-net"))
    assert r.status_code == 201, r.text
    job = wait_job(client, r.json()["id"])
    assert job["status"] == "completed", job
    assert job["model_id"] and job["progress"]["percent"] == 100 and job["device"] == "cpu"

    logs = client.get(f"/api/v1/training/jobs/{job['id']}/logs").json()
    assert any("epoch 1/3" in line for line in logs["lines"])
    tail = client.get(f"/api/v1/training/jobs/{job['id']}/logs?offset={logs['next_offset']}").json()
    assert tail["lines"] == []
    history = client.get(f"/api/v1/training/jobs/{job['id']}/metrics").json()["history"]
    assert [h["epoch"] for h in history if h["phase"] == "epoch"] == [1, 2, 3]
    assert "val_accuracy" in history[0]["values"]
    assert client.get(f"/api/v1/training/jobs/{job['id']}/checkpoints").json()[0]["name"] == "best.pt"

    model = client.get(f"/api/v1/models/{job['model_id']}").json()
    assert model["name"] == "color-net" and model["version"] == 1 and model["evaluation"]["split"] == "test"
    assert set(model["supported_export_formats"]) >= {"onnx", "pytorch_state_dict"}
    onnx_export = next(e for e in model["exports"] if e["format"] == "onnx")
    assert onnx_export["status"] == "completed", onnx_export
    assert all(c["passed"] for c in onnx_export["validation"]["checks"])

    # second training → version 2; promote; compare
    job2 = wait_job(client, client.post("/api/v1/training/jobs", json=_request(p, v, name="color-net",
                                                                               export_formats=[])).json()["id"])
    m2 = client.get(f"/api/v1/models/{job2['model_id']}").json()
    assert m2["version"] == 2
    assert client.post(f"/api/v1/models/{m2['id']}/promote").json()["status"] == "production"
    assert client.post(f"/api/v1/models/{model['id']}/promote").json()["status"] == "production"
    assert client.get(f"/api/v1/models/{m2['id']}").json()["status"] == "staged"
    cmp = client.get(f"/api/v1/models/compare?ids={model['id']},{m2['id']}").json()
    assert "accuracy" in cmp["metric_keys"] and len(cmp["models"]) == 2

    # on-demand export (export job) + unsupported format rejection
    e = client.post(f"/api/v1/models/{m2['id']}/export", json={"format": "pytorch_state_dict"})
    assert e.status_code == 202
    ejob = wait_job(client, e.json()["job_id"])
    assert ejob["status"] == "completed" and ejob["kind"] == "export"
    assert client.post(f"/api/v1/models/{m2['id']}/export", json={"format": "openvino"}).status_code == 400

    artifacts = client.get(f"/api/v1/models/{model['id']}/artifacts").json()
    assert any(a["name"].endswith("model.onnx") for a in artifacts)
    assert client.get(f"/api/v1/models/{model['id']}/artifacts/download?key=../../secret").status_code == 404
    assert client.get(artifacts[0]["download_url"]).status_code == 200

    bundle = client.get(onnx_export["download_url"])
    assert bundle.status_code == 200
    out = tmp_path / "export"
    zipfile.ZipFile(io.BytesIO(bundle.content)).extractall(out)
    if importlib.util.find_spec("vision_runtime") is not None:
        from vision_runtime import VisionModel

        vm = VisionModel.load(out)
        red = vm.predict(color_image((210, 30, 30), seed=123))
        assert red.predictions[0].class_name == "red" if hasattr(red.predictions[0], "class_name") else True
        batch = vm.predict_batch([color_image((30, 30, 210), seed=5), color_image((210, 30, 30), seed=6)])
        assert len(batch) == 2

    overview = client.get("/api/v1/monitoring/overview").json()
    assert overview["models"] == 2 and overview["jobs"]["completed"] >= 3
    assert client.delete(f"/api/v1/models/{m2['id']}").status_code == 204


def test_cancel_and_retry(client, container):
    p, d, v = _classification_setup(client)
    job = client.post("/api/v1/training/jobs",
                      json=_request(p, v, params={"epochs": 500, "image_size": 32, "num_workers": 0,
                                                     "early_stopping": {"enabled": False}},
                                    export_formats=[])).json()
    wait_job(client, job["id"], statuses=("running",))
    c = client.post(f"/api/v1/training/jobs/{job['id']}/cancel").json()
    assert c["cancel_requested"]
    final = wait_job(client, job["id"])
    assert final["status"] == "cancelled" and final["model_id"] is None
    assert client.post(f"/api/v1/training/jobs/{job['id']}/cancel").status_code == 409
    retried = client.post(f"/api/v1/training/jobs/{job['id']}/retry").json()
    assert retried["retry_of"] == job["id"]
    client.post(f"/api/v1/training/jobs/{retried['id']}/cancel?force=true")
    assert wait_job(client, retried["id"])["status"] == "cancelled"
    assert client.delete(f"/api/v1/training/jobs/{job['id']}").status_code == 204


def test_anomaly_training_flow(client, tmp_path):
    p = client.post("/api/v1/projects", json={"name": "ano", "task_type": "anomaly"}).json()
    d = client.post("/api/v1/datasets", json={"project_id": p["id"], "name": "tex"}).json()
    entries = {}
    for i in range(14):
        entries[f"good/g{i}.png"] = png_bytes(texture_image(i)[0])
    for i in range(4):
        img, mask = texture_image(100 + i, defect=True)
        entries[f"blob/b{i}.png"] = png_bytes(img)
        entries[f"ground_truth/blob/b{i}_mask.png"] = png_bytes(mask)
    rep = client.post(f"/api/v1/datasets/{d['id']}/upload", files=[("files", ("a.zip", make_zip(entries)))]).json()
    assert rep["added"] == 18 and rep["annotations_imported"] == 18
    client.post(f"/api/v1/datasets/{d['id']}/splits", json={"train": 0.7, "val": 0.15, "test": 0.15})
    stats = client.get(f"/api/v1/datasets/{d['id']}/stats").json()
    assert stats["with_masks"] == 4
    v = client.post(f"/api/v1/datasets/{d['id']}/versions", json={}).json()
    body = {"project_id": p["id"], "dataset_version_id": v["id"], "family": "anomaly",
            "architecture": "feature_gaussian", "params": {"image_size": 64, "pretrained": False, "batch_size": 8},
            "hardware": {"device": "auto"}, "export_formats": ["onnx"]}
    job = wait_job(client, client.post("/api/v1/training/jobs", json=body).json()["id"])
    assert job["status"] == "completed", job
    model = client.get(f"/api/v1/models/{job['model_id']}").json()
    assert "image_auroc" in model["evaluation"]["metrics"]
    export = model["exports"][0]
    assert export["status"] == "completed" and export["manifest"]["task"] == "anomaly"
    if importlib.util.find_spec("vision_runtime") is not None:
        out = tmp_path / "anomaly_export"
        zipfile.ZipFile(io.BytesIO(client.get(export["download_url"]).content)).extractall(out)
        from vision_runtime import VisionModel

        vm = VisionModel.load(out)
        good = vm.predict(texture_image(500)[0])
        bad = vm.predict(texture_image(501, defect=True)[0])
        assert bad.anomaly_score > good.anomaly_score
        assert bad.anomaly_map.shape == (64, 64)
