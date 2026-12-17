from __future__ import annotations

import io

import numpy as np
from PIL import Image

from tests.conftest import make_zip
from tests.synthetic import color_image, png_bytes, texture_image


def _project(client, task="classification", **kw):
    r = client.post("/api/v1/projects", json={"name": f"p-{task}", "task_type": task, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def _dataset(client, project_id):
    r = client.post("/api/v1/datasets", json={"project_id": project_id, "name": "ds"})
    assert r.status_code == 201, r.text
    return r.json()


def test_health_hardware_registry(client):
    h = client.get("/api/v1/health").json()
    assert h["status"] == "ok" and h["database"] == "ok" and h["queue"] == "inline"
    hw = client.get("/api/v1/hardware").json()
    assert "cpu" in hw["api"] and hw["summary"]["device_options"][:2] == ["auto", "cpu"]
    assert hw["workers"] and hw["workers"][0]["plugins"]["classification/tiny_cnn"]["available"]
    reg = client.get("/api/v1/models/registry?family=anomaly").json()
    names = {m["name"] for m in reg}
    assert {"patchcore", "padim", "efficient_ad", "draem", "feature_gaussian"} <= names
    assert all("config_schema" in m and "availability" in m for m in reg)
    assert client.get("/api/v1/monitoring/system").json()["queue"]["backend"] == "inline"
    assert client.get("/api/v1/monitoring/overview").json()["projects"] == 0
    assert "gpus" in client.get("/api/v1/monitoring/gpu").json()
    assert client.get("/openapi.json").status_code == 200


def test_errors_use_standard_envelope(client):
    r = client.get("/api/v1/projects/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    r = client.post("/api/v1/projects", json={"name": "", "task_type": "classification"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_failed"


def test_api_key_enforced(container, client):
    container.settings.api_key = "secret"
    try:
        assert client.get("/api/v1/projects").status_code == 401
        assert client.get("/api/v1/projects", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.get("/api/v1/projects?api_key=secret").status_code == 200
    finally:
        container.settings.api_key = None


def test_project_and_class_crud(client):
    p = _project(client)
    c1 = client.post(f"/api/v1/projects/{p['id']}/classes", json={"name": "cat"}).json()
    c2 = client.post(f"/api/v1/projects/{p['id']}/classes", json={"name": "dog", "color": "#112233"}).json()
    assert (c1["index"], c2["index"], c2["color"]) == (0, 1, "#112233")
    assert client.post(f"/api/v1/projects/{p['id']}/classes", json={"name": "cat"}).status_code == 409
    assert client.patch(f"/api/v1/classes/{c1['id']}", json={"name": "kitty"}).json()["name"] == "kitty"
    assert client.delete(f"/api/v1/classes/{c2['id']}").status_code == 204
    assert len(client.get(f"/api/v1/projects/{p['id']}/classes").json()) == 1
    seg = _project(client, "segmentation")
    assert client.get(f"/api/v1/projects/{seg['id']}/classes").json()[0]["name"] == "background"
    assert client.patch(f"/api/v1/projects/{p['id']}", json={"multi_label": True}).json()["multi_label"] is True
    assert client.delete(f"/api/v1/projects/{p['id']}").status_code == 204


def test_upload_imagefolder_zip_annotations_and_versions(client):
    p = _project(client)
    d = _dataset(client, p["id"])
    entries = {f"train/red/r{i}.png": png_bytes(color_image((200, 30, 30), seed=i)) for i in range(4)}
    entries |= {f"blue/b{i}.png": png_bytes(color_image((30, 30, 200), seed=i)) for i in range(4)}
    entries["notes.txt"] = b"hello"
    r = client.post(f"/api/v1/datasets/{d['id']}/upload", files=[("files", ("data.zip", make_zip(entries)))])
    rep = r.json()
    assert r.status_code == 200, r.text
    assert rep["added"] == 8 and rep["annotations_imported"] == 8 and sorted(rep["labels_created"]) == ["blue", "red"]
    assert rep["skipped"][0]["name"] == "notes.txt"
    # duplicate upload is deduplicated by content hash
    again = client.post(f"/api/v1/datasets/{d['id']}/upload", files=[("files", ("data.zip", make_zip(entries)))])
    assert again.json()["duplicates"] == 8
    # folder upload with relative path + plain image
    r = client.post(f"/api/v1/datasets/{d['id']}/upload",
                    files=[("files", ("loose.png", png_bytes(color_image((90, 90, 90), seed=99))))])
    assert r.json()["added"] == 1

    stats = client.get(f"/api/v1/datasets/{d['id']}/stats").json()
    assert stats["total"] == 9 and stats["annotated"] == 8 and stats["per_split"]["train"] == 4
    page = client.get(f"/api/v1/datasets/{d['id']}/images?status=unannotated").json()
    assert page["total"] == 1
    loose = page["items"][0]
    assert client.get(loose["thumbnail_url"]).headers["content-type"] == "image/jpeg"
    assert client.get(loose["image_url"]).status_code == 200

    classes = {c["name"]: c["id"] for c in client.get(f"/api/v1/projects/{p['id']}/classes").json()}
    a = client.post("/api/v1/annotations", json={"item_id": loose["id"], "labels": [classes["red"], classes["blue"]]})
    assert a.json()["labels"] == [classes["blue"]] and a.json()["status"] == "annotated"  # single-label: last wins
    by_class = client.get(f"/api/v1/datasets/{d['id']}/images?class_id={classes['blue']}").json()
    assert by_class["total"] == 5
    ids = [i["id"] for i in by_class["items"][:2]]
    assert client.post("/api/v1/annotations/bulk", json={"item_ids": ids, "labels": [classes["red"]]}).json()["updated"] == 2
    assert client.post("/api/v1/annotations", json={"item_id": loose["id"], "labels": ["bogus"]}).status_code == 422

    split = client.post(f"/api/v1/datasets/{d['id']}/splits", json={"train": 0.5, "val": 0.25, "test": 0.25}).json()
    assert sum(split["per_split"].values()) == 9 and split["per_split"]["unassigned"] == 0
    v1 = client.post(f"/api/v1/datasets/{d['id']}/versions", json={"note": "first"}).json()
    assert v1["version"] == 1 and v1["item_count"] == 9
    assert client.get(f"/api/v1/datasets/{d['id']}").json()["latest_version"]["id"] == v1["id"]
    for fmt in ("imagefolder", "manifest"):
        z = client.get(f"/api/v1/datasets/{d['id']}/export?format={fmt}&version_id={v1['id']}")
        assert z.status_code == 200 and z.headers["content-type"] == "application/zip"
    deleted = client.post(f"/api/v1/datasets/{d['id']}/images/delete", json={"item_ids": [loose["id"]]}).json()
    assert deleted["deleted"] == 1


def test_upload_rejects_malicious_zip_and_fake_images(client):
    p = _project(client)
    d = _dataset(client, p["id"])
    r = client.post(f"/api/v1/datasets/{d['id']}/upload",
                    files=[("files", ("evil.zip", make_zip({"../../etc/x.png": b"x"})))])
    assert r.status_code == 400 and r.json()["error"]["code"] == "security_violation"
    r = client.post(f"/api/v1/datasets/{d['id']}/upload", files=[("files", ("fake.png", b"not an image"))])
    assert r.json()["added"] == 0 and "valid image" in r.json()["skipped"][0]["reason"]


def test_anomaly_import_and_mask_editing(client):
    p = _project(client, "anomaly")
    d = _dataset(client, p["id"])
    good, _ = texture_image(1)
    bad, mask = texture_image(2, defect=True)
    entries = {"train/good/g1.png": png_bytes(good), "test/scratch/s1.png": png_bytes(bad),
               "ground_truth/scratch/s1_mask.png": png_bytes(mask)}
    rep = client.post(f"/api/v1/datasets/{d['id']}/upload",
                      files=[("files", ("mvtec.zip", make_zip(entries)))]).json()
    assert rep["added"] == 2 and rep["labels_created"] == ["scratch"]
    items = client.get(f"/api/v1/datasets/{d['id']}/images?anomaly_label=anomalous").json()["items"]
    assert len(items) == 1 and items[0]["annotation"]["has_mask"] and items[0]["split"] == "test"
    item = items[0]
    original = client.get(item["annotation"]["mask_url"])
    assert np.array(Image.open(io.BytesIO(original.content))).max() == 255

    new_mask = np.zeros((64, 64), np.uint8)
    new_mask[5:10, 5:10] = 255
    r = client.put(f"/api/v1/annotations/{item['id']}/mask", files={"file": ("m.png", png_bytes(new_mask))})
    assert r.status_code == 200 and r.json()["mask_revision"] == 2
    wrong = client.put(f"/api/v1/annotations/{item['id']}/mask",
                       files={"file": ("m.png", png_bytes(np.zeros((10, 10), np.uint8)))})
    assert wrong.status_code == 422
    partial = client.post("/api/v1/annotations", json={"item_id": item["id"], "status": "partial"}).json()
    assert partial["status"] == "partial"
    stats = client.get(f"/api/v1/datasets/{d['id']}/stats").json()
    assert stats["partial"] == 1 and stats["per_anomaly_label"] == {"normal": 1}
    assert client.delete(f"/api/v1/annotations/{item['id']}/mask").json()["has_mask"] is False
    z = client.get(f"/api/v1/datasets/{d['id']}/export?format=anomalib_folder")
    assert z.status_code == 200
