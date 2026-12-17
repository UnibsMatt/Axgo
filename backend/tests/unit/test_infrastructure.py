from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pytest

from app.core.exceptions import PayloadTooLarge, SecurityViolation
from app.core.security import iter_zip_members, safe_relative_path, sanitize_filename, validate_image_bytes
from app.infrastructure.gpu_allocator import InMemoryGpuAllocator, NoDeviceAvailable
from app.infrastructure.hardware import detect_hardware, device_summary
from app.ml.evaluators.metrics import best_f1_threshold, classification_metrics, roc_auc, segmentation_metrics
from app.services.dataset_formats import plan_import
from app.storage import LocalStorage
from tests.synthetic import png_bytes


# ---- GPU allocation ------------------------------------------------------------------------
def _gpus(*free):
    return lambda: [{"index": i, "name": f"gpu{i}", "memory_free_mb": f, "memory_total_mb": 8192,
                     "utilization_percent": 0} for i, f in enumerate(free)]


def test_allocator_cpu_when_no_cuda():
    alloc = InMemoryGpuAllocator(_gpus(), cuda_check=lambda: False)
    assert alloc.acquire("auto", "j1").device == "cpu"
    with pytest.raises(RuntimeError):
        alloc.acquire("cuda:0", "j1")


def test_allocator_slots_and_vram():
    alloc = InMemoryGpuAllocator(_gpus(6000, 7000), slots_per_device=1, min_free_mb=1000, cuda_check=lambda: True)
    a = alloc.acquire("auto", "j1", required_mb=2000)
    assert a.device == "cuda:1"  # most free memory first
    b = alloc.acquire("auto", "j2", required_mb=2000)
    assert b.device == "cuda:0"
    with pytest.raises(NoDeviceAvailable):
        alloc.acquire("auto", "j3")
    alloc.release(a)
    assert alloc.acquire("cuda:1", "j3").device == "cuda:1"
    with pytest.raises(NoDeviceAvailable):
        InMemoryGpuAllocator(_gpus(500), cuda_check=lambda: True).acquire("auto", "x", required_mb=4000)
    assert alloc.acquire("cpu", "j4").device == "cpu"


# ---- hardware ------------------------------------------------------------------------------
def test_hardware_detection_shape():
    hw = detect_hardware()
    for key in ("hostname", "os", "python_version", "cpu", "memory", "torch", "onnxruntime", "gpus"):
        assert key in hw
    assert hw["cpu"]["logical_cores"] >= 1
    assert isinstance(hw["onnxruntime"]["providers"], list)


def test_device_summary():
    cpu_only = device_summary([{"hostname": "w", "torch": {"cuda_available": False}, "gpus": []}])
    assert not cpu_only["gpu_available"] and cpu_only["device_options"] == ["auto", "cpu"]
    gpu = device_summary([{"hostname": "w", "torch": {"cuda_available": True},
                           "gpus": [{"index": 0, "name": "RTX"}]}])
    assert gpu["gpu_available"] and "cuda:0" in gpu["device_options"]
    # GPUs visible but torch lacks CUDA → not usable for training
    assert not device_summary([{"hostname": "w", "torch": {"cuda_available": False},
                                "gpus": [{"index": 0, "name": "RTX"}]}])["gpu_available"]


# ---- security ------------------------------------------------------------------------------
def test_sanitize_and_paths():
    assert sanitize_filename("../../etc/pass wd.png") == "pass_wd.png"
    assert sanitize_filename("C:\\x\\évil<>.jpg").endswith(".jpg")
    for bad in ("../x.png", "/abs.png", "C:/x.png", "a/../../b.png"):
        with pytest.raises(SecurityViolation):
            safe_relative_path(bad)
    assert str(safe_relative_path("./a//b/c.png")) == "a/b/c.png"


def _zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_zip_guards():
    ok = list(iter_zip_members(_zip({"a/b.png": b"1", "__MACOSX/x": b"2"}), max_files=10, max_total_bytes=100))
    assert [str(m.path) for m in ok] == ["a/b.png"]
    with pytest.raises(PayloadTooLarge):
        list(iter_zip_members(_zip({f"{i}.png": b"x" for i in range(5)}), max_files=3, max_total_bytes=100))
    with pytest.raises(PayloadTooLarge):
        list(iter_zip_members(_zip({"a.png": b"x" * 1000}), max_files=3, max_total_bytes=100))
    with pytest.raises(SecurityViolation):  # zip bomb style ratio
        list(iter_zip_members(_zip({"a.png": b"\0" * 2_000_000}), max_files=3, max_total_bytes=10**8))
    with pytest.raises(SecurityViolation):
        list(iter_zip_members(b"not a zip", max_files=3, max_total_bytes=100))


def test_image_validation():
    w, h, fmt = validate_image_bytes(png_bytes(np.zeros((5, 7, 3), np.uint8)), 10**6)
    assert (w, h, fmt) == (7, 5, "png")
    with pytest.raises(SecurityViolation):
        validate_image_bytes(b"\x89PNG garbage", 10**6)
    with pytest.raises((PayloadTooLarge, SecurityViolation)):
        validate_image_bytes(png_bytes(np.zeros((100, 100, 3), np.uint8)), 1000)


# ---- storage -------------------------------------------------------------------------------
def test_local_storage(tmp_path):
    st = LocalStorage(tmp_path)
    st.put_text("projects/p/a.txt", "hi")
    assert st.get_text("projects/p/a.txt") == "hi" and st.exists("projects/p/a.txt")
    assert st.list("projects") == ["projects/p/a.txt"]
    assert st.size("projects") == 2
    for bad in ("../x", "projects/../../x", ""):
        with pytest.raises(SecurityViolation):
            st.put_text(bad, "x")
    assert st.delete_prefix("projects") == 1 and not st.exists("projects/p/a.txt")


# ---- import format detection ---------------------------------------------------------------
def test_import_plans():
    from pathlib import PurePosixPath as P

    img = png_bytes(np.zeros((4, 4, 3), np.uint8))
    plan = plan_import("classification", [(P("train/cat/1.png"), img), (P("dog/2.png"), img)])
    assert plan.format == "imagefolder"
    assert [(e.labels, e.split) for e in plan.entries] == [(["cat"], "train"), (["dog"], None)]
    plan = plan_import("anomaly", [(P("train/good/1.png"), img), (P("test/crack/2.png"), img),
                                   (P("ground_truth/crack/2_mask.png"), img)])
    labels = {str(e.path): (e.anomaly_label, e.defect_category, e.mask is not None) for e in plan.entries}
    assert labels == {"train/good/1.png": ("normal", None, False), "test/crack/2.png": ("anomalous", "crack", True)}
    plan = plan_import("segmentation", [(P("images/a.png"), img), (P("masks/a.png"), img)])
    assert plan.format == "segmentation_pairs" and plan.entries[0].mask is not None
    assert plan_import("classification", [(P("x.png"), img)]).format == "images"


# ---- metrics -------------------------------------------------------------------------------
def test_metrics():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["a", "b"])
    assert m["accuracy"] == 0.75 and m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert roc_auc([1, 1], [0.1, 0.2]) is None
    t, f1 = best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert f1 == 1.0 and 0.2 < t <= 0.8
    seg = segmentation_metrics(np.array([[8, 2], [0, 10]]), ["bg", "fg"])
    assert seg["pixel_accuracy"] == 0.9 and abs(seg["per_class"]["fg"]["iou"] - 10 / 12) < 1e-9


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork() not available on this platform")
def test_db_pool_not_shared_after_fork(tmp_path):
    """Celery prefork children must not reuse the parent's pooled DB connections."""
    from sqlalchemy import text

    from app.infrastructure.database import Database

    db = Database(f"sqlite:///{tmp_path / 'fork.db'}")
    with db.engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    parent_pool = db.engine.pool
    assert parent_pool.checkedin() == 1
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: inherited pool must have been replaced
        ok = db.engine.pool is not parent_pool and db.engine.pool.checkedin() == 0
        os.write(w, b"1" if ok else b"0")
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 1) == b"1"
    assert db.engine.pool is parent_pool and parent_pool.checkedin() == 1  # parent untouched


def test_safe_num_workers_in_daemon(monkeypatch):
    import multiprocessing

    from app.ml.common.torch_utils import safe_num_workers

    assert safe_num_workers(2) == (0 if multiprocessing.current_process().daemon else 2)
    monkeypatch.setattr(multiprocessing, "current_process", lambda: type("P", (), {"daemon": True})())
    assert safe_num_workers(4) == 0 and safe_num_workers(0) == 0


def test_cudnn_probe_never_initializes_cuda():
    """The heartbeat runs in the Celery main process: initializing CUDA there breaks every forked job."""
    from types import SimpleNamespace

    from app.infrastructure.hardware import _cudnn_version

    def boom():
        raise AssertionError("torch.backends.cudnn.version() initializes CUDA")

    fake = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False),
                           backends=SimpleNamespace(cudnn=SimpleNamespace(version=boom)))
    _cudnn_version(fake)  # must not call cudnn.version()
    fake.cuda.is_initialized = lambda: True
    fake.backends.cudnn.version = lambda: 91000
    assert _cudnn_version(fake) == "91000"


def test_heartbeat_deregisters_on_stop():
    from app.infrastructure.workers import HeartbeatThread, MemoryWorkerRegistry

    reg = MemoryWorkerRegistry()
    hb = HeartbeatThread(reg, "w1", 1, 0.05, active_jobs=lambda: [])
    hb.start()
    for _ in range(100):
        if reg.list():
            break
        import time
        time.sleep(0.05)
    assert [w["name"] for w in reg.list()] == ["w1"]
    hb.stop()
    assert reg.list() == []
