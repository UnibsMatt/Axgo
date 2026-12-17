"""Hardware discovery. Never assumes CUDA; every probe degrades gracefully.

GPU stats come from NVML (nvidia-ml-py) when present, else `nvidia-smi`, else torch.cuda.
Importing torch is optional: the API image does not ship it.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import platform
import shutil
import socket
import subprocess
from functools import lru_cache
from typing import Any

import psutil

logger = logging.getLogger(__name__)


def _cpu_model() -> str:
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _cudnn_version(torch: Any) -> str | None:
    """cuDNN version WITHOUT initializing CUDA.

    `torch.backends.cudnn.version()` initializes the CUDA runtime. Probing from the Celery main process
    (heartbeat) would make every job forked afterwards fail with "Cannot re-initialize CUDA in forked
    subprocess", so it is only called when CUDA is already initialized in this process; otherwise
    the version comes from the installed nvidia-cudnn-* wheel metadata.
    """
    if torch.cuda.is_initialized():
        try:
            return str(torch.backends.cudnn.version())
        except Exception:  # pragma: no cover
            return None
    from importlib import metadata

    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if name.startswith("nvidia-cudnn"):
            return dist.version
    return None


def _torch_info() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"installed": False, "version": None, "cuda_available": False, "cuda_version": None,
                "cudnn_version": None}
    try:
        import torch

        cuda = bool(torch.cuda.is_available())  # NVML-based: does not initialize CUDA
        return {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": cuda,
            "cuda_version": torch.version.cuda,
            "cudnn_version": _cudnn_version(torch) if cuda else None,
        }
    except Exception as exc:  # pragma: no cover - broken installs
        return {"installed": True, "version": None, "cuda_available": False, "cuda_version": None,
                "cudnn_version": None, "error": repr(exc)}


def _onnxruntime_info() -> dict[str, Any]:
    if importlib.util.find_spec("onnxruntime") is None:
        return {"installed": False, "version": None, "providers": []}
    try:
        import onnxruntime as ort

        return {"installed": True, "version": ort.__version__, "providers": list(ort.get_available_providers())}
    except Exception as exc:  # pragma: no cover
        return {"installed": True, "version": None, "providers": [], "error": repr(exc)}


def _gpus_nvml() -> list[dict[str, Any]] | None:
    if importlib.util.find_spec("pynvml") is None:
        return None
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            gpus = []
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                name = pynvml.nvmlDeviceGetName(h)
                name = name.decode() if isinstance(name, bytes) else name
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                except pynvml.NVMLError:
                    util = None
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                except pynvml.NVMLError:
                    temp = None
                try:
                    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(h)
                    cc = f"{major}.{minor}"
                except pynvml.NVMLError:
                    cc = None
                gpus.append({"index": i, "name": name, "memory_total_mb": mem.total // 2**20,
                             "memory_used_mb": mem.used // 2**20, "memory_free_mb": mem.free // 2**20,
                             "utilization_percent": util, "compute_capability": cc, "temperature_c": temp})
            return gpus
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        logger.debug("NVML unavailable: %s", exc)
        return None


def _gpus_nvidia_smi() -> list[dict[str, Any]] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    query = "index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,compute_cap"
    try:
        out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5, check=True).stdout
    except Exception:
        try:  # older drivers lack compute_cap
            query = query.rsplit(",", 1)[0]
            out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=5, check=True).stdout
        except Exception as exc:
            logger.debug("nvidia-smi failed: %s", exc)
            return None

    def num(v: str):
        try:
            return int(float(v))
        except ValueError:
            return None

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        gpus.append({"index": num(parts[0]), "name": parts[1], "memory_total_mb": num(parts[2]),
                     "memory_used_mb": num(parts[3]), "memory_free_mb": num(parts[4]),
                     "utilization_percent": num(parts[5]), "temperature_c": num(parts[6]),
                     "compute_capability": parts[7] if len(parts) > 7 else None})
    return gpus


def _gpus_torch() -> list[dict[str, Any]]:
    if importlib.util.find_spec("torch") is None:
        return []
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            gpus.append({"index": i, "name": props.name, "memory_total_mb": total // 2**20,
                         "memory_used_mb": (total - free) // 2**20, "memory_free_mb": free // 2**20,
                         "utilization_percent": None, "compute_capability": f"{props.major}.{props.minor}",
                         "temperature_c": None})
        return gpus
    except Exception as exc:  # pragma: no cover
        logger.debug("torch GPU query failed: %s", exc)
        return []


def gpu_stats() -> list[dict[str, Any]]:
    """Current per-GPU stats (cheap enough to call every few seconds)."""
    for probe in (_gpus_nvml, _gpus_nvidia_smi):
        gpus = probe()
        if gpus is not None:
            return gpus
    return _gpus_torch()


@lru_cache(maxsize=1)
def _static_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu": {"model": _cpu_model(), "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": psutil.cpu_count(logical=True)},
        "memory": {"total_bytes": psutil.virtual_memory().total},
        "torch": _torch_info(),
        "onnxruntime": _onnxruntime_info(),
        "in_container": os.path.exists("/.dockerenv"),
    }


def detect_hardware(refresh: bool = False) -> dict[str, Any]:
    if refresh:
        _static_info.cache_clear()
    info = dict(_static_info())
    info["gpus"] = gpu_stats()
    return info


def system_stats(storage_root: str | None = None) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(storage_root or os.getcwd())
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory": {"total_bytes": vm.total, "used_bytes": vm.total - vm.available, "percent": vm.percent},
        "disk": {"total_bytes": disk.total, "used_bytes": disk.used, "free_bytes": disk.free, "percent": disk.percent},
    }


def device_summary(hardware_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize device options across the API host and workers (which do the training)."""
    options = ["auto", "cpu"]
    names: list[str] = []
    count = 0
    for hw in hardware_list:
        torch_ok = hw.get("torch", {}).get("cuda_available")
        for g in hw.get("gpus") or []:
            if torch_ok:
                dev = f"cuda:{g['index']}"
                if dev not in options:
                    options.append(dev)
                names.append(f"{g['name']} on {hw.get('hostname')}")
        count = max(count, len(hw.get("gpus") or []) if torch_ok else 0)
    if count:
        message = f"{count} GPU(s) available for training: {', '.join(names)}"
    else:
        message = "No CUDA GPU available to training workers — training will run on CPU (slower)."
    return {"gpu_available": count > 0, "gpu_count": count, "device_options": options, "message": message}
