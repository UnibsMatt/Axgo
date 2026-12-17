#!/usr/bin/env python
"""GPU / hardware diagnostics for training workers (also usable on any host).

Exit code 0 when the configuration is consistent, 1 when GPUs are visible but unusable by PyTorch.
    python scripts/check_gpu.py            # full report
    python scripts/check_gpu.py --json     # machine-readable
    python scripts/check_gpu.py --quiet-ok # print only problems + one summary line (container startup)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import subprocess
import sys


def collect() -> dict:
    info: dict = {"python": platform.python_version(), "platform": platform.platform()}
    smi = shutil.which("nvidia-smi")
    info["nvidia_smi"] = None
    if smi:
        try:
            info["nvidia_smi"] = subprocess.run(
                [smi, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        except Exception as exc:  # pragma: no cover
            info["nvidia_smi_error"] = repr(exc)
    if importlib.util.find_spec("torch"):
        import torch

        info["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                         "cuda_available": torch.cuda.is_available(),
                         "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                         "devices": [{"index": i, "name": torch.cuda.get_device_name(i),
                                      "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                                      "memory_mb": torch.cuda.get_device_properties(i).total_memory // 2**20}
                                     for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []}
        if torch.cuda.is_available():
            try:
                x = torch.randn(256, 256, device="cuda")
                info["torch"]["matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
            except Exception as exc:
                info["torch"]["matmul_ok"] = False
                info["torch"]["matmul_error"] = repr(exc)
    else:
        info["torch"] = None
    if importlib.util.find_spec("onnxruntime"):
        import onnxruntime as ort

        info["onnxruntime"] = {"version": ort.__version__, "providers": ort.get_available_providers()}
    else:
        info["onnxruntime"] = None
    return info


def diagnose(info: dict) -> list[str]:
    problems = []
    torch_info = info.get("torch") or {}
    if info.get("nvidia_smi") and torch_info and not torch_info.get("cuda_available"):
        build = torch_info.get("cuda_build")
        problems.append("NVIDIA GPU visible (nvidia-smi) but torch.cuda.is_available() is False — "
                        + ("PyTorch is a CPU-only build: rebuild the worker with the GPU compose override."
                           if not build else "check driver/CUDA compatibility with the PyTorch CUDA build."))
    if torch_info.get("matmul_ok") is False:
        problems.append(f"CUDA tensor operation failed: {torch_info.get('matmul_error')}")
    ort_info = info.get("onnxruntime") or {}
    if torch_info.get("cuda_available") and ort_info and "CUDAExecutionProvider" not in ort_info.get("providers", []):
        problems.append("CUDA training works but onnxruntime has no CUDAExecutionProvider "
                        "(export validation will run on CPU; install onnxruntime-gpu for GPU inference).")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet-ok", action="store_true")
    args = parser.parse_args()
    info = collect()
    problems = diagnose(info)
    if args.json:
        print(json.dumps({"info": info, "problems": problems}, indent=2))
    else:
        t = info.get("torch") or {}
        summary = (f"[check_gpu] torch={t.get('version')} cuda_build={t.get('cuda_build')} "
                   f"cuda_available={t.get('cuda_available')} gpus={[d['name'] for d in t.get('devices', [])]} "
                   f"ort_providers={(info.get('onnxruntime') or {}).get('providers')}")
        if not args.quiet_ok:
            print(json.dumps(info, indent=2))
        print(summary)
        if not t.get("cuda_available"):
            print("[check_gpu] No usable CUDA GPU: training will run on CPU.")
        for p in problems:
            print(f"[check_gpu] WARNING: {p}")
    fatal = [p for p in problems if "torch.cuda.is_available() is False" in p or "failed" in p]
    return 1 if fatal and not args.quiet_ok else 0


if __name__ == "__main__":
    sys.exit(main())
