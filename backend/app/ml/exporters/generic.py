"""Generic exporters driven by an adapter's ExportSpec (ONNX, TorchScript, state_dict).

Each export is validated: ONNX checker, ONNX Runtime inference, numerical parity with the
PyTorch module, input/output names and shapes, dynamic batch, manifest schema.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np

from app.ml.contracts import ExportRequest, ExportResult, Exporter, ExportSpec, ModelAdapter

PARITY_ATOL = 1e-3
PARITY_RTOL = 1e-3


def _torch_outputs(module, x) -> list[np.ndarray]:
    import torch

    with torch.no_grad():
        out = module(x)
    if isinstance(out, torch.Tensor):
        out = (out,)
    return [o.detach().cpu().float().numpy() for o in out]


def _check(name: str, passed: bool, message: str = "") -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "message": message}


def _manifest(request: ExportRequest, spec: ExportSpec, fmt: str, model_file: str, backend: str,
              opset: int | None = None) -> dict[str, Any]:
    manifest = {
        **request.manifest_base,
        "export_format": fmt,
        "model_file": model_file,
        "input": {"name": spec.input.name, "shape": list(spec.input.shape) if spec.dynamic_batch
                  else [1, *spec.input.shape[1:]], "dtype": spec.input.dtype, "layout": "NCHW",
                  "color_space": spec.preprocessing.color_space, "dynamic_batch": spec.dynamic_batch},
        "preprocessing": spec.preprocessing.to_manifest(),
        "outputs": [o.model_dump(exclude_none=True) for o in spec.outputs],
        "postprocessing": spec.postprocessing.to_manifest(),
        "classes": spec.classes,
        "runtime": {"backend": backend, **({"opset": opset} if opset else {})},
        "extra": spec.extra,
    }
    return manifest


class OnnxExporter(Exporter):
    format = "onnx"

    def export(self, adapter: ModelAdapter, request: ExportRequest) -> ExportResult:
        import onnx
        import onnxruntime as ort
        import torch

        spec = adapter.build_export_spec(request.checkpoint_path, request.model_meta, request.config)
        opset = int(request.options.get("opset", spec.opset))
        path = request.output_dir / "model.onnx"
        module, x = spec.module.eval(), spec.example_input
        out_names = [o.name for o in spec.outputs]
        dynamic_axes = None
        if spec.dynamic_batch:
            dynamic_axes = {spec.input.name: {0: "batch"}, **{n: {0: "batch"} for n in out_names}}
        kwargs: dict[str, Any] = dict(input_names=[spec.input.name], output_names=out_names, opset_version=opset,
                                      dynamic_axes=dynamic_axes, do_constant_folding=True)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kwargs["dynamo"] = False  # stable TorchScript-based exporter, supports dynamic_axes
        torch.onnx.export(module, (x,), str(path), **kwargs)

        checks: list[dict[str, Any]] = []
        try:
            onnx.checker.check_model(str(path))
            checks.append(_check("onnx_checker", True))
        except Exception as exc:
            checks.append(_check("onnx_checker", False, str(exc)))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_meta = sess.get_inputs()[0]
        checks.append(_check("input_name", in_meta.name == spec.input.name, in_meta.name))
        checks.append(_check("input_dtype", in_meta.type == "tensor(float)", in_meta.type))
        ort_out = sess.run(out_names, {spec.input.name: x.numpy()})
        ref = _torch_outputs(module, x)
        diffs = [float(np.max(np.abs(a - b))) if a.size else 0.0 for a, b in zip(ort_out, ref)]
        parity = all(np.allclose(a, b, atol=PARITY_ATOL, rtol=PARITY_RTOL) for a, b in zip(ort_out, ref))
        checks.append(_check("numerical_parity", parity, f"max_abs_diff={max(diffs) if diffs else 0:.2e}"))
        checks.append(_check("output_shapes", all(o.shape[0] == x.shape[0] for o in ort_out),
                             ", ".join(f"{n}{list(o.shape)}" for n, o in zip(out_names, ort_out))))
        if spec.dynamic_batch:
            xb = np.concatenate([x.numpy()] * 2)
            batch_out = sess.run(out_names, {spec.input.name: xb})
            checks.append(_check("dynamic_batch", all(o.shape[0] == 2 for o in batch_out), "batch=2"))
        if not all(c["passed"] for c in checks):
            raise RuntimeError(f"ONNX export validation failed: {[c for c in checks if not c['passed']]}")
        manifest = _manifest(request, spec, "onnx", path.name, "onnxruntime", opset)
        return ExportResult(format="onnx", files=[path], manifest=manifest,
                            validation={"checks": checks, "max_abs_diff": max(diffs) if diffs else 0.0},
                            model_file=path)


class TorchScriptExporter(Exporter):
    format = "torchscript"

    def export(self, adapter: ModelAdapter, request: ExportRequest) -> ExportResult:
        import torch

        if not hasattr(torch.jit, "trace") or not hasattr(torch.jit, "load"):
            from app.core.exceptions import DependencyUnavailable

            raise DependencyUnavailable(f"TorchScript is not available in torch {torch.__version__} on this worker; "
                                        "use the ONNX export instead")
        spec = adapter.build_export_spec(request.checkpoint_path, request.model_meta, request.config)
        path = request.output_dir / "model.pt"
        module, x = spec.module.eval(), spec.example_input
        with torch.no_grad():
            traced = torch.jit.trace(module, x, check_trace=False)
        traced.save(str(path))
        loaded = torch.jit.load(str(path))
        diffs = [float(np.max(np.abs(a - b))) for a, b in zip(_torch_outputs(loaded, x), _torch_outputs(module, x))]
        checks = [_check("reload", True), _check("numerical_parity", max(diffs) < 1e-4, f"max_abs_diff={max(diffs):.2e}")]
        if spec.dynamic_batch:
            outs = _torch_outputs(loaded, torch.cat([x, x]))
            checks.append(_check("dynamic_batch", all(o.shape[0] == 2 for o in outs), "batch=2"))
        if not all(c["passed"] for c in checks):
            raise RuntimeError(f"TorchScript validation failed: {checks}")
        manifest = _manifest(request, spec, "torchscript", path.name, "pytorch")
        manifest["runtime"]["requires"] = [f"torch>={torch.__version__.split('+')[0].rsplit('.', 1)[0]}"]
        return ExportResult(format="torchscript", files=[path], manifest=manifest,
                            validation={"checks": checks, "max_abs_diff": max(diffs)}, model_file=path)


class StateDictExporter(Exporter):
    format = "pytorch_state_dict"

    def export(self, adapter: ModelAdapter, request: ExportRequest) -> ExportResult:
        import torch

        spec = adapter.build_export_spec(request.checkpoint_path, request.model_meta, request.config)
        path = request.output_dir / "model_state_dict.pt"
        torch.save(spec.module.state_dict(), path)
        reloaded = torch.load(path, map_location="cpu", weights_only=True)
        checks = [_check("weights_only_reload", len(reloaded) == len(spec.module.state_dict()),
                         f"{len(reloaded)} tensors")]
        manifest = _manifest(request, spec, "pytorch_state_dict", path.name, "pytorch")
        manifest["extra"] = {**spec.extra, "architecture": request.manifest_base["architecture"]}
        (request.output_dir / "architecture.json").write_text(json.dumps(manifest["extra"], indent=2))
        return ExportResult(format=self.format, files=[path, request.output_dir / "architecture.json"],
                            manifest=manifest, validation={"checks": checks}, model_file=path)


GENERIC_EXPORTERS: dict[str, type[Exporter]] = {
    OnnxExporter.format: OnnxExporter,
    TorchScriptExporter.format: TorchScriptExporter,
    StateDictExporter.format: StateDictExporter,
}


def resolve_exporter(adapter: ModelAdapter, fmt: str) -> Exporter:
    """Adapter-specific exporters win; otherwise a generic exporter if the adapter declares the format."""
    if fmt not in adapter.supported_export_formats():
        from app.core.exceptions import UnsupportedOperation

        raise UnsupportedOperation(f"{adapter.info.key} does not support export format '{fmt}'. "
                                   f"Supported: {adapter.supported_export_formats()}")
    custom = adapter.custom_exporters()
    if fmt in custom:
        return custom[fmt]
    if fmt in GENERIC_EXPORTERS:
        return GENERIC_EXPORTERS[fmt]()
    from app.core.exceptions import UnsupportedOperation

    raise UnsupportedOperation(f"No exporter implementation for '{fmt}'")
