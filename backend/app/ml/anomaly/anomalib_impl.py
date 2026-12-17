"""Anomalib integration (trainer, evaluator, exporter). Imported lazily — only in workers.

Capability discovery: constructor kwargs are filtered with inspect.signature against the installed
Anomalib version, and export formats are probed at runtime instead of assumed.
"""
from __future__ import annotations

import inspect
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.ml.anomaly.dataset import AnomalibFolderAdapter, make_anomaly_splits
from app.ml.common.torch_utils import release_memory, resolve_device, safe_num_workers, seed_everything
from app.ml.contracts import (
    EvaluationReport,
    Evaluator,
    ExportRequest,
    ExportResult,
    Exporter,
    JobCancelled,
    TrainContext,
    Trainer,
    TrainOutcome,
)

logger = logging.getLogger(__name__)

#: platform name -> (anomalib class name, config fields forwarded to the constructor)
MODEL_CLASSES: dict[str, str] = {
    "patchcore": "Patchcore",
    "padim": "Padim",
    "efficient_ad": "EfficientAd",
    "draem": "Draem",
}

#: anomalib output tensor name -> manifest output kind
OUTPUT_KINDS = {
    "pred_score": "anomaly_score",
    "anomaly_score": "anomaly_score",
    "anomaly_map": "anomaly_map",
    "pred_label": "anomaly_label",
    "pred_mask": "anomaly_mask",
}

_PLATFORM_FIELDS = {"image_size", "batch_size", "num_workers", "normal_holdout", "threshold_mode",
                    "manual_threshold", "seed", "center_crop", "accelerator_precision", "max_epochs"}


def model_class(name: str):
    from anomalib import models

    return getattr(models, MODEL_CLASSES[name])


def build_model(name: str, cfg: BaseModel):
    cls = model_class(name)
    size = (cfg.image_size, cfg.image_size)
    crop = getattr(cfg, "center_crop", None)
    pre_kwargs: dict[str, Any] = {"image_size": size}
    if crop and "center_crop_size" in inspect.signature(cls.configure_pre_processor).parameters:
        pre_kwargs["center_crop_size"] = (crop, crop)
    params = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in cfg.model_dump().items() if k not in _PLATFORM_FIELDS and k in params}
    if "pre_processor" in params:
        kwargs["pre_processor"] = cls.configure_pre_processor(**pre_kwargs)
    if "visualizer" in params:
        kwargs["visualizer"] = False
    return cls(**kwargs)


def _lightning_callback(reporter):
    from lightning.pytorch import Callback

    def scalars(metrics) -> dict[str, float]:
        out = {}
        for k, v in metrics.items():
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                pass
        return out

    class ReporterCallback(Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            reporter.check_cancelled()
            reporter.progress(epoch=trainer.current_epoch + 1, total_epochs=trainer.max_epochs,
                              step=batch_idx + 1, total_steps=trainer.num_training_batches)

        def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            reporter.check_cancelled()

        def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            reporter.check_cancelled()

        def on_train_epoch_end(self, trainer, pl_module):
            values = scalars(trainer.callback_metrics)
            if values:
                reporter.metrics(values, epoch=trainer.current_epoch + 1, phase="epoch")

        def on_validation_epoch_end(self, trainer, pl_module):
            values = {f"val_{k}" if not k.startswith(("val", "image", "pixel")) else k: v
                      for k, v in scalars(trainer.callback_metrics).items()}
            if values:
                reporter.metrics(values, epoch=trainer.current_epoch + 1, phase="validation")

    return ReporterCallback()


def _engine(cfg: BaseModel, root: Path, device: str, callbacks: list, model_name: str):
    from anomalib.engine import Engine

    kwargs: dict[str, Any] = {"default_root_dir": str(root), "logger": False, "callbacks": callbacks,
                              "enable_progress_bar": False}
    if device.startswith("cuda"):
        kwargs.update(accelerator="gpu", devices=[int(device.split(":")[1]) if ":" in device else 0],
                      precision=getattr(cfg, "accelerator_precision", "32"))
    else:
        kwargs.update(accelerator="cpu", devices=1)
    if getattr(cfg, "max_epochs", None):
        kwargs["max_epochs"] = cfg.max_epochs
    return Engine(**kwargs)


def _clean_metrics(results: Any) -> dict[str, float]:
    merged: dict[str, float] = {}
    for item in results or []:
        for k, v in dict(item).items():
            try:
                merged[k] = float(v)
            except (TypeError, ValueError):
                pass
    return merged


class AnomalibTrainer(Trainer):
    def __init__(self, model_name: str, config: BaseModel) -> None:
        self.name, self.cfg = model_name, config

    def fit(self, ctx: TrainContext) -> TrainOutcome:
        from anomalib.data import Folder

        cfg, rep = self.cfg, ctx.reporter
        seed_everything(cfg.seed)
        device = resolve_device(ctx.device)
        splits = make_anomaly_splits(ctx.dataset, cfg.normal_holdout, cfg.seed)
        for w in splits.warnings:
            rep.log(w, "warning")
        if not splits.train:
            raise ValueError("No normal training images")
        layout = AnomalibFolderAdapter().prepare(ctx.dataset, ctx.workspace.data_dir / "anomalib", splits=splits)
        rep.log(f"Anomalib {self.name} on {device} | normal train={len(splits.train)} | "
                f"evaluation={len({s.id for s in [*splits.val, *splits.test]})} | masks={layout['has_masks']}")

        folder_params = inspect.signature(Folder.__init__).parameters
        dm_kwargs: dict[str, Any] = {
            "name": "vision_platform", "root": str(layout["root"]), "normal_dir": layout["normal_dir"],
            "abnormal_dir": layout["abnormal_dir"], "normal_test_dir": layout["normal_test_dir"],
            "mask_dir": layout["mask_dir"], "train_batch_size": cfg.batch_size, "eval_batch_size": cfg.batch_size,
            "num_workers": safe_num_workers(cfg.num_workers) if device != "cpu" else 0, "test_split_mode": "from_dir",
            "val_split_mode": "same_as_test", "seed": cfg.seed,
        }
        datamodule = Folder(**{k: v for k, v in dm_kwargs.items() if k in folder_params})
        model = build_model(self.name, cfg)
        engine = _engine(cfg, ctx.workspace.root / "anomalib", device, [_lightning_callback(rep)], self.name)
        try:
            engine.fit(model=model, datamodule=datamodule)
            rep.check_cancelled()
            ckpt_path = ctx.workspace.checkpoints_dir / "model.ckpt"
            engine.trainer.save_checkpoint(str(ckpt_path))
            rep.checkpoint(ckpt_path, {"epoch": engine.trainer.current_epoch})
            rep.progress(message="Testing")
            test_metrics = _clean_metrics(engine.test(model=model, datamodule=datamodule, verbose=False))
        except JobCancelled:
            raise
        finally:
            del engine, model
            release_memory()
        threshold = cfg.manual_threshold if cfg.threshold_mode == "manual" else 0.5
        rep.metrics(test_metrics, epoch=None, phase="test")
        meta = {"architecture": self.name, "image_size": cfg.image_size, "threshold": threshold,
                "threshold_method": "manual" if cfg.threshold_mode == "manual" else "anomalib_adaptive_f1",
                "normalization": {"method": "none"}, "classes": ["normal", "anomalous"],
                "test_metrics": test_metrics, "has_masks": layout["has_masks"],
                "test_split": "test" if any(s.split == "test" for s in splits.test) else "holdout",
                "num_test": len(splits.test)}
        return TrainOutcome(checkpoint_path=ckpt_path, metrics=test_metrics, history=[], model_meta=meta,
                            epochs_completed=1)


class AnomalibEvaluator(Evaluator):
    """Anomalib's own Evaluator already ran in fit() (engine.test); surface those metrics."""

    def evaluate(self, ctx: TrainContext, outcome: TrainOutcome) -> EvaluationReport:
        meta = outcome.model_meta
        return EvaluationReport(split=meta.get("test_split", "test"), metrics=meta.get("test_metrics", {}),
                                details={"source": "anomalib Engine.test", "threshold": meta.get("threshold")},
                                num_samples=meta.get("num_test", 0))


def load_trained_model(name: str, checkpoint_path: Path, cfg: BaseModel):
    """Rebuild from config and load the Lightning checkpoint (handles buffers whose size depends on training)."""
    import torch

    cls = model_class(name)
    try:
        return cls.load_from_checkpoint(str(checkpoint_path), map_location="cpu")
    except Exception as exc:  # older/newer versions may not store init args
        logger.info("load_from_checkpoint failed (%s); rebuilding from config", exc)
    model = build_model(name, cfg)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    for key, value in state.items():  # resize buffers (e.g. PatchCore memory bank) before loading
        module_path, _, attr = key.rpartition(".")
        module = model.get_submodule(module_path) if module_path else model
        if attr in dict(module.named_buffers(recurse=False)):
            setattr(module, attr, torch.empty_like(value))
    model.load_state_dict(state, strict=False)
    return model


class AnomalibOnnxExporter(Exporter):
    format = "onnx"

    def __init__(self, model_name: str) -> None:
        self.name = model_name

    def export(self, adapter, request: ExportRequest) -> ExportResult:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from anomalib.deploy import ExportType

        cfg, meta = request.config, request.model_meta
        size = int(meta["image_size"])
        model = load_trained_model(self.name, request.checkpoint_path, cfg)
        model.eval()
        work = request.output_dir / "_anomalib"
        engine = _engine(cfg, work, "cpu", [], self.name)
        export_kwargs: dict[str, Any] = {"model": model, "export_type": ExportType.ONNX, "export_root": str(work)}
        if "input_size" in inspect.signature(engine.export).parameters:
            export_kwargs["input_size"] = (size, size)
        produced = engine.export(**export_kwargs)
        produced = Path(produced) if produced else next(work.rglob("*.onnx"))
        model_file = request.output_dir / "model.onnx"
        # Newer exporters may write weights as external data (model.onnx.data): re-save as one self-contained file.
        onnx.save_model(onnx.load(str(produced), load_external_data=True), str(model_file),
                        save_as_external_data=False)
        shutil.rmtree(work, ignore_errors=True)

        graph = onnx.load(str(model_file)).graph
        inp = graph.input[0]
        dims = [d.dim_value if d.dim_value > 0 else (d.dim_param or "batch") for d in inp.type.tensor_type.shape.dim]
        outputs = []
        for out in graph.output:
            kind = OUTPUT_KINDS.get(out.name, "other")
            outputs.append({"name": out.name, "kind": kind,
                            "shape": [d.dim_value if d.dim_value > 0 else (d.dim_param or "dyn")
                                      for d in out.type.tensor_type.shape.dim]})
        checks = [{"name": "onnx_checker", "passed": True, "message": ""}]
        try:
            onnx.checker.check_model(str(model_file))
        except Exception as exc:  # pragma: no cover
            checks[0] = {"name": "onnx_checker", "passed": False, "message": str(exc)}
        sess = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
        h, w = (dims[2], dims[3]) if isinstance(dims[2], int) and isinstance(dims[3], int) else (size, size)
        x = np.random.rand(1, 3, h, w).astype(np.float32)
        results = sess.run(None, {inp.name: x})
        known = [o for o in outputs if o["kind"] != "other"]
        checks.append({"name": "ort_inference", "passed": True,
                       "message": ", ".join(f"{o.name}{list(r.shape)}" for o, r in zip(graph.output, results))})
        checks.append({"name": "output_kinds", "passed": bool(known),
                       "message": f"recognized outputs: {[o['name'] for o in known]}"})
        if not known:
            raise RuntimeError(f"Unrecognized Anomalib ONNX outputs: {[o.name for o in graph.output]}")

        manifest = {
            **request.manifest_base,
            "export_format": "onnx",
            "model_file": model_file.name,
            "input": {"name": inp.name, "shape": dims, "dtype": "float32", "layout": "NCHW", "color_space": "RGB",
                      "dynamic_batch": not isinstance(dims[0], int)},
            # Anomalib embeds its PreProcessor (resize + ImageNet normalization) in the graph: feed [0,1] RGB.
            "preprocessing": {"resize": [h, w], "resize_mode": "stretch", "interpolation": "bilinear",
                              "scale": 1.0 / 255.0, "normalization": None},
            "outputs": outputs,
            "postprocessing": {"type": "anomaly", "threshold": meta["threshold"],
                               "params": {"normalization": {"method": "none"}, "pixel_threshold": meta["threshold"]}},
            "classes": ["normal", "anomalous"],
            "runtime": {"backend": "onnxruntime", "opset": int(onnx.load(str(model_file)).opset_import[0].version)},
            "extra": {"anomalib_model": MODEL_CLASSES[self.name], "threshold_method": meta.get("threshold_method")},
        }
        del model
        return ExportResult(format="onnx", files=[model_file], manifest=manifest,
                            validation={"checks": checks}, model_file=model_file)


class LightningCheckpointExporter(Exporter):
    """Native Anomalib/Lightning checkpoint (platform/framework use; not loadable by vision-runtime)."""

    format = "lightning_checkpoint"

    def export(self, adapter, request: ExportRequest) -> ExportResult:
        dest = request.output_dir / "model.ckpt"
        shutil.copyfile(request.checkpoint_path, dest)
        info = request.output_dir / "model_info.json"
        info.write_text(json.dumps({"framework": "anomalib", "architecture": request.model_meta.get("architecture"),
                                    "config": request.config.model_dump(mode="json"),
                                    "load_with": f"anomalib.models.{MODEL_CLASSES[request.model_meta['architecture']]}"
                                                 ".load_from_checkpoint('model.ckpt')"}, indent=2))
        return ExportResult(format=self.format, files=[dest, info], manifest=None,
                            validation={"checks": [{"name": "copied", "passed": True, "message": dest.name}]},
                            model_file=dest)
