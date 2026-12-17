"""PyTorch classification trainer / evaluator / export spec (single- and multi-label)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from app.ml.classification.config import ClassificationConfig
from app.ml.classification.models import build_classifier
from app.ml.common.torch_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ClassificationDataset,
    EarlyStopper,
    build_image_transform,
    build_optimizer,
    build_scheduler,
    cuda_memory_stats,
    make_loader,
    release_memory,
    resolve_device,
    seed_everything,
)
from app.ml.contracts import (
    EvaluationReport,
    Evaluator,
    ExportSpec,
    OutputSpec,
    PostprocessingSpec,
    PreprocessingSpec,
    TensorSpec,
    TrainContext,
    Trainer,
    TrainOutcome,
)
from app.ml.evaluators.metrics import classification_metrics, multilabel_metrics


def _loss_fn(cfg: ClassificationConfig, multi_label: bool) -> nn.Module:
    if multi_label or cfg.loss == "bce_with_logits":
        return nn.BCEWithLogitsLoss()
    if cfg.loss == "label_smoothing_cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    return nn.CrossEntropyLoss()


@torch.no_grad()
def _predict(model: nn.Module, loader, device: str, multi_label: bool, loss_fn: nn.Module | None = None,
             reporter=None) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs, targets, total_loss, n = [], [], 0.0, 0
    for images, target in loader:
        if reporter is not None:
            reporter.check_cancelled()
        images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
        logits = model(images)
        if loss_fn is not None:
            total_loss += float(loss_fn(logits, target)) * images.size(0)
        n += images.size(0)
        probs.append((torch.sigmoid(logits) if multi_label else torch.softmax(logits, 1)).float().cpu().numpy())
        targets.append(target.cpu().numpy())
    if not probs:
        return np.zeros((0,)), np.zeros((0,)), 0.0
    return np.concatenate(probs), np.concatenate(targets), total_loss / max(n, 1)


def _metrics(probs: np.ndarray, targets: np.ndarray, classes: list[str], multi_label: bool, threshold: float) -> dict:
    if multi_label:
        return multilabel_metrics(targets, probs, classes, threshold)
    return classification_metrics(targets, probs.argmax(1), classes)


class ClassificationTrainer(Trainer):
    def __init__(self, architecture: str, config: ClassificationConfig) -> None:
        self.arch = architecture
        self.cfg = config

    def fit(self, ctx: TrainContext) -> TrainOutcome:
        cfg, rep = self.cfg, ctx.reporter
        seed_everything(cfg.seed)
        device = resolve_device(ctx.device)
        dataset = ctx.dataset.with_default_splits(cfg.val_split, seed=cfg.seed)
        classes = dataset.class_names
        multi_label = dataset.multi_label
        train_samples, val_samples = dataset.split("train"), dataset.split("val")
        if not train_samples:
            raise ValueError("No training samples after applying splits")
        rep.log(f"Device: {device} | classes: {classes} | train={len(train_samples)} val={len(val_samples)}")

        train_tf = build_image_transform(cfg.image_size, True, cfg.augmentation)
        eval_tf = build_image_transform(cfg.image_size, False)
        workers = 0 if device == "cpu" and len(train_samples) < 256 else cfg.num_workers
        train_loader = make_loader(ClassificationDataset(train_samples, classes, train_tf, multi_label),
                                   cfg.batch_size, True, workers, device)
        val_loader = make_loader(ClassificationDataset(val_samples, classes, eval_tf, multi_label),
                                 cfg.batch_size, False, workers, device) if val_samples else None

        model = build_classifier(self.arch, len(classes), cfg.pretrained, cfg.dropout, cfg.freeze_backbone).to(device)
        loss_fn = _loss_fn(cfg, multi_label)
        optimizer = build_optimizer(cfg.optimizer, model.parameters(), cfg.learning_rate, cfg.weight_decay,
                                    cfg.momentum)
        scheduler = build_scheduler(cfg.scheduler, optimizer, cfg.epochs)
        use_amp = cfg.mixed_precision and device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        monitor = cfg.early_stopping.monitor if val_loader else "train_loss"
        mode = "min" if monitor.endswith("loss") else "max"
        stopper = EarlyStopper(cfg.early_stopping.patience, mode, cfg.early_stopping.min_delta)
        ckpt_dir = ctx.workspace.checkpoints_dir
        best_path, last_path = ckpt_dir / "best.pt", ckpt_dir / "last.pt"
        history: list[dict[str, Any]] = []
        best_metrics: dict[str, float] = {}
        steps_per_epoch = len(train_loader)
        epoch = 0

        def save(path: Path, epoch_no: int, metrics: dict[str, float]) -> None:
            torch.save({
                "architecture": self.arch, "classes": classes, "multi_label": multi_label,
                "image_size": cfg.image_size, "state_dict": model.state_dict(), "epoch": epoch_no,
                "metrics": metrics, "config": cfg.model_dump(mode="json"),
            }, path)

        try:
            for epoch in range(1, cfg.epochs + 1):
                model.train()
                t0, running, seen = time.time(), 0.0, 0
                for step, (images, target) in enumerate(train_loader, 1):
                    rep.check_cancelled()
                    images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", enabled=use_amp):
                        loss = loss_fn(model(images), target)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    running += float(loss) * images.size(0)
                    seen += images.size(0)
                    rep.progress(epoch=epoch, total_epochs=cfg.epochs, step=step, total_steps=steps_per_epoch)
                if scheduler:
                    scheduler.step()
                record: dict[str, float] = {"train_loss": running / max(seen, 1),
                                            "lr": optimizer.param_groups[0]["lr"],
                                            "epoch_time_s": time.time() - t0}
                if val_loader:
                    probs, targets, val_loss = _predict(model, val_loader, device, multi_label, loss_fn, rep)
                    m = _metrics(probs, targets, classes, multi_label, cfg.multi_label_threshold)
                    record.update({"val_loss": val_loss, "val_accuracy": m["accuracy"], "val_precision": m["precision"],
                                   "val_recall": m["recall"], "val_f1": m["f1"]})
                record.update(cuda_memory_stats(device))
                history.append({"epoch": epoch, **record})
                rep.metrics(record, epoch=epoch, phase="epoch")
                rep.log(f"epoch {epoch}/{cfg.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in record.items()))

                is_best, stop = stopper.step(record[monitor])
                if is_best or not cfg.checkpoint.save_best:
                    best_metrics = dict(record)
                    save(best_path, epoch, record)
                    rep.checkpoint(best_path, {"epoch": epoch, "monitor": monitor, "value": record[monitor]})
                if cfg.checkpoint.save_every_n_epochs and epoch % cfg.checkpoint.save_every_n_epochs == 0:
                    periodic = ckpt_dir / f"epoch_{epoch:04d}.pt"
                    save(periodic, epoch, record)
                    rep.checkpoint(periodic, {"epoch": epoch})
                if cfg.early_stopping.enabled and stop:
                    rep.log(f"Early stopping at epoch {epoch} ({monitor} did not improve for "
                            f"{cfg.early_stopping.patience} epochs)")
                    break
            save(last_path, epoch, history[-1] if history else {})
        finally:
            del model, optimizer
            release_memory()

        return TrainOutcome(
            checkpoint_path=best_path if best_path.exists() else last_path,
            metrics=best_metrics,
            history=history,
            epochs_completed=epoch,
            model_meta={"architecture": self.arch, "classes": classes, "multi_label": multi_label,
                        "image_size": cfg.image_size, "monitor": monitor},
        )


def load_checkpoint_model(checkpoint_path: Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_classifier(ckpt["architecture"], len(ckpt["classes"]), pretrained=False,
                             dropout=ckpt["config"].get("dropout", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


class ClassificationEvaluator(Evaluator):
    def __init__(self, config: ClassificationConfig) -> None:
        self.cfg = config

    def evaluate(self, ctx: TrainContext, outcome: TrainOutcome) -> EvaluationReport:
        device = resolve_device(ctx.device)
        split = "test" if ctx.dataset.split("test") else "val"
        samples = ctx.dataset.split(split)
        if not samples:
            return EvaluationReport(split="none", metrics={}, details={"note": "no test/val samples to evaluate"})
        model, ckpt = load_checkpoint_model(outcome.checkpoint_path, device)
        classes, multi_label = ckpt["classes"], ckpt["multi_label"]
        loader = make_loader(ClassificationDataset(samples, classes, build_image_transform(ckpt["image_size"], False),
                                                   multi_label), self.cfg.batch_size, False, 0, device)
        probs, targets, _ = _predict(model, loader, device, multi_label, reporter=ctx.reporter)
        m = _metrics(probs, targets, classes, multi_label, self.cfg.multi_label_threshold)
        scalar = {k: v for k, v in m.items() if isinstance(v, float)}
        details = {k: v for k, v in m.items() if not isinstance(v, float)}
        if not multi_label:
            details["samples"] = [{"id": s.id, "true": s.labels[0], "pred": classes[int(p.argmax())],
                                   "confidence": float(p.max())} for s, p in zip(samples, probs)][:500]
        del model
        release_memory()
        return EvaluationReport(split=split, metrics=scalar, details=details, num_samples=len(samples))


def build_export_spec(checkpoint_path: Path, model_meta: dict) -> ExportSpec:
    model, ckpt = load_checkpoint_model(checkpoint_path, "cpu")
    size = int(ckpt["image_size"])
    multi = bool(ckpt["multi_label"])
    return ExportSpec(
        module=model,
        example_input=torch.randn(1, 3, size, size),
        input=TensorSpec(name="images", shape=["batch", 3, size, size], dtype="float32"),
        outputs=[OutputSpec(name="logits", kind="logits", shape=["batch", len(ckpt["classes"])])],
        preprocessing=PreprocessingSpec(resize=(size, size), normalization={"mean": IMAGENET_MEAN, "std": IMAGENET_STD}),
        postprocessing=PostprocessingSpec(type="sigmoid" if multi else "softmax",
                                          threshold=ckpt["config"].get("multi_label_threshold", 0.5) if multi else None),
        classes=list(ckpt["classes"]),
        extra={"builder": "classification", "architecture_kwargs": {"num_classes": len(ckpt["classes"]),
                                                                    "dropout": ckpt["config"].get("dropout", 0.0)}},
    )
