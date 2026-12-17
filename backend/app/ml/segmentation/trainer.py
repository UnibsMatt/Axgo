"""Semantic segmentation trainer / evaluator / export spec."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from app.ml.common.torch_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    EarlyStopper,
    build_optimizer,
    build_scheduler,
    cuda_memory_stats,
    load_rgb,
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
from app.ml.evaluators.metrics import confusion_matrix, segmentation_metrics
from app.ml.segmentation.config import SegmentationConfig
from app.ml.segmentation.models import build_segmenter


class SegmentationDataset(Dataset):
    def __init__(self, samples, size: int, num_classes: int, train: bool, aug=None) -> None:
        self.samples, self.size, self.num_classes, self.train, self.aug = samples, size, num_classes, train, aug
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = load_rgb(s.image_path).resize((self.size, self.size), Image.BILINEAR)
        with Image.open(s.mask_path) as m:
            mask = m.convert("L").resize((self.size, self.size), Image.NEAREST)
        if self.train and self.aug is not None:
            if self.aug.horizontal_flip and random.random() < 0.5:
                img, mask = img.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
            if self.aug.vertical_flip and random.random() < 0.5:
                img, mask = img.transpose(Image.FLIP_TOP_BOTTOM), mask.transpose(Image.FLIP_TOP_BOTTOM)
            if self.aug.rotation_degrees:
                angle = random.uniform(-self.aug.rotation_degrees, self.aug.rotation_degrees)
                img, mask = img.rotate(angle, Image.BILINEAR), mask.rotate(angle, Image.NEAREST)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.train and self.aug is not None and self.aug.color_jitter:
            j = self.aug.color_jitter
            x = (x * random.uniform(1 - j, 1 + j)).clamp(0, 1)
        x = (x - self.mean) / self.std
        y = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        if self.num_classes == 2:
            y = (y > 0).long() if y.max() > 1 else y
        y = y.clamp(0, self.num_classes - 1)
        return x, y


def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (denom + 1)).mean()


def _loss(name: str):
    ce = nn.CrossEntropyLoss()
    if name == "dice":
        return _dice_loss
    if name == "cross_entropy_dice":
        return lambda logits, y: ce(logits, y) + _dice_loss(logits, y)
    return ce


@torch.no_grad()
def _evaluate(model, loader, device, num_classes, loss_fn=None, reporter=None):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total, n = 0.0, 0
    for x, y in loader:
        if reporter is not None:
            reporter.check_cancelled()
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if loss_fn is not None:
            total += float(loss_fn(logits, y)) * x.size(0)
        n += x.size(0)
        cm += confusion_matrix(y.cpu().numpy(), logits.argmax(1).cpu().numpy(), num_classes)
    return cm, total / max(n, 1)


class SegmentationTrainer(Trainer):
    def __init__(self, architecture: str, config: SegmentationConfig) -> None:
        self.arch, self.cfg = architecture, config

    def fit(self, ctx: TrainContext) -> TrainOutcome:
        cfg, rep = self.cfg, ctx.reporter
        seed_everything(cfg.seed)
        device = resolve_device(ctx.device)
        ds = ctx.dataset.with_default_splits(cfg.val_split, seed=cfg.seed)
        classes = ds.class_names or ["background", "foreground"]
        nc = len(classes)
        train, val = ds.split("train"), ds.split("val")
        if not train:
            raise ValueError("No training image/mask pairs")
        rep.log(f"Device {device} | classes={classes} | train={len(train)} val={len(val)}")
        workers = 0 if device == "cpu" else cfg.num_workers
        train_loader = make_loader(SegmentationDataset(train, cfg.image_size, nc, True, cfg.augmentation),
                                   cfg.batch_size, True, workers, device)
        val_loader = make_loader(SegmentationDataset(val, cfg.image_size, nc, False), cfg.batch_size, False, workers,
                                 device) if val else None
        model = build_segmenter(self.arch, nc, cfg.pretrained).to(device)
        loss_fn = _loss(cfg.loss)
        opt = build_optimizer(cfg.optimizer, model.parameters(), cfg.learning_rate, cfg.weight_decay)
        sched = build_scheduler(cfg.scheduler, opt, cfg.epochs)
        use_amp = cfg.mixed_precision and device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        monitor = cfg.early_stopping.monitor if val_loader else "train_loss"
        stopper = EarlyStopper(cfg.early_stopping.patience, "min" if monitor.endswith("loss") else "max",
                               cfg.early_stopping.min_delta)
        best_path = ctx.workspace.checkpoints_dir / "best.pt"
        history, best, epoch = [], {}, 0

        def save(path: Path, ep: int, metrics: dict) -> None:
            torch.save({"architecture": self.arch, "classes": classes, "image_size": cfg.image_size,
                        "state_dict": model.state_dict(), "epoch": ep, "metrics": metrics,
                        "config": cfg.model_dump(mode="json")}, path)

        try:
            for epoch in range(1, cfg.epochs + 1):
                model.train()
                t0, running, seen = time.time(), 0.0, 0
                for step, (x, y) in enumerate(train_loader, 1):
                    rep.check_cancelled()
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", enabled=use_amp):
                        loss = loss_fn(model(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    running += float(loss) * x.size(0)
                    seen += x.size(0)
                    rep.progress(epoch=epoch, total_epochs=cfg.epochs, step=step, total_steps=len(train_loader))
                if sched:
                    sched.step()
                rec = {"train_loss": running / max(seen, 1), "lr": opt.param_groups[0]["lr"],
                       "epoch_time_s": time.time() - t0}
                if val_loader:
                    cm, vloss = _evaluate(model, val_loader, device, nc, loss_fn, rep)
                    m = segmentation_metrics(cm, classes, cfg.ignore_background_in_metrics)
                    rec.update({"val_loss": vloss, "val_mean_iou": m["mean_iou"], "val_mean_dice": m["mean_dice"],
                                "val_pixel_accuracy": m["pixel_accuracy"]})
                rec.update(cuda_memory_stats(device))
                history.append({"epoch": epoch, **rec})
                rep.metrics(rec, epoch=epoch, phase="epoch")
                rep.log(f"epoch {epoch}/{cfg.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in rec.items()))
                is_best, stop = stopper.step(rec[monitor])
                if is_best:
                    best = dict(rec)
                    save(best_path, epoch, rec)
                    rep.checkpoint(best_path, {"epoch": epoch, "monitor": monitor})
                if cfg.early_stopping.enabled and stop:
                    rep.log(f"Early stopping at epoch {epoch}")
                    break
        finally:
            del model, opt
            release_memory()
        return TrainOutcome(checkpoint_path=best_path, metrics=best, history=history, epochs_completed=epoch,
                            model_meta={"architecture": self.arch, "classes": classes, "image_size": cfg.image_size})


def load_segmenter(path: Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_segmenter(ckpt["architecture"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


class SegmentationEvaluator(Evaluator):
    def __init__(self, config: SegmentationConfig) -> None:
        self.cfg = config

    def evaluate(self, ctx: TrainContext, outcome: TrainOutcome) -> EvaluationReport:
        device = resolve_device(ctx.device)
        split = "test" if ctx.dataset.split("test") else "val"
        samples = ctx.dataset.split(split)
        if not samples:
            return EvaluationReport(split="none", metrics={}, details={"note": "no test/val samples"})
        model, ckpt = load_segmenter(outcome.checkpoint_path, device)
        classes = ckpt["classes"]
        loader = make_loader(SegmentationDataset(samples, ckpt["image_size"], len(classes), False),
                             self.cfg.batch_size, False, 0, device)
        cm, _ = _evaluate(model, loader, device, len(classes), reporter=ctx.reporter)
        m = segmentation_metrics(cm, classes, self.cfg.ignore_background_in_metrics)
        del model
        release_memory()
        return EvaluationReport(split=split, metrics={k: v for k, v in m.items() if isinstance(v, float)},
                                details={"per_class": m["per_class"], "confusion_matrix": cm.tolist()},
                                num_samples=len(samples))


def build_export_spec(checkpoint_path: Path) -> ExportSpec:
    model, ckpt = load_segmenter(checkpoint_path)
    size, nc = int(ckpt["image_size"]), len(ckpt["classes"])
    return ExportSpec(
        module=model,
        example_input=torch.randn(1, 3, size, size),
        input=TensorSpec(name="images", shape=["batch", 3, size, size]),
        outputs=[OutputSpec(name="logits", kind="segmentation_logits", shape=["batch", nc, size, size])],
        preprocessing=PreprocessingSpec(resize=(size, size), normalization={"mean": IMAGENET_MEAN, "std": IMAGENET_STD}),
        postprocessing=PostprocessingSpec(type="segmentation_argmax"),
        classes=list(ckpt["classes"]),
        extra={"builder": "segmentation", "architecture_kwargs": {"num_classes": nc}},
    )
