"""Built-in lightweight anomaly baseline (PaDiM-style, diagonal covariance).

ResNet features (layer1+layer2) → per-location Gaussian (mean, diagonal variance) fitted on normal
images → squared normalized distance map. Fully exportable to ONNX (outputs anomaly_map, anomaly_score).
Exists so the anomaly pipeline works and is testable without Anomalib; Anomalib remains the primary framework.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.ml.anomaly.config import FeatureGaussianConfig
from app.ml.anomaly.dataset import make_anomaly_splits
from app.ml.common.torch_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_image_transform,
    load_mask,
    load_rgb,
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
from app.ml.evaluators.metrics import best_f1_threshold, binary_metrics_at, roc_auc


class FeatureGaussianModel(nn.Module):
    def __init__(self, backbone: str = "resnet18", pretrained: bool = False, smoothing_kernel: int = 5,
                 image_size: int = 256) -> None:
        super().__init__()
        import torchvision

        net = getattr(torchvision.models, backbone)(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        with torch.no_grad():
            self.eval()
            feats = self._features(torch.zeros(1, 3, image_size, image_size))
        shape = (1, *feats.shape[1:])  # per-location statistics: [1, C, h, w]
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("inv_var", torch.ones(shape))
        self.k = smoothing_kernel if smoothing_kernel % 2 == 1 else smoothing_kernel + 1
        for p in self.parameters():
            p.requires_grad = False

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.layer1(self.stem(x))
        f2 = self.layer2(f1)
        f2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f1, f2], dim=1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self._features(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self._features(x)
        dist = ((f - self.mean) ** 2 * self.inv_var).mean(dim=1, keepdim=True)
        if self.k > 1:
            dist = F.avg_pool2d(dist, self.k, stride=1, padding=self.k // 2, count_include_pad=False)
        amap = F.interpolate(dist, size=x.shape[-2:], mode="bilinear", align_corners=False)
        score = amap.flatten(1).amax(dim=1)
        return amap, score


class _ImageDataset(Dataset):
    def __init__(self, samples, transform) -> None:
        self.samples, self.transform = samples, transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        return self.transform(load_rgb(self.samples[i].image_path)), i


def _run(model: FeatureGaussianModel, samples, transform, batch_size: int, device: str, reporter=None):
    loader = DataLoader(_ImageDataset(samples, transform), batch_size=batch_size, shuffle=False)
    maps, scores = [], []
    with torch.no_grad():
        for images, _ in loader:
            if reporter is not None:
                reporter.check_cancelled()
            amap, score = model(images.to(device))
            maps.append(amap.cpu().numpy()[:, 0])
            scores.append(score.cpu().numpy())
    if not scores:
        return np.zeros((0, 1, 1), np.float32), np.zeros((0,), np.float32)
    return np.concatenate(maps), np.concatenate(scores)


def _normalizer(params: dict[str, Any]):
    def norm(x, kind: str):
        if params.get("method") != "min_max":
            return x
        lo, hi = params[f"{kind}_min"], params[f"{kind}_max"]
        return np.clip((np.asarray(x) - lo) / max(hi - lo, 1e-12), 0, 1)

    return norm


def _pixel_metrics(samples, maps_norm: np.ndarray, threshold: float) -> dict[str, float]:
    gts, preds = [], []
    for s, amap in zip(samples, maps_norm):
        h, w = amap.shape
        if s.anomaly_label == "anomalous" and s.mask_path:
            from PIL import Image

            with Image.open(s.mask_path) as m:
                gt = np.array(m.convert("L").resize((w, h), Image.NEAREST)) > 127
        elif s.anomaly_label == "normal":
            gt = np.zeros((h, w), bool)
        else:
            continue
        gts.append(gt[::4, ::4].ravel())
        preds.append(amap[::4, ::4].ravel())
    if not gts or not np.concatenate(gts).any():
        return {}
    gt, pr = np.concatenate(gts), np.concatenate(preds)
    out = {"pixel_auroc": roc_auc(gt, pr) or 0.0}
    m = binary_metrics_at(gt, pr, threshold)
    out["pixel_f1"] = m["f1"]
    inter = float(((pr >= threshold) & gt).sum())
    union = float(((pr >= threshold) | gt).sum())
    out["pixel_iou"] = inter / union if union else 0.0
    return out


class FeatureGaussianTrainer(Trainer):
    def __init__(self, config: FeatureGaussianConfig) -> None:
        self.cfg = config

    def fit(self, ctx: TrainContext) -> TrainOutcome:
        cfg, rep = self.cfg, ctx.reporter
        seed_everything(cfg.seed)
        device = resolve_device(ctx.device)
        splits = make_anomaly_splits(ctx.dataset, cfg.normal_holdout, cfg.seed)
        for w in splits.warnings:
            rep.log(w, "warning")
        if not splits.train:
            raise ValueError("No normal training images")
        rep.log(f"Device: {device} | normal train={len(splits.train)} | val={len(splits.val)} | test={len(splits.test)}")
        model = FeatureGaussianModel(cfg.backbone, cfg.pretrained, cfg.smoothing_kernel, cfg.image_size).to(device).eval()
        tf = build_image_transform(cfg.image_size, False)
        loader = DataLoader(_ImageDataset(splits.train, tf), batch_size=cfg.batch_size, shuffle=False)
        rep.progress(epoch=1, total_epochs=1, step=0, total_steps=len(loader), message="Extracting features")
        n, s1, s2 = 0, None, None
        with torch.no_grad():
            for step, (images, _) in enumerate(loader, 1):
                rep.check_cancelled()
                f = model.features(images.to(device)).double()
                s1 = f.sum(0) if s1 is None else s1 + f.sum(0)
                s2 = (f**2).sum(0) if s2 is None else s2 + (f**2).sum(0)
                n += f.shape[0]
                rep.progress(epoch=1, total_epochs=1, step=step, total_steps=len(loader))
        mean = s1 / n
        var = (s2 / n - mean**2).clamp_min(0) + 1e-2
        model.mean.copy_(mean.float().unsqueeze(0))
        model.inv_var.copy_((1.0 / var).float().unsqueeze(0))

        rep.progress(message="Calibrating normalization and threshold")
        _, train_scores = _run(model, splits.train, tf, cfg.batch_size, device, rep)
        val_maps, val_scores = _run(model, splits.val, tf, cfg.batch_size, device, rep)
        val_labels = np.array([s.anomaly_label == "anomalous" for s in splits.val])
        normal_scores = np.concatenate([train_scores, val_scores[~val_labels]]) if len(val_scores) else train_scores
        all_scores = np.concatenate([train_scores, val_scores])
        hi = float(all_scores.max()) if val_labels.any() else float(normal_scores.max()) * 1.5
        norm_params: dict[str, Any] = {"method": cfg.normalization}
        if cfg.normalization == "min_max":
            lo = float(normal_scores.min())
            norm_params.update({"score_min": lo, "score_max": hi, "map_min": 0.0, "map_max": hi})
        norm = _normalizer(norm_params)

        if cfg.threshold_mode == "manual":
            threshold, how = cfg.manual_threshold, "manual"
        elif val_labels.any() and (~val_labels).any():
            threshold, _ = best_f1_threshold(val_labels, norm(val_scores, "score"))
            how = "best_f1_on_validation"
        else:
            threshold = float(norm(np.percentile(normal_scores, cfg.normal_percentile), "score"))
            how = f"p{cfg.normal_percentile:g}_of_normal_scores"
        threshold = float(min(max(threshold, 1e-4), 0.9999)) if cfg.normalization == "min_max" else float(threshold)
        rep.log(f"Threshold {threshold:.4f} ({how})")

        metrics: dict[str, float] = {"threshold": threshold, "train_score_mean": float(train_scores.mean())}
        if len(val_scores):
            vs = norm(val_scores, "score")
            auroc = roc_auc(val_labels, vs)
            if auroc is not None:
                metrics["val_image_auroc"] = auroc
            metrics.update({f"val_image_{k}": v for k, v in binary_metrics_at(val_labels, vs, threshold).items()})
            metrics.update({f"val_{k}": v for k, v in _pixel_metrics(splits.val, norm(val_maps, "map"), threshold).items()})
        rep.metrics(metrics, epoch=1, phase="epoch")

        ckpt_path = ctx.workspace.checkpoints_dir / "best.pt"
        meta = {"architecture": "feature_gaussian", "backbone": cfg.backbone, "image_size": cfg.image_size,
                "smoothing_kernel": cfg.smoothing_kernel, "normalization": norm_params, "threshold": threshold,
                "threshold_method": how, "classes": ["normal", "anomalous"]}
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "meta": meta, "config": cfg.model_dump(mode="json")}, ckpt_path)
        rep.checkpoint(ckpt_path, {"epoch": 1})
        del model
        release_memory()
        return TrainOutcome(checkpoint_path=ckpt_path, metrics=metrics, history=[{"epoch": 1, **metrics}],
                            model_meta=meta, epochs_completed=1)


def load_feature_gaussian(checkpoint_path: Path, device: str = "cpu") -> tuple[FeatureGaussianModel, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    # The checkpoint holds the full state (backbone + Gaussian stats): no weight download needed.
    model = FeatureGaussianModel(meta["backbone"], False, meta["smoothing_kernel"], int(meta["image_size"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


class FeatureGaussianEvaluator(Evaluator):
    def __init__(self, config: FeatureGaussianConfig) -> None:
        self.cfg = config

    def evaluate(self, ctx: TrainContext, outcome: TrainOutcome) -> EvaluationReport:
        device = resolve_device(ctx.device)
        splits = make_anomaly_splits(ctx.dataset, self.cfg.normal_holdout, self.cfg.seed)
        samples = splits.test
        if not samples:
            return EvaluationReport(split="none", metrics={}, details={"note": "no evaluation images"})
        model, meta = load_feature_gaussian(outcome.checkpoint_path, device)
        maps, scores = _run(model, samples, build_image_transform(meta["image_size"], False), self.cfg.batch_size,
                            device, ctx.reporter)
        norm = _normalizer(meta["normalization"])
        labels = np.array([s.anomaly_label == "anomalous" for s in samples])
        ns = norm(scores, "score")
        thr = meta["threshold"]
        metrics = {f"image_{k}": v for k, v in binary_metrics_at(labels, ns, thr).items()}
        auroc = roc_auc(labels, ns)
        if auroc is not None:
            metrics["image_auroc"] = auroc
        metrics.update(_pixel_metrics(samples, norm(maps, "map"), thr))
        details = {"threshold": thr, "samples": [
            {"id": s.id, "label": s.anomaly_label, "score": float(v), "predicted": bool(v >= thr)}
            for s, v in zip(samples, ns)][:500]}
        del model
        release_memory()
        split = "test" if any(s.split == "test" for s in samples) else "holdout"
        return EvaluationReport(split=split, metrics=metrics, details=details, num_samples=len(samples))


def build_export_spec(checkpoint_path: Path) -> ExportSpec:
    model, meta = load_feature_gaussian(checkpoint_path, "cpu")
    size = int(meta["image_size"])
    return ExportSpec(
        module=model,
        example_input=torch.randn(1, 3, size, size),
        input=TensorSpec(name="images", shape=["batch", 3, size, size]),
        outputs=[OutputSpec(name="anomaly_map", kind="anomaly_map", shape=["batch", 1, size, size]),
                 OutputSpec(name="anomaly_score", kind="anomaly_score", shape=["batch"])],
        preprocessing=PreprocessingSpec(resize=(size, size), normalization={"mean": IMAGENET_MEAN, "std": IMAGENET_STD}),
        postprocessing=PostprocessingSpec(type="anomaly", threshold=meta["threshold"],
                                          params={"normalization": meta["normalization"],
                                                  "pixel_threshold": meta["threshold"]}),
        classes=["normal", "anomalous"],
        extra={"threshold_method": meta["threshold_method"], "backbone": meta["backbone"]},
    )
