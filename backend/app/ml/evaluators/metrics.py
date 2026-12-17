"""Framework-agnostic metrics implemented with NumPy (no sklearn dependency)."""
from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    valid = (y_true >= 0) & (y_true < num_classes)
    idx = num_classes * y_true[valid] + y_pred[valid]
    return np.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def _prf_from_cm(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def classification_metrics(y_true, y_pred, class_names: list[str]) -> dict[str, Any]:
    n = len(class_names)
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), n)
    precision, recall, f1, support = _prf_from_cm(cm)
    present = support > 0
    total = cm.sum()
    return {
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "precision": float(precision[present].mean()) if present.any() else 0.0,
        "recall": float(recall[present].mean()) if present.any() else 0.0,
        "f1": float(f1[present].mean()) if present.any() else 0.0,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                   "support": int(support[i])}
            for i, name in enumerate(class_names)
        },
    }


def multilabel_metrics(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_prob) >= threshold
    tp = (y_true & y_pred).sum(axis=0).astype(float)
    fp = (~y_true & y_pred).sum(axis=0).astype(float)
    fn = (y_true & ~y_pred).sum(axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {
        "accuracy": float((y_true == y_pred).all(axis=1).mean()) if len(y_true) else 0.0,  # exact match
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                      for i, name in enumerate(class_names)},
    }


def segmentation_metrics(cm: np.ndarray, class_names: list[str], ignore_background: bool = False) -> dict[str, Any]:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    iou = np.divide(tp, tp + fp + fn, out=np.full_like(tp, np.nan), where=(tp + fp + fn) > 0)
    dice = np.divide(2 * tp, 2 * tp + fp + fn, out=np.full_like(tp, np.nan), where=(2 * tp + fp + fn) > 0)
    sel = slice(1, None) if ignore_background and len(tp) > 1 else slice(None)
    total = cm.sum()
    return {
        "pixel_accuracy": float(tp.sum() / total) if total else 0.0,
        "mean_iou": float(np.nanmean(iou[sel])) if np.isfinite(iou[sel]).any() else 0.0,
        "mean_dice": float(np.nanmean(dice[sel])) if np.isfinite(dice[sel]).any() else 0.0,
        "per_class": {name: {"iou": None if np.isnan(iou[i]) else float(iou[i]),
                             "dice": None if np.isnan(dice[i]) else float(dice[i])}
                      for i, name in enumerate(class_names)},
    }


def roc_auc(labels, scores) -> float | None:
    """Rank-based AUROC (Mann-Whitney U) with tie handling. None if only one class present."""
    labels = np.asarray(labels).astype(bool).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_f1_threshold(labels, scores) -> tuple[float, float]:
    """Return (threshold, f1) maximizing F1 over candidate thresholds."""
    labels = np.asarray(labels).astype(bool).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if labels.sum() == 0:
        return (float(scores.max()) if len(scores) else 0.5), 0.0
    best = (float(np.median(scores)), 0.0)
    for t in np.unique(scores):
        pred = scores >= t
        tp = (pred & labels).sum()
        fp = (pred & ~labels).sum()
        fn = (~pred & labels).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def binary_metrics_at(labels, scores, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels).astype(bool).ravel()
    pred = np.asarray(scores, dtype=float).ravel() >= threshold
    tp = float((pred & labels).sum())
    fp = float((pred & ~labels).sum())
    fn = float((~pred & labels).sum())
    tn = float((~pred & ~labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / max(len(labels), 1), "precision": precision, "recall": recall, "f1": f1}
