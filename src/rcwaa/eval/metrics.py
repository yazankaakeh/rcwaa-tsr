"""Classification metrics in NumPy (D-012).

Conventions
-----------
* Macro averages are taken over classes **present in the evaluated targets**.
* Precision of a class that is never predicted is defined as 0.
* ECE uses equal-width confidence bins on the max softmax probability.
"""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm  # rows = true, cols = predicted


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def classification_metrics(logits: np.ndarray, y_true: np.ndarray, num_classes: int,
                           ece_bins: int = 15) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = softmax(logits.astype(np.float64))
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, num_classes)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    present = support > 0

    recall = np.divide(tp, support, out=np.full(num_classes, np.nan), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(num_classes), where=predicted > 0)
    denom = precision + np.nan_to_num(recall)
    f1 = np.divide(2 * precision * np.nan_to_num(recall), denom,
                   out=np.zeros(num_classes), where=denom > 0)
    f1[~present] = np.nan
    precision = precision.copy()
    precision[~present] = np.nan

    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, None)).mean())

    return {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(np.nanmean(recall[present])),
        "macro_f1": float(np.nanmean(f1[present])),
        "nll": nll,
        "ece": expected_calibration_error(probs, y_true, ece_bins),
        "worst_class_recall": float(np.nanmin(recall[present])),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.astype(int).tolist(),
        },
        "confusion_matrix": cm.tolist(),
    }


SCALAR_KEYS = ("accuracy", "balanced_accuracy", "macro_f1", "nll", "ece", "worst_class_recall")


def scalar_view(metrics: dict, prefix: str = "") -> dict:
    return {f"{prefix}{k}": metrics[k] for k in SCALAR_KEYS}
