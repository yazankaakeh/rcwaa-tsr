"""Corruption-robustness evaluation and per-(class, corruption, severity) error.

Evaluation images are held on the GPU once (they are small at 64x64), corrupted
deterministically per condition (seeded generator, fixed order), and predicted.
Used for (a) controller feedback on the probe split and (b) the final robustness
report on val (development) or test (Phase 7 only).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..augment.corruptions import FAMILIES, Normalizer, corrupt

SEEN = (1, 2, 3)
HELD_OUT = (4, 5)


@torch.no_grad()
def to_device_tensors(ds: Dataset, device, batch_size: int = 1024):
    xs, ys, ids = [], [], []
    for x, y, i in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        xs.append(x.to(device, dtype=torch.float16))
        ys.append(y)
        ids.append(i)
    return torch.cat(xs), torch.cat(ys).numpy(), torch.cat(ids).numpy()


def condition_seed(base: int, family: str | None, severity: int | None) -> int:
    if family is None:
        return base
    return base * 1000 + 17 * (FAMILIES.index(family) + 1) + severity


@torch.no_grad()
def predict_conditions(model, X: torch.Tensor, norm: Normalizer, conditions, amp: bool,
                       seed: int = 12345, batch_size: int = 1024) -> dict:
    """conditions: iterable of (family|None, severity|None). Returns {cond: pred ndarray}."""
    model.eval()
    out = {}
    for fam, sev in conditions:
        gen = torch.Generator(device=X.device)
        gen.manual_seed(condition_seed(seed, fam, sev))
        preds = []
        for i in range(0, len(X), batch_size):
            xb = X[i:i + batch_size]
            if fam is not None:
                xb = norm.from01(corrupt(norm.to01(xb), fam, sev, gen))
            with torch.autocast(device_type=X.device.type, enabled=amp):
                preds.append(model(xb.float()).argmax(1).cpu())
        out[(fam, sev)] = torch.cat(preds).numpy()
    return out


def all_conditions(severities=(1, 2, 3, 4, 5), include_clean: bool = True):
    conds = [(None, None)] if include_clean else []
    conds += [(f, s) for f in FAMILIES for s in severities]
    return conds


def cell_error(preds: dict, y: np.ndarray, num_classes: int, severities=SEEN) -> np.ndarray:
    """(K, C, S) error rate per class x family x severity. Classes absent -> NaN."""
    err = np.full((num_classes, len(FAMILIES), len(severities)), np.nan)
    counts = np.bincount(y, minlength=num_classes)
    for ci, f in enumerate(FAMILIES):
        for si, s in enumerate(severities):
            wrong = (preds[(f, s)] != y).astype(np.float64)
            err[:, ci, si] = np.bincount(y, weights=wrong, minlength=num_classes) / np.maximum(counts, 1)
    err[counts == 0] = np.nan
    return err


def _per_class_acc(pred, y, k):
    counts = np.bincount(y, minlength=k)
    acc = np.bincount(y, weights=(pred == y).astype(float), minlength=k) / np.maximum(counts, 1)
    acc[counts == 0] = np.nan
    return acc


def robust_report(preds: dict, y: np.ndarray, num_classes: int) -> dict:
    rep = {"clean_accuracy": float((preds[(None, None)] == y).mean())}
    acc = {f"{f}_s{s}": float((preds[(f, s)] == y).mean())
           for f in FAMILIES for s in range(1, 6) if (f, s) in preds}
    rep["per_condition"] = acc
    for name, sevs in (("seen", SEEN), ("heldout", HELD_OUT)):
        conds = [(f, s) for f in FAMILIES for s in sevs if (f, s) in preds]
        if not conds:
            continue
        rep[f"mean_corr_acc_{name}"] = float(np.mean([(preds[c] == y).mean() for c in conds]))
        pcs = np.stack([_per_class_acc(preds[c], y, num_classes) for c in conds])      # (n_cond, K)
        class_mean = np.nanmean(pcs, axis=0)
        rep[f"worst_class_corr_acc_{name}"] = float(np.nanmin(class_mean))
        cell = np.stack([np.nanmean(np.stack([_per_class_acc(preds[(f, s)], y, num_classes)
                                              for s in sevs]), axis=0) for f in FAMILIES])  # (C, K)
        rep[f"worst_cell_acc_{name}"] = float(np.nanmin(cell))
        for f in FAMILIES:
            rep[f"{f}_acc_{name}"] = float(np.mean([(preds[(f, s)] == y).mean() for s in sevs]))
    return rep


ROBUST_KEYS = ("clean_accuracy", "mean_corr_acc_seen", "mean_corr_acc_heldout",
               "worst_class_corr_acc_seen", "worst_class_corr_acc_heldout",
               "worst_cell_acc_seen", "worst_cell_acc_heldout")
