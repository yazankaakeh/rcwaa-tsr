"""Training / inference loops (method-agnostic)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    t = cfg["train"]
    if t["optimizer"] != "adamw":
        raise ValueError(f"Unsupported optimizer {t['optimizer']!r}")
    return torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])


def build_scheduler(optimizer, steps_per_epoch: int, cfg: dict):
    """Per-step linear warm-up then cosine decay to 0."""
    t = cfg["train"]
    total = t["epochs"] * steps_per_epoch
    warmup = int(t["warmup_epochs"] * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader: DataLoader, optimizer, scheduler, scaler, criterion,
                    device: torch.device, amp: bool, grad_clip_norm: float | None = None,
                    batch_hook=None) -> dict:
    """``batch_hook(x, y) -> x`` applies GPU-side augmentation to the training batch only."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    t0 = time.time()
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if batch_hook is not None:
            x = batch_hook(x, y)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss: {loss.item()}")
        scaler.scale(loss).backward()
        if grad_clip_norm:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        seen += bs
    return {
        "train_loss": total_loss / seen,
        "train_acc": correct / seen,  # on the (possibly augmented) training stream
        "lr": optimizer.param_groups[0]["lr"],
        "epoch_time_s": time.time() - t0,
    }


@torch.no_grad()
def predict(model, loader: DataLoader, device: torch.device, amp: bool):
    """Returns float32 logits, int targets and global sample indices."""
    model.eval()
    all_logits, all_y, all_idx = [], [], []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        all_logits.append(logits.float().cpu())
        all_y.append(y)
        all_idx.append(idx)
    return (torch.cat(all_logits).numpy().astype(np.float32),
            torch.cat(all_y).numpy(),
            torch.cat(all_idx).numpy())
