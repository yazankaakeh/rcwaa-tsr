"""Batched, GPU-friendly image corruptions (PROTOCOL §3.5).

All functions take images in **[0, 1]** (B, 3, H, W) at the model's input
resolution and return tensors in [0, 1]. The label is never changed.

Families: motion_blur, gaussian_noise, brightness, contrast.
Severity 1-5. Training / controller feedback use 1-3; 4-5 are held out.

Severity parameters are fixed here *before* Phase 3 (see DECISIONS D-013) and
are also written into every run's env so they are part of the record.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FAMILIES = ("motion_blur", "gaussian_noise", "brightness", "contrast")

# Index = severity - 1. Calibrated for 64x64 inputs; all levels keep the sign recognisable.
SEVERITY_PARAMS = {
    "motion_blur": [3, 5, 7, 9, 11],                 # blur length in pixels (odd)
    "gaussian_noise": [0.04, 0.07, 0.10, 0.14, 0.19],  # std in [0,1] units
    "brightness": [0.15, 0.25, 0.35, 0.45, 0.55],    # +d (brighten) or *(1-d) (darken)
    "contrast": [0.65, 0.50, 0.38, 0.28, 0.20],      # factor around the per-image mean
}


def _rand(shape, gen, device):
    return torch.rand(shape, generator=gen, device=device)


def motion_blur_kernels(length: int, angles: torch.Tensor) -> torch.Tensor:
    """Line kernels of a given length for a batch of angles -> (B, L, L), each sums to 1."""
    r = (length - 1) / 2.0
    coords = torch.arange(length, device=angles.device, dtype=torch.float32) - r
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    c = torch.cos(angles).view(-1, 1, 1)
    s = torch.sin(angles).view(-1, 1, 1)
    dist = (-s * xx + c * yy).abs()          # distance to the line through the centre
    proj = (c * xx + s * yy).abs()           # position along the line
    k = torch.clamp(1.0 - dist, min=0.0) * (proj <= r + 1e-6)
    return k / k.sum(dim=(1, 2), keepdim=True)


def motion_blur(x: torch.Tensor, length: int, gen: torch.Generator) -> torch.Tensor:
    b, ch, h, w = x.shape
    angles = _rand((b,), gen, x.device) * math.pi
    k = motion_blur_kernels(length, angles)                      # (B, L, L)
    weight = k.repeat_interleave(ch, dim=0).unsqueeze(1)          # (B*C, 1, L, L)
    pad = length // 2
    xp = F.pad(x.reshape(1, b * ch, h, w), (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(xp, weight.to(x.dtype), groups=b * ch).reshape(b, ch, h, w)


def gaussian_noise(x: torch.Tensor, std: float, gen: torch.Generator) -> torch.Tensor:
    return x + std * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)


def brightness(x: torch.Tensor, d: float, gen: torch.Generator) -> torch.Tensor:
    brighten = (_rand((x.shape[0], 1, 1, 1), gen, x.device) < 0.5).to(x.dtype)
    return brighten * (x + d) + (1 - brighten) * (x * (1 - d))


def contrast(x: torch.Tensor, c: float, gen: torch.Generator) -> torch.Tensor:
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - m) * c + m


_FUNCS = {"motion_blur": motion_blur, "gaussian_noise": gaussian_noise,
          "brightness": brightness, "contrast": contrast}


def corrupt(x: torch.Tensor, family: str, severity: int, gen: torch.Generator) -> torch.Tensor:
    """Apply one (family, severity) to the whole batch."""
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    p = SEVERITY_PARAMS[family][severity - 1]
    if family == "motion_blur" and x.shape[-1] != 64:
        # blur lengths are defined for 64x64; keep the same relative extent at other sizes
        p = int(round(p * x.shape[-1] / 64)) | 1
    return _FUNCS[family](x.float(), p, gen).clamp_(0.0, 1.0)


def corrupt_mixed(x: torch.Tensor, fam_idx: torch.Tensor, sev: torch.Tensor,
                  gen: torch.Generator) -> torch.Tensor:
    """Per-sample corruption. ``fam_idx`` = -1 means leave the image clean."""
    out = x.float().clone()
    for f, name in enumerate(FAMILIES):
        for s in range(1, 6):
            m = (fam_idx == f) & (sev == s)
            if m.any():
                idx = m.nonzero(as_tuple=True)[0]
                out[idx] = corrupt(out[idx], name, s, gen)
    return out


class Normalizer:
    """Moves between normalised model inputs and [0, 1] images on the device."""

    def __init__(self, mean, std, device):
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def to01(self, x):
        return x.float() * self.std + self.mean

    def from01(self, x):
        return (x - self.mean) / self.std
