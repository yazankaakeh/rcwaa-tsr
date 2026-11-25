"""Corruption-allocation policies: fixed-probability baseline and the RC-WAA controller.

Both policies decide, for every training image of class k, whether to corrupt it and
with which (family, severity). Both spend the **same expected corruption budget**:

    sum_k pi_k * sum_c P[k, c] = rho          (pi_k = class frequency in train)

* ``fixed``  : P[k, c] = rho / C, severities uniform over the training severities.
* ``rcwaa``  : P and severity distribution Q are driven by an EMA of the per-(class,
               corruption, severity) error measured on the probe split (feedback), with
               lower/upper bounds, and scaled down by the clean-accuracy safeguard.

Ablations (PROTOCOL §7) are switches on ``rcwaa``:
  class_aware=False  -> error averaged over classes, allocation shared by all classes
  adaptive=False     -> allocation set once from a precomputed error tensor, never updated
  safeguard=False    -> no intensity reduction
"""
from __future__ import annotations

import numpy as np
import torch

from .corruptions import FAMILIES


class AllocationPolicy:
    def __init__(self, num_classes: int, class_freq: np.ndarray, cfg: dict):
        a = cfg
        self.method = a["method"]
        self.K, self.C = num_classes, len(FAMILIES)
        self.train_sev = list(a["train_severities"])
        self.S = len(self.train_sev)
        self.rho = float(a["rho"])
        self.pi = np.asarray(class_freq, dtype=np.float64) / np.sum(class_freq)

        c = a.get("controller", {})
        self.class_aware = bool(c.get("class_aware", True))
        self.adaptive = bool(c.get("adaptive", True))
        self.gamma = float(c.get("gamma", 1.0))
        self.ema = float(c.get("ema", 0.5))
        self.eps = float(c.get("eps", 0.02))
        self.pmin_frac = float(c.get("pmin_frac", 0.25))
        self.pmax_frac = float(c.get("pmax_frac", 4.0))
        self.row_cap = float(c.get("row_cap", 0.95))
        self.sev_mix = float(c.get("sev_uniform_mix", 0.5))

        s = a.get("safeguard", {})
        self.use_safeguard = self.method == "rcwaa" and bool(s.get("enabled", True))
        self.tau = float(s.get("tau", 0.01))
        self.eta = float(s.get("eta", 10.0))
        self.mu = 0.0

        self.E = None  # EMA error (K, C, S)
        self.P = np.full((self.K, self.C), self.rho / self.C)
        self.Q = np.full((self.K, self.C, self.S), 1.0 / self.S)
        self._dev_cache = None

    # ------------------------------------------------------------------ state
    @property
    def scale(self) -> float:
        return 1.0 / (1.0 + self.mu)

    def state_dict(self) -> dict:
        return {"E": self.E, "P": self.P, "Q": self.Q, "mu": self.mu}

    def load_state_dict(self, st: dict) -> None:
        self.E, self.P, self.Q, self.mu = st["E"], st["P"], st["Q"], st["mu"]
        self._dev_cache = None

    def summary(self) -> dict:
        row = self.P.sum(1)
        return {"policy_mu": self.mu, "policy_scale": self.scale,
                "policy_budget": float((self.pi * row).sum()),
                "policy_p_min": float(self.P.min()), "policy_p_max": float(self.P.max()),
                "policy_row_max": float(row.max())}

    # ------------------------------------------------------------------ allocation
    def _budget_normalise(self, score: np.ndarray, target: float) -> np.ndarray:
        lo = self.pmin_frac * target / self.C
        hi = min(self.pmax_frac * target / self.C, self.row_cap)

        def alloc(lam):
            p = np.clip(lam * score, lo, hi)
            r = p.sum(1, keepdims=True)
            return np.where(r > self.row_cap, p * self.row_cap / r, p)

        def spent(lam):
            return float((self.pi * alloc(lam).sum(1)).sum())

        a, b = 0.0, 1.0
        while spent(b) < target and b < 1e9:
            b *= 2
        for _ in range(60):
            m = 0.5 * (a + b)
            a, b = (m, b) if spent(m) < target else (a, m)
        return alloc(b)

    def set_error(self, err: np.ndarray) -> None:
        """err: (K, C, S) error rates on the probe split for the training severities."""
        err = np.asarray(err, dtype=np.float64)
        err = np.where(np.isnan(err), np.nanmean(err), err)
        if not self.class_aware:
            shared = np.tensordot(self.pi, err, axes=(0, 0))          # (C, S)
            err = np.broadcast_to(shared, err.shape).copy()
        self.E = err if self.E is None else self.ema * self.E + (1 - self.ema) * err
        self._reallocate()

    def _reallocate(self) -> None:
        if self.method != "rcwaa" or self.E is None:
            return
        cell = (self.E.mean(2) + self.eps) ** self.gamma                # (K, C)
        self.P = self._budget_normalise(cell, self.rho * self.scale)
        sev = self.E + 1e-6
        sev = sev / sev.sum(2, keepdims=True)
        self.Q = self.sev_mix / self.S + (1 - self.sev_mix) * sev
        self._dev_cache = None

    def feedback(self, err: np.ndarray | None, clean_acc: float | None, ref_acc: float | None) -> None:
        """Called after each epoch (rcwaa only)."""
        if self.method != "rcwaa":
            return
        if self.use_safeguard and clean_acc is not None and ref_acc is not None:
            violation = (ref_acc - clean_acc) - self.tau
            self.mu = max(0.0, self.mu + self.eta * violation)
        if self.adaptive and err is not None:
            self.set_error(err)
        else:
            self._reallocate()   # safeguard scale may have changed

    # ------------------------------------------------------------------ sampling
    def _device_tables(self, device):
        if self._dev_cache is None or self._dev_cache[0] != device:
            P = torch.tensor(self.P, dtype=torch.float32, device=device)
            Q = torch.tensor(self.Q, dtype=torch.float32, device=device)
            sev = torch.tensor(self.train_sev, dtype=torch.long, device=device)
            self._dev_cache = (device, P, Q, sev)
        return self._dev_cache[1:]

    @torch.no_grad()
    def sample(self, y: torch.Tensor, gen: torch.Generator):
        """Returns (fam_idx, severity) per sample; fam_idx = -1 means clean."""
        P, Q, sev_vals = self._device_tables(y.device)
        p = P[y]                                                       # (B, C)
        p_any = p.sum(1)
        corrupt = torch.rand(p_any.shape, generator=gen, device=y.device) < p_any
        fam = torch.multinomial(p.clamp_min(1e-12), 1, generator=gen).squeeze(1)
        q = Q[y, fam]                                                  # (B, S)
        s = sev_vals[torch.multinomial(q, 1, generator=gen).squeeze(1)]
        fam = torch.where(corrupt, fam, torch.full_like(fam, -1))
        return fam, s
