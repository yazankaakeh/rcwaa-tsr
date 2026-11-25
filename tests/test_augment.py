import numpy as np
import torch

from rcwaa.augment.corruptions import FAMILIES, corrupt, corrupt_mixed, motion_blur_kernels
from rcwaa.augment.policy import AllocationPolicy

CFG = {"method": "rcwaa", "rho": 0.5, "train_severities": [1, 2, 3],
       "controller": {}, "safeguard": {"enabled": True, "tau": 0.01, "eta": 10.0}}


def _budget(p):
    return float((p.pi * p.P.sum(1)).sum())


def test_fixed_and_rcwaa_spend_same_budget():
    rng = np.random.default_rng(0)
    freq = rng.integers(50, 500, size=43)
    fixed = AllocationPolicy(43, freq, {**CFG, "method": "fixed"})
    ours = AllocationPolicy(43, freq, CFG)
    ours.set_error(rng.random((43, 4, 3)) ** 3)
    assert abs(_budget(fixed) - 0.5) < 1e-6
    assert abs(_budget(ours) - 0.5) < 1e-4
    assert ours.P.max() <= 0.5 + 1e-9 and ours.P.sum(1).max() <= 0.95 + 1e-9
    assert np.allclose(ours.Q.sum(2), 1)


def test_rcwaa_targets_weak_cells():
    err = np.full((43, 4, 3), 0.01)
    err[5, 2] = 0.6
    p = AllocationPolicy(43, np.ones(43), CFG)
    p.set_error(err)
    assert p.P[5, 2] == p.P.max() and p.P[5, 2] > 3 * p.P[0, 0]


def test_class_agnostic_ablation_shares_rows():
    err = np.random.default_rng(1).random((43, 4, 3))
    p = AllocationPolicy(43, np.ones(43), {**CFG, "controller": {"class_aware": False}})
    p.set_error(err)
    assert np.allclose(p.P, p.P[0])


def test_safeguard_reduces_intensity():
    p = AllocationPolicy(43, np.ones(43), CFG)
    err = np.random.default_rng(2).random((43, 4, 3))
    p.feedback(err, clean_acc=0.90, ref_acc=0.95)
    assert p.mu > 0 and _budget(p) < 0.5
    q = AllocationPolicy(43, np.ones(43), {**CFG, "safeguard": {"enabled": False}})
    q.feedback(err, clean_acc=0.90, ref_acc=0.95)
    assert q.mu == 0 and abs(_budget(q) - 0.5) < 1e-4


def test_sampling_rate_matches_budget():
    p = AllocationPolicy(43, np.ones(43), {**CFG, "method": "fixed"})
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 43, (20000,), generator=g)
    fam, sev = p.sample(y, g)
    assert abs((fam >= 0).float().mean().item() - 0.5) < 0.02
    assert set(sev[fam >= 0].unique().tolist()) <= {1, 2, 3}


def test_corruptions_keep_range_and_shape():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(6, 3, 64, 64, generator=g)
    for f in FAMILIES:
        for s in (1, 5):
            out = corrupt(x, f, s, g)
            assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1
            assert not torch.allclose(out, x)
    k = motion_blur_kernels(7, torch.tensor([0.0, 1.0]))
    assert torch.allclose(k.sum((1, 2)), torch.ones(2))
    fam = torch.tensor([-1, 0, 1, 2, 3, -1])
    out = corrupt_mixed(x, fam, torch.tensor([1, 2, 3, 1, 2, 1]), g)
    assert torch.equal(out[0], x[0]) and torch.equal(out[5], x[5])
