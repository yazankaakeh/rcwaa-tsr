#!/usr/bin/env python
"""Extra (post-hoc, val only): robustness to corruption families never used in training.

    python scripts/eval_unseen.py --data-root data --runs runs --out results/extra_unseen_val

Families: defocus blur (disk kernel) and JPEG compression, severities 1-5.
No model is trained or selected here; the official test set is not touched.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg

from rcwaa.augment.corruptions import Normalizer
from rcwaa.data.datasets import build_datasets
from rcwaa.data.gtsrb import index_training_set
from rcwaa.data.splits import load_split
from rcwaa.eval.robust import to_device_tensors
from rcwaa.models import build_model
from rcwaa.utils.config import load_config

DEFOCUS_RADIUS_64 = [1.0, 1.5, 2.0, 2.5, 3.0]     # pixels at 64x64, scaled with input size
JPEG_QUALITY = [60, 40, 25, 15, 10]
ORDER = ["baseline_noaug", "fixed_prob", "augmix", "rcwaa", "abl_no_class", "abl_no_adapt"]


def defocus(x01, radius):
    r = int(np.ceil(radius))
    c = torch.arange(-r, r + 1, device=x01.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    k = ((xx ** 2 + yy ** 2) <= radius ** 2 + 1e-6).float()
    k = (k / k.sum()).view(1, 1, *k.shape).repeat(3, 1, 1, 1)
    xp = F.pad(x01, (r, r, r, r), mode="reflect")
    return F.conv2d(xp, k, groups=3).clamp(0, 1)


def jpeg(x01, quality):
    u8 = (x01.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    out = [decode_jpeg(encode_jpeg(img, quality=quality)) for img in u8]
    return torch.stack(out).to(x01.device).float() / 255


@torch.no_grad()
def accuracy(model, X, y, norm, fn, arg, amp, bs=512):
    correct = 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        if fn is not None:
            xb = norm.from01(fn(norm.to01(xb), arg))
        with torch.autocast(device_type=X.device.type, enabled=amp):
            correct += (model(xb.float()).argmax(1).cpu().numpy() == y[i:i + bs]).sum()
    return correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "extra_unseen_val"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    run_dirs = sorted(p.parent for p in Path(args.runs).glob("*/*/summary.json"))
    cfg0 = load_config(run_dirs[0] / "config.yaml")
    cfg0["data"]["root"] = args.data_root
    samples = index_training_set(args.data_root)
    split, _ = load_split(REPO_ROOT / cfg0["data"]["split_file"], samples)
    X, y, _ = to_device_tensors(build_datasets(cfg0, samples, split, which=("val",))["val"], device)
    norm = Normalizer(cfg0["data"]["mean"], cfg0["data"]["std"], device)
    scale = X.shape[-1] / 64

    res = defaultdict(list)
    for rd in run_dirs:
        cfg = load_config(rd / "config.yaml")
        exp, m = cfg["experiment"], cfg["model"]
        if exp not in ORDER:
            continue
        model = build_model(m["name"], m["num_classes"], False, m["dropout"]).to(device)
        model.load_state_dict(torch.load(rd / "best.pt", map_location=device, weights_only=False)["model"])
        model.eval()
        r = {"defocus": [accuracy(model, X, y, norm, defocus, rad * scale, amp) for rad in DEFOCUS_RADIUS_64],
             "jpeg": [accuracy(model, X, y, norm, jpeg, q, amp) for q in JPEG_QUALITY]}
        res[exp].append(r)
        print(exp, cfg["seed"], {k: [round(float(v), 3) for v in vs] for k, vs in r.items()}, flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["**Unseen corruption families on validation (not used in any training), mean ± std over 3 seeds (%)**", "",
             "| experiment | defocus mean (sev 1-5) | defocus sev 5 | JPEG mean (sev 1-5) | JPEG sev 5 |",
             "|---|---|---|---|---|"]
    summary = {}
    for e in ORDER:
        if e not in res:
            continue
        cells = []
        for fam in ("defocus", "jpeg"):
            a = np.array([r[fam] for r in res[e]]) * 100
            cells += [f"{a.mean(1).mean():.2f} ± {a.mean(1).std(ddof=1):.2f}", f"{a[:, -1].mean():.2f} ± {a[:, -1].std(ddof=1):.2f}"]
            summary.setdefault(e, {})[fam] = a.tolist()
        lines.append(f"| {e} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    (out / "per_run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
