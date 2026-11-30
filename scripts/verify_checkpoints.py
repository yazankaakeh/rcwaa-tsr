#!/usr/bin/env python
"""Re-evaluate the released checkpoints on the validation split and compare with the logged numbers.

    python scripts/verify_checkpoints.py --data-root /content/data --runs /content/released/runs

For every run: loads best.pt, recomputes clean and corruption accuracy on val with the
same deterministic corruption seeds used during the study, and prints the logged value,
the recomputed value and the difference. The official test set is not touched.
Tiny differences (< ~0.1 pp) can come from a different GPU or library version.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT

import numpy as np
import torch

from rcwaa.augment.corruptions import Normalizer
from rcwaa.data.datasets import build_datasets
from rcwaa.data.gtsrb import index_training_set
from rcwaa.data.splits import load_split
from rcwaa.eval.robust import all_conditions, predict_conditions, robust_report, to_device_tensors
from rcwaa.models import build_model
from rcwaa.utils.config import load_config

KEYS = [("clean_accuracy", "clean"), ("mean_corr_acc_seen", "seen 1-3"), ("mean_corr_acc_heldout", "held-out 4-5")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    run_dirs = sorted(p.parent for p in Path(args.runs).glob("*/*/best.pt"))
    if not run_dirs:
        raise SystemExit(f"no checkpoints under {args.runs}")

    cfg0 = load_config(run_dirs[0] / "config.yaml")
    cfg0["data"]["root"] = args.data_root
    samples = index_training_set(args.data_root)
    split, _ = load_split(REPO_ROOT / cfg0["data"]["split_file"], samples)
    val_cache = {}

    rows, worst = [], 0.0
    for rd in run_dirs:
        cfg = load_config(rd / "config.yaml")
        cfg["data"]["root"] = args.data_root
        size = cfg["data"]["img_size"]
        if size not in val_cache:
            ds = build_datasets(cfg, samples, split, which=("val",))["val"]
            val_cache[size] = to_device_tensors(ds, device)[:2]
        X, y = val_cache[size]
        m = cfg["model"]
        model = build_model(m["name"], m["num_classes"], False, m["dropout"]).to(device)
        model.load_state_dict(torch.load(rd / "best.pt", map_location=device, weights_only=False)["model"])
        rep = robust_report(predict_conditions(model, X, Normalizer(cfg["data"]["mean"], cfg["data"]["std"], device),
                                               all_conditions(), amp, seed=9001), y, m["num_classes"])
        logged = json.loads((rd / "robust_val_best.json").read_text(encoding="utf-8"))
        row = {"run": f"{cfg['experiment']} s{cfg['seed']}"}
        for k, name in KEYS:
            d = (rep[k] - logged[k]) * 100
            worst = max(worst, abs(d))
            row[f"{name} logged"] = round(logged[k] * 100, 2)
            row[f"{name} now"] = round(rep[k] * 100, 2)
            row[f"{name} diff"] = round(d, 2)
        rows.append(row)
        print(row, flush=True)

    try:
        import pandas as pd
        print(pd.DataFrame(rows).set_index("run").to_string())
    except ImportError:
        pass
    print(f"\n{len(rows)} checkpoints re-evaluated on val. Largest |difference|: {worst:.2f} pp")


if __name__ == "__main__":
    main()
