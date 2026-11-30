#!/usr/bin/env python
"""Phase 2: weakness diagnosis of the clean baseline (probe + val only).

    python scripts/diagnose.py runs/baseline_noaug --data-root data --out results/phase2_diagnosis

Outputs
    cell_error_probe_seen.npy     (K, C, 3) mean over seeds -> init for ablation "- feedback adaptation"
    probe_clean_curve.json        baseline clean probe accuracy per epoch (mean over seeds) -> safeguard reference
    robust_baseline_{probe,val}.json, weakest_cells_val.csv, top_confusions_val.csv
    heatmap_val_seen.png          per-class x corruption accuracy (seen severities)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT

import numpy as np
import torch

from rcwaa.augment.corruptions import FAMILIES, Normalizer
from rcwaa.data.datasets import build_datasets
from rcwaa.data.gtsrb import CLASS_NAMES, index_training_set
from rcwaa.data.splits import load_split
from rcwaa.eval.robust import SEEN, all_conditions, cell_error, predict_conditions, robust_report, to_device_tensors
from rcwaa.models import build_model
from rcwaa.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment_dir")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "phase2_diagnosis"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(p.parent for p in Path(args.experiment_dir).glob("*/summary.json"))
    if not run_dirs:
        raise SystemExit("no completed runs")
    cfg = load_config(run_dirs[0] / "config.yaml")
    cfg["data"]["root"] = args.data_root
    K = cfg["model"]["num_classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    samples = index_training_set(args.data_root)
    split, _ = load_split(REPO_ROOT / cfg["data"]["split_file"], samples)
    dsets = build_datasets(cfg, samples, split, which=("probe", "val"))
    norm = Normalizer(cfg["data"]["mean"], cfg["data"]["std"], device)
    data = {k: to_device_tensors(v, device)[:2] for k, v in dsets.items()}

    probe_err, reports, curves = [], {"probe": [], "val": []}, []
    val_cell_acc = []
    for rd in run_dirs:
        m = cfg["model"]
        model = build_model(m["name"], K, False, m["dropout"]).to(device)
        model.load_state_dict(torch.load(rd / "best.pt", map_location=device, weights_only=False)["model"])
        for split_name, (X, y) in data.items():
            preds = predict_conditions(model, X, norm, all_conditions(), amp,
                                       seed=4242 if split_name == "probe" else 9001)
            reports[split_name].append(robust_report(preds, y, K))
            if split_name == "probe":
                probe_err.append(cell_error(preds, y, K, SEEN))
            else:
                val_cell_acc.append(1 - cell_error(preds, y, K, SEEN).mean(2))   # (K, C)
        rows = [json.loads(l) for l in (rd / "metrics.jsonl").read_text().splitlines()]
        if "probe_clean_acc" in rows[0]:
            curves.append([r["probe_clean_acc"] for r in rows])
        print(f"done {rd.name}")

    np.save(out / "cell_error_probe_seen.npy", np.mean(probe_err, axis=0))
    if curves:
        L = min(map(len, curves))
        c = np.array([cv[:L] for cv in curves])
        (out / "probe_clean_curve.json").write_text(json.dumps(
            {"probe_clean_acc_mean": c.mean(0).tolist(), "probe_clean_acc_std": c.std(0).tolist(),
             "n_seeds": len(curves), "source": str(args.experiment_dir)}, indent=1))

    for split_name, reps in reports.items():
        keys = [k for k in reps[0] if isinstance(reps[0][k], float)]
        agg = {k: {"mean": float(np.mean([r[k] for r in reps])), "std": float(np.std([r[k] for r in reps]))}
               for k in keys}
        conds = reps[0]["per_condition"].keys()
        agg["per_condition"] = {c: float(np.mean([r["per_condition"][c] for r in reps])) for c in conds}
        (out / f"robust_baseline_{split_name}.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")

    acc = np.nanmean(val_cell_acc, axis=0)     # (K, C)
    order = np.dstack(np.unravel_index(np.argsort(acc, axis=None), acc.shape))[0]
    with open(out / "weakest_cells_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "corruption", "acc_seen_mean"])
        for k, c in order[:30]:
            w.writerow([k, CLASS_NAMES[k], FAMILIES[c], f"{acc[k, c]:.4f}"])

    cm = sum(np.loadtxt(rd / "val_confusion_best.csv", delimiter=",") for rd in run_dirs)
    np.fill_diagonal(cm, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-cm, axis=None), cm.shape))[0][:20]
    with open(out / "top_confusions_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true", "true_name", "pred", "pred_name", "count_over_seeds"])
        for t, p in pairs:
            if cm[t, p] > 0:
                w.writerow([t, CLASS_NAMES[t], p, CLASS_NAMES[p], int(cm[t, p])])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 10))
        im = ax.imshow(acc, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(FAMILIES)), [f.replace("_", "\n") for f in FAMILIES], fontsize=7)
        ax.set_yticks(range(K), [f"{k}" for k in range(K)], fontsize=5)
        ax.set_ylabel("class id")
        ax.set_title("Baseline val accuracy, severities 1-3", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.05)
        fig.tight_layout()
        fig.savefig(out / "heatmap_val_seen.png", dpi=200)
    except ImportError:
        print("matplotlib not installed; skipping heatmap")
    print(f"Saved Phase 2 outputs to {out}")


if __name__ == "__main__":
    main()
