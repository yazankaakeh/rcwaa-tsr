#!/usr/bin/env python
"""Phase 7: the single, pre-registered evaluation of all frozen methods on the official test set.

    set RCWAA_FINAL_EVAL=1
    python scripts/final_eval.py --data-root data --runs runs --out results/phase7_test

Evaluates the *selected* (best-val) checkpoint of every completed run: clean metrics and
all corruption conditions (sev 1-5). Paired bootstrap CI (2000 resamples over test images)
for each method vs. the fixed-probability control, on per-image accuracy averaged over seeds.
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

from rcwaa.augment.corruptions import FAMILIES, Normalizer
from rcwaa.data.test_guard import load_official_test
from rcwaa.data.transforms import build_eval_transform
from rcwaa.eval.metrics import classification_metrics, scalar_view
from rcwaa.eval.robust import HELD_OUT, SEEN, all_conditions, predict_conditions, robust_report
from rcwaa.models import build_model
from rcwaa.utils.config import load_config

ORDER = ["baseline_noaug", "fixed_prob", "augmix", "rcwaa", "abl_no_class", "abl_no_adapt", "abl_no_safeguard"]


@torch.no_grad()
def load_test(root, img_size, mean, std, device):
    ds = load_official_test(root, reason=f"Phase 7 final evaluation (img_size={img_size})",
                            transform=build_eval_transform(img_size, mean, std))
    xs, ys = [], []
    for x, y in torch.utils.data.DataLoader(ds, batch_size=512, num_workers=0):
        xs.append(x.to(device, dtype=torch.float16))
        ys.append(y)
    return torch.cat(xs), torch.cat(ys).numpy()


def boot_ci(diff: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "phase7_test"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    run_dirs = sorted(p.parent for p in Path(args.runs).glob("*/*/summary.json"))
    test_cache, per_exp, correct = {}, defaultdict(list), defaultdict(list)
    for rd in run_dirs:
        cfg = load_config(rd / "config.yaml")
        d, m = cfg["data"], cfg["model"]
        key = d["img_size"]
        if key not in test_cache:
            test_cache[key] = load_test(args.data_root, key, d["mean"], d["std"], device)
        X, y = test_cache[key]
        norm = Normalizer(d["mean"], d["std"], device)
        model = build_model(m["name"], m["num_classes"], False, m["dropout"]).to(device)
        model.load_state_dict(torch.load(rd / "best.pt", map_location=device, weights_only=False)["model"])
        preds = predict_conditions(model, X, norm, all_conditions(), amp, seed=777)
        rep = robust_report(preds, y, m["num_classes"])
        # Only hard predictions are kept per condition, so report label-based metrics only.
        # NLL and ECE need the model's real logits and are therefore NOT computed on test.
        onehot = np.eye(m["num_classes"])[preds[(None, None)]]
        cm_ = classification_metrics(onehot, y, m["num_classes"])
        clean = {k: cm_[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "worst_class_recall")}
        res = {"run": str(rd), "seed": cfg["seed"], "clean": clean,
               "robust": {k: v for k, v in rep.items() if k != "per_condition"},
               "per_condition": rep["per_condition"]}
        (rd / "test_metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        exp = cfg["experiment"]
        per_exp[exp].append(res)
        correct[exp].append({
            "clean": (preds[(None, None)] == y).astype(float),
            "seen": np.mean([(preds[(f, s)] == y) for f in FAMILIES for s in SEEN], axis=0),
            "heldout": np.mean([(preds[(f, s)] == y) for f in FAMILIES for s in HELD_OUT], axis=0),
        })
        print(f"{exp} seed{cfg['seed']}: clean={rep['clean_accuracy']:.4f} "
              f"seen={rep['mean_corr_acc_seen']:.4f} heldout={rep['mean_corr_acc_heldout']:.4f}", flush=True)

    exps = [e for e in ORDER if e in per_exp] + [e for e in per_exp if e not in ORDER]
    lines = ["**Official GTSRB test set (12,630 images), selected checkpoints, mean ± std over seeds (%)**", "",
             "| experiment | seeds | clean acc | macro-F1 | corr. seen | corr. held-out | gaussian_noise held-out |",
             "|---|---|---|---|---|---|---|"]
    table = {}
    for e in exps:
        rs = per_exp[e]
        def ms(vals):
            v = np.array(vals) * 100
            return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"
        row = [ms([r["robust"]["clean_accuracy"] for r in rs]), ms([r["clean"]["macro_f1"] for r in rs]),
               ms([r["robust"]["mean_corr_acc_seen"] for r in rs]), ms([r["robust"]["mean_corr_acc_heldout"] for r in rs]),
               ms([r["robust"]["gaussian_noise_acc_heldout"] for r in rs])]
        table[e] = row
        lines.append(f"| {e} | {len(rs)} | " + " | ".join(row) + " |")

    if "fixed_prob" in correct:
        lines += ["", "**Paired difference vs. fixed_prob (pp), 95% bootstrap CI over test images**", "",
                  "| experiment | clean | corr. seen | corr. held-out |", "|---|---|---|---|"]
        ref = {k: np.mean([c[k] for c in correct["fixed_prob"]], axis=0) for k in ("clean", "seen", "heldout")}
        for e in exps:
            if e == "fixed_prob":
                continue
            cur = {k: np.mean([c[k] for c in correct[e]], axis=0) for k in ref}
            cells = []
            for k in ("clean", "seen", "heldout"):
                mu, lo, hi = boot_ci((cur[k] - ref[k]) * 100)
                cells.append(f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append(f"| {e} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out.with_suffix(".md")).write_text(text, encoding="utf-8")
    (out / "per_run.json").write_text(json.dumps(per_exp, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
