#!/usr/bin/env python
"""Aggregate summary.json files across seeds into mean ± std tables (clean + robustness).

    python scripts/aggregate_runs.py runs/baseline_noaug runs/rcwaa --out results/phase5_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CLEAN_KEYS = ("accuracy", "macro_f1", "balanced_accuracy", "worst_class_recall", "nll", "ece")
ROBUST_KEYS = ("mean_corr_acc_seen", "mean_corr_acc_heldout", "worst_class_corr_acc_seen",
               "worst_class_corr_acc_heldout", "worst_cell_acc_seen", "worst_cell_acc_heldout")
PCT = set(CLEAN_KEYS) - {"nll"} | set(ROBUST_KEYS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment_dirs", nargs="+")
    ap.add_argument("--out", default=None, help="prefix for .csv/.md outputs")
    args = ap.parse_args()

    groups: dict[tuple, list[dict]] = defaultdict(list)
    order = []
    for d in args.experiment_dirs:
        for p in sorted(Path(d).glob("*/summary.json")):
            s = json.loads(p.read_text())
            s["_time"] = s.get("train_wall_time_s", float("nan"))
            key = (s["experiment"], s["config_hash"])
            if key not in groups:
                order.append(key)
            groups[key].append(s)
    if not groups:
        raise SystemExit("No completed runs (summary.json) found.")

    rows = []
    for key in order:
        runs = groups[key]
        exp, h = key
        row = {"experiment": exp, "config_hash": h, "n_seeds": len(runs),
               "seeds": ",".join(str(r["seed"]) for r in sorted(runs, key=lambda r: r["seed"]))}
        for k in CLEAN_KEYS + ROBUST_KEYS:
            src = "val_best" if k in CLEAN_KEYS else "val_robust"
            vals = np.array([r.get(src, {}).get(k, np.nan) for r in runs], dtype=float)
            row[f"{k}_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            row[f"{k}_std"] = float(np.nanstd(vals, ddof=1)) if np.isfinite(vals).sum() > 1 else float("nan")
        row["train_min_mean"] = float(np.mean([r["_time"] for r in runs]) / 60)
        rows.append(row)

    def table(keys, title):
        md = [f"**{title}**", "", "| experiment | seeds | " + " | ".join(keys) + " |",
              "|---|---|" + "---|" * len(keys)]
        for r in rows:
            cells = []
            for k in keys:
                sc = 100 if k in PCT else 1
                cells.append(f"{r[f'{k}_mean'] * sc:.2f} ± {r[f'{k}_std'] * sc:.2f}")
            md.append(f"| {r['experiment']} | {r['n_seeds']} | " + " | ".join(cells) + " |")
        return "\n".join(md)

    text = (table(CLEAN_KEYS, "Clean validation (selected checkpoint; % except NLL)") + "\n\n" +
            table(ROBUST_KEYS, "Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)") +
            "\n\nTraining time (min, mean): " +
            ", ".join(f"{r['experiment']} {r['train_min_mean']:.1f}" for r in rows) + "\n")
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        out.with_suffix(".md").write_text(text, encoding="utf-8")
        print(f"Saved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
