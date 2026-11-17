#!/usr/bin/env python
"""Aggregate summary.json files across seeds into mean ± std tables.

    python scripts/aggregate_runs.py runs/baseline_noaug --out results/phase1_baseline
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ("accuracy", "macro_f1", "balanced_accuracy", "worst_class_recall", "nll", "ece")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment_dirs", nargs="+")
    ap.add_argument("--out", default=None, help="prefix for .csv/.md outputs")
    args = ap.parse_args()

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in args.experiment_dirs:
        for p in sorted(Path(d).glob("*/summary.json")):
            s = json.loads(p.read_text())
            groups[(s["experiment"], s["config_hash"])].append(s)

    if not groups:
        raise SystemExit("No completed runs (summary.json) found.")

    rows = []
    for (exp, h), runs in sorted(groups.items()):
        row = {"experiment": exp, "config_hash": h, "n_seeds": len(runs),
               "seeds": ",".join(str(r["seed"]) for r in sorted(runs, key=lambda r: r["seed"]))}
        for k in KEYS:
            vals = np.array([r["val_best"][k] for r in runs])
            row[f"{k}_mean"] = float(vals.mean())
            row[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        rows.append(row)

    md = ["| experiment | hash | seeds | " + " | ".join(KEYS) + " |",
          "|---|---|---|" + "---|" * len(KEYS)]
    for r in rows:
        cells = []
        for k in KEYS:
            scale = 100 if k in ("accuracy", "macro_f1", "balanced_accuracy", "worst_class_recall", "ece") else 1
            cells.append(f"{r[f'{k}_mean'] * scale:.2f} ± {r[f'{k}_std'] * scale:.2f}")
        md.append(f"| {r['experiment']} | {r['config_hash']} | {r['n_seeds']} | " + " | ".join(cells) + " |")
    table = "\n".join(md)
    print("Validation split (selected checkpoints). % for acc/F1/recall/ECE.\n")
    print(table)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        out.with_suffix(".md").write_text(table + "\n")
        print(f"\nSaved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
