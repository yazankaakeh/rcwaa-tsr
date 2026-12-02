# RC-WAA: Risk-Constrained Weakness-Aware Augmentation for Robust Traffic Sign Recognition

Master's research project (BAU, Deep Learning). MobileNetV3-Small on GTSRB.

> **Status:** complete. Phases 0–7 done (21 runs × 30 epochs at 96 px, 3 seeds, one locked test evaluation), plus post-hoc validation-only extras. Report: [`report/RC-WAA_report.pdf`](report/RC-WAA_report.pdf). Poster: [`poster/RC-WAA_poster.pdf`](poster/RC-WAA_poster.pdf) (A3). Colab: [`notebooks/RC-WAA_colab.ipynb`](notebooks/RC-WAA_colab.ipynb) ([open in Colab](https://colab.research.google.com/github/yazankaakeh/rcwaa-tsr/blob/main/notebooks/RC-WAA_colab.ipynb)). Verified run on Kaggle (T4 GPU, all 21 checkpoints reproduce the logged validation numbers within 0.16 pp): https://www.kaggle.com/code/yazankaakeh/rcwaa-tsr. Executed Colab run with all outputs (T4 GPU, same result): https://colab.research.google.com/drive/1LM97XaxEPnIChFDflF5wnuNb8b6OQ9r2

## Results (official GTSRB test set, mean ± std over 3 seeds)

| Method | Clean | Corr. seen (sev 1–3) | Corr. held-out (sev 4–5) |
|---|---|---|---|
| Standard training | 93.21 ± 1.37 | 84.17 ± 1.35 | 65.73 ± 1.44 |
| Fixed-probability (ρ = 0.5) | 93.63 ± 1.20 | 91.79 ± 1.67 | 85.67 ± 3.19 |
| AugMix | 94.12 ± 1.02 | 89.44 ± 1.05 | 76.23 ± 1.49 |
| **RC-WAA (ours)** | **94.38 ± 0.34** | **92.80 ± 0.24** | **87.03 ± 0.57** |

RC-WAA has the best mean, but most of its gain over the equal-budget fixed policy comes from one seed, so it is not yet conclusive. The robust finding is much lower seed-to-seed variance. Ablations show that feedback adaptation is the active component. Full tables: `results/phase7_test.md`, `results/phase6_ablations.md`. Deviations from the proposal are logged in `docs/PROTOCOL.md`.

## Repository layout

```
configs/            YAML experiment configs (one per condition)
docs/PROTOCOL.md    pre-registered experimental protocol  ← read first
docs/DECISIONS.md   architecture/design decision log (ADR-style)
splits/             frozen, committed train/probe/val split (track-grouped)
src/rcwaa/
  data/             GTSRB indexing, split logic, datasets, transforms, test-set guard
  models/           model factory (MobileNetV3-Small)
  engine/           method-agnostic train / predict loops
  eval/             metrics (NumPy, unit-tested)
  utils/            config, seeding/determinism, environment capture
scripts/            thin CLIs: prepare_data, train, aggregate_runs  (final_eval in Phase 7)
notebooks/          Colab drivers (no experimental logic inside)
results/            small aggregated tables committed to git
tests/              unit + end-to-end smoke tests on a fake dataset
TEST_ACCESS_LOG.md  every access to the official test set
```

Planned additions per phase: `src/rcwaa/robustness/` (corruptions, Phase 2), `src/rcwaa/augment/` (corruptions, controller, AugMix baseline, Phases 3–5), `src/rcwaa/augment/safeguard.py` (clean-accuracy safeguard, Phase 4), `scripts/diagnose.py`, `scripts/final_eval.py`.

## Quick start (local)

```bash
pip install -e ".[dev]"
python -m pytest -q
python scripts/prepare_data.py --data-root ./data          # downloads TRAIN set only, creates/verifies split
python scripts/train.py --config configs/baseline.yaml --seed 0 --data-root ./data
python scripts/aggregate_runs.py runs/baseline_noaug --out results/phase1_baseline
```

## Colab

Open `notebooks/RC-WAA_colab.ipynb` (T4 GPU, about 15 min): it installs the code, verifies the frozen split, runs a 5-epoch demo of the fixed policy and RC-WAA, and shows the final results. Local full runs: `scripts/run_all.ps1` (Windows) or the loop in the notebook's last cell.

## Leakage safeguards (summary)

1. Split by **track** (physical sign), stratified by class; verified on every run.
2. Separate **probe** split for weakness estimation, so `val` is never both the optimisation signal and the yardstick.
3. Official **test set is not downloaded** until Phase 7 and is gated by `RCWAA_FINAL_EVAL=1` + access log.
4. Augmentation is attached only to the `train` dataset in `build_datasets`.
5. No statistics fitted on data (ImageNet normalisation).

## What is ours vs. established

See PROTOCOL §2. Backbone, dataset, standard augmentations, corruption benchmarks and Lagrangian constrained learning are established; the proposed part is the **feedback-driven class × corruption controller** combined with a **clean-accuracy safeguard**, pending a literature check.
