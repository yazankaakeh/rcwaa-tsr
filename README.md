# RC-WAA: Risk-Constrained Weakness-Aware Augmentation for Robust Traffic Sign Recognition

Master's research project (BAU, Deep Learning). MobileNetV3-Small on GTSRB.

> **Status:** Phase 1 (clean baseline) implemented. No results are reported yet; numbers will only appear in `results/` after runs are executed. The proposed method is a hypothesis under test, not a claimed improvement.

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

Open `notebooks/01_phase1_baseline_colab.ipynb`, set `REPO_URL`, run top to bottom. Runs go to Google Drive; interrupted runs continue with `--resume <run_dir>`.

## Leakage safeguards (summary)

1. Split by **track** (physical sign), stratified by class; verified on every run.
2. Separate **probe** split for weakness estimation, so `val` is never both the optimisation signal and the yardstick.
3. Official **test set is not downloaded** until Phase 7 and is gated by `RCWAA_FINAL_EVAL=1` + access log.
4. Augmentation is attached only to the `train` dataset in `build_datasets`.
5. No statistics fitted on data (ImageNet normalisation).

## What is ours vs. established

See PROTOCOL §2. Backbone, dataset, standard augmentations, corruption benchmarks and Lagrangian constrained learning are established; the proposed part is the **feedback-driven class × corruption controller** combined with a **clean-accuracy safeguard**, pending a literature check.
