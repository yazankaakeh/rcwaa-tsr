# Experimental Protocol

**Project:** Risk-Constrained Weakness-Aware Augmentation for Robust Traffic Sign Recognition
**Status:** v0.1 — pre-registered before any model was trained. Changes after Phase 1 must be logged in the *Protocol change log* at the bottom with a date and reason.

---

## 1. Research questions and hypotheses

| ID | Question | Hypothesis (to be tested, **not assumed**) |
|----|----------|--------------------------------------------|
| RQ1 | Where does a clean-trained MobileNetV3-Small fail on GTSRB? | Errors concentrate in a subset of classes (e.g. visually similar speed limits) and under specific degradations (blur, low resolution, low light, occlusion). |
| RQ2 | Does allocating augmentation budget according to measured weaknesses improve robustness more than spending the same budget uniformly? | H2: weakness-aware allocation > uniform allocation of the *same* operations at the *same* budget, on corrupted test accuracy. |
| RQ3 | Does a risk constraint keep clean accuracy within a tolerance of the baseline while retaining robustness gains? | H3: the constrained variant's clean accuracy drop is ≤ ε while its robustness gain is not significantly smaller than the unconstrained variant. |
| RQ4 | Which components matter? | Answered by ablations (Section 7). |

A null or negative result for H2/H3 is a valid outcome and will be reported as such.

## 2. Established methods vs. our contribution

| Component | Status | Reference family |
|-----------|--------|------------------|
| MobileNetV3-Small, ImageNet pretraining, fine-tuning | Established | Howard et al., 2019 |
| GTSRB benchmark | Established | Stallkamp et al., 2012 |
| Standard / RandAugment / TrivialAugment / AugMix | Established (baselines) | Cubuk et al. 2020; Müller & Hutter 2021; Hendrycks et al. 2020 |
| Common-corruption robustness evaluation | Established | Hendrycks & Dietterich, 2019 |
| Class-dependent effects of augmentation | Established observation | Balestriero et al., 2022 |
| Constrained learning via Lagrangian duality | Established technique | e.g. Chamon & Ribeiro line of work |
| **Weakness score from a held-out probe split, driving per-(class, corruption) augmentation allocation** | **Proposed** | — |
| **Clean-risk constraint on that allocation (dual-variable controlled augmentation strength)** | **Proposed** | — |

The novelty claim is **provisional** until a literature review (to be done before Phase 3) confirms no prior work already does this exact combination. If prior work is found, the contribution is reframed as a replication/extension.

## 3. Data protocol

### 3.1 Sources
* **Official GTSRB training set** (39,209 images, 43 classes) → split into `train / probe / val`.
* **Official GTSRB test set** (12,630 images) → **locked**. It is not downloaded by any Phase 1–6 script.

### 3.2 Leakage control — split by *track*, not by image
GTSRB training images come in **tracks**: ~30 consecutive frames of the same physical sign. A random image-level split would put near-duplicate frames in both train and validation and inflate validation accuracy. Therefore:

* The grouping unit is the track ID (`<track>` in `<track>_<frame>.ppm`), scoped per class.
* Split is **stratified by class** and **grouped by track**: 70 % train / 15 % probe / 15 % val of tracks per class (minimum 1 track per held-out split).
* The split is generated **once** with seed `0`, saved to `splits/gtsrb_tracksplit_v1.json` with a SHA-256 fingerprint of the dataset index, and committed to git. Every run verifies the fingerprint and that no track appears in two splits.

### 3.3 Role of each split

| Split | Used for | Never used for |
|-------|----------|----------------|
| `train` | Gradient updates; the only data that is ever augmented. | Model selection, reporting |
| `probe` | Phase 2+: estimating weakness scores that drive augmentation. | Gradient updates, checkpoint selection |
| `val` | Checkpoint selection, hyper-parameter choices, the risk constraint's clean-risk estimate, development-time reporting. | Gradient updates, weakness estimation |
| `test` (official) | One final evaluation of all frozen methods (Phase 7). | Anything else |

**Why a separate probe split:** weakness scores computed on training data are near zero (the model memorises it), and computing them on `val` would make `val` both the signal the method optimises *and* the yardstick it is judged by. The probe split removes that circularity.

### 3.4 Pre-processing
* Resize full image (including the ~10 % border GTSRB provides) to `img_size × img_size` (default 64). ROI cropping is **not** used, to avoid relying on annotation that a deployed system would not have.
* Normalise with **ImageNet mean/std** (matches the pretrained weights; also means no statistic is estimated from data, so there is nothing to leak).
* **No horizontal flip in any method**: flipping changes semantics (e.g. *turn left* ↔ *turn right*, classes 33/34, 36/37, 38/39).

### 3.5 Robustness evaluation sets (Phase 2 onward)
Corrupted versions are generated *on the fly, deterministically* (seeded per image) from `val` during development and from `test` only in Phase 7. Corruption families (5 severities each): Gaussian noise, motion blur, defocus blur, low resolution (down-up sampling), brightness (dark), contrast, fog/haze, JPEG compression, partial occlusion. Corruptions used for **evaluation** are fixed before Phase 3; we additionally report a **held-out corruption subset** that the augmentation method never generates, to test generalisation beyond the augmented families.

## 4. Model and training (fixed across all methods)

| Item | Value | Rationale |
|------|-------|-----------|
| Architecture | MobileNetV3-Small, ImageNet-1k weights, new 43-way head | Edge-deployable; project constraint |
| Input | 64 × 64 RGB | Median GTSRB image ≈ 40–50 px; 64 avoids heavy up-sampling while giving a 2 × 2 final feature map. 96 px is a pre-registered sensitivity check in Phase 1 (decided on `val` only). |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | Robust default for fine-tuning; not tuned per method. |
| Schedule | 1 epoch linear warm-up, cosine decay to 0 | Standard |
| Epochs / batch | 30 / 128 | Fixed budget for all methods |
| Loss | Cross-entropy, no label smoothing | Keeps calibration comparisons clean |
| Mixed precision | AMP on CUDA | Speed on Colab; documented in env log |
| Checkpoint selection | Best `val` macro-F1 | Macro-F1 weights rare classes equally, which matches a weakness-focused study |
| Seeds | 0, 1, 2 (minimum); 5 for the final comparison if compute allows | Report mean ± std; never a single best seed |

All methods share the same budget: **same epochs, same number of optimiser steps, same images per step**. Augmentation changes *which* pixels are seen, not *how many*.

## 5. Metrics

* **Clean:** top-1 accuracy, macro-F1, balanced accuracy, NLL, ECE (15 bins), per-class precision/recall/F1, confusion matrix.
* **Robustness (Phase 2+):** accuracy per corruption × severity, mean corruption accuracy (mCA), relative robustness (mCA / clean acc), worst-class accuracy, worst-(class, corruption) accuracy.
* **Risk:** clean accuracy drop Δ vs. baseline with 95 % CI.

## 6. Phases

| Phase | Deliverable | Touches test? |
|-------|-------------|---------------|
| 0 | Protocol, repo, frozen track split | No |
| **1** | **Reproducible clean baseline (no augmentation), 3 seeds, val metrics** | **No** |
| 2 | Weakness diagnosis on `probe`/`val`: per-class errors, confusion pairs, corruption sensitivity, image-quality proxies | No |
| 3 | Weakness-aware augmentation (WAA) | No |
| 4 | Risk-constrained WAA (RC-WAA) | No |
| 5 | Comparison: no-aug, standard, RandAugment, TrivialAugment, AugMix, **uniform same-ops**, WAA, RC-WAA | No |
| 6 | Ablations | No |
| 7 | Single final evaluation on official test (clean + corrupted) | **Yes, once** |

The **uniform same-ops** control in Phase 5 is mandatory: it uses exactly the operations and total augmentation probability of WAA but allocates them uniformly. Without it, any gain could come from the operations themselves rather than from weakness-awareness.

## 7. Ablations (Phase 6, pre-registered)

1. Weakness signal: class-only vs. corruption-only vs. joint (class × corruption).
2. Risk tolerance ε ∈ {0.25, 0.5, 1.0} percentage points.
3. Weakness re-estimation frequency: once vs. every k epochs.
4. Probe split size: 15 % vs. 7.5 % of tracks.
5. Pretrained vs. from-scratch backbone (baseline and RC-WAA only).

## 8. Statistical analysis

* Paired comparison across seeds (same seed ⇒ same initial head and data order).
* Report mean ± std and a 95 % bootstrap CI over test images for the final comparison.
* Differences smaller than the seed std are described as "no clear difference".
* No hyper-parameter is tuned on test. Any hyper-parameter tuned for the proposed method gets an equal tuning budget for the strongest baseline.

## 9. Reproducibility record (automatic per run)

`config.yaml` (resolved), config hash, seed, git commit + dirty flag, library versions, GPU name, split fingerprint, per-epoch `metrics.jsonl`, best/last checkpoints, val predictions (`logits`, `targets`, sample indices), per-class metrics and confusion matrix.

## 10. Test-set access rule

The official test set is only downloaded and read by `scripts/final_eval.py` (Phase 7), which requires the environment variable `RCWAA_FINAL_EVAL=1` and logs every access to `TEST_ACCESS_LOG.md`. Any access before Phase 7 must be recorded there with the reason.

---

## Protocol change log

| Date | Change | Reason |
|------|--------|--------|
| 2026-11-17 | v0.1 created | Initial pre-registration |
