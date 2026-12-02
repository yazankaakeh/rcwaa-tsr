# Experimental Protocol

**Project:** Risk-Constrained Weakness-Aware Augmentation for Robust Traffic Sign Recognition
**Status:** v0.2 — aligned with the submitted one-page proposal (ARI5004). Pre-registered before any model was trained. Changes after Phase 1 must be logged in the *Protocol change log* at the bottom with a date and reason.

---

## 1. Research questions and hypotheses

| ID | Question | Hypothesis (to be tested, **not assumed**) |
|----|----------|--------------------------------------------|
| RQ (proposal) | Can a feedback-driven, class-aware augmentation policy improve robustness under a fixed computational budget without an unacceptable loss in clean accuracy? | — |
| RQ1 | Where does a clean-trained MobileNetV3-Small fail on GTSRB? | Errors concentrate in a subset of (class, corruption) pairs. |
| RQ2 | Does feedback-driven class × corruption allocation beat the *same* corruptions applied with fixed probability at the *same* budget? | H2: proposed > fixed-probability corruption augmentation on mean and worst-class corruption accuracy. |
| RQ3 | Does the clean-accuracy safeguard keep clean accuracy within tolerance τ while retaining robustness gains? | H3: clean accuracy drop vs. standard training ≤ τ; robustness gain not significantly smaller than without the safeguard. |
| RQ4 | Which components matter? | Answered by ablations (Section 7). |

A null or negative result for H2/H3 is a valid outcome and will be reported as such.

## 2. Established methods vs. our contribution

| Component | Status | Reference family |
|-----------|--------|------------------|
| MobileNetV3-Small, ImageNet pretraining, fine-tuning | Established | Howard et al., 2019 |
| GTSRB benchmark | Established | Stallkamp et al., 2012 |
| Fixed-probability corruption augmentation; AugMix | Established (baselines) | Hendrycks et al. 2020 |
| Common-corruption robustness evaluation | Established | Hendrycks & Dietterich, 2019 |
| Class-dependent effects of augmentation | Established observation | Balestriero et al., 2022 |
| Constrained learning via Lagrangian duality | Established technique | e.g. Chamon & Ribeiro line of work |
| Exponential moving average of error estimates | Established technique | — |
| **Class-conditioned controller: per-(class, corruption) error on the controller-feedback split → augmentation probability and severity, with sampling bounds** | **Proposed** | — |
| **Clean-accuracy safeguard: reduce augmentation intensity when clean feedback accuracy drops beyond tolerance τ** | **Proposed** | — |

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

Naming: `probe` in the code = **controller-feedback subset** in the proposal; `val` = **model-validation subset**.


| Split | Used for | Never used for |
|-------|----------|----------------|
| `train` | Gradient updates; the only data that is ever augmented. | Model selection, reporting |
| `probe` (controller-feedback) | Phase 2+: per-(class, corruption) error estimates for the controller **and** clean accuracy for the safeguard. | Gradient updates, checkpoint selection, reporting |
| `val` (model-validation) | Checkpoint selection, hyper-parameter choices, development-time reporting. | Gradient updates, controller decisions |
| `test` (official) | One final evaluation of all frozen methods (Phase 7). | Anything else |

**Why a separate probe split:** weakness scores computed on training data are near zero (the model memorises it), and computing them on `val` would make `val` both the signal the method optimises *and* the yardstick it is judged by. The probe split removes that circularity.

### 3.4 Pre-processing
* Resize full image (including the ~10 % border GTSRB provides) to `img_size × img_size` (default 64). ROI cropping is **not** used, to avoid relying on annotation that a deployed system would not have.
* Normalise with **ImageNet mean/std** (matches the pretrained weights; also means no statistic is estimated from data, so there is nothing to leak).
* **No horizontal flip in any method**: flipping changes semantics (e.g. *turn left* ↔ *turn right*, classes 33/34, 36/37, 38/39).

### 3.5 Corruptions (Phase 2 onward)
Corruption families (as in the proposal): **motion blur, Gaussian noise, brightness/contrast change** (brightness and contrast reported separately). All are bounded so the sign stays recognisable; the label is never changed.

* **Severity 1–5** per family, parameters fixed before Phase 3 and recorded in config.
* **Training / controller-feedback severities:** 1–3. **Held-out severities:** 4–5, never generated during training or used for feedback → tests generalisation beyond the controller's feedback conditions (proposal: "held-out corruption-severity evaluation").
* Corrupted evaluation images are generated deterministically (seeded per image) from `val` during development and from `test` only in Phase 7.
* Optional, only if time allows: unseen corruption families (e.g. defocus blur, JPEG) as an extra generalisation check.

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
* **Robustness (Phase 2+):** accuracy per corruption × severity, **average corruption accuracy**, **worst-class corruption accuracy**, worst-(class, corruption) accuracy; reported separately for seen (1–3) and held-out (4–5) severities.
* **Training cost:** wall-clock time, GPU-hours, images processed, and the controller's feedback-evaluation overhead.
* **Risk:** clean accuracy drop Δ vs. baseline with 95 % CI.

## 6. Phases

| Phase | Deliverable | Touches test? |
|-------|-------------|---------------|
| 0 | Protocol, repo, frozen track split | No |
| **1** | **Reproducible clean baseline (no augmentation), 3 seeds, val metrics** | **No** |
| 2 | Weakness diagnosis on `probe`/`val`: per-class errors, confusion pairs, corruption sensitivity, image-quality proxies | No |
| 3 | Controller: periodic feedback evaluation, EMA error matrix, class-conditioned probability + severity allocation with bounds | No |
| 4 | Clean-accuracy safeguard (intensity reduction beyond tolerance τ) | No |
| 5 | Comparison (proposal): standard training, fixed-probability corruption augmentation, AugMix, proposed controller | No |
| 6 | Ablations | No |
| 7 | Single final evaluation on official test (clean + corrupted) | **Yes, once** |

The **fixed-probability corruption augmentation** baseline is the key control: same corruption families, same severity range and the same *average* augmentation probability as the proposed controller, but allocated uniformly and statically. Without it, any gain could come from the corruptions themselves rather than from feedback allocation.

"Standard training" = Phase 1 baseline (no augmentation).

## 7. Ablations (Phase 6, pre-registered)

Committed in the proposal:
1. **− class awareness:** controller allocates per corruption only (shared across classes).
2. **− feedback adaptation:** allocation estimated once (from the Phase-1 baseline on the feedback split) and kept fixed.
3. **− clean-accuracy safeguard:** controller without intensity reduction.

Optional if compute allows: tolerance τ sensitivity; feedback interval.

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
| 2026-11-18 | v0.2: corruptions, baselines, ablations, metrics and safeguard aligned to submitted proposal; held-out *severities*; safeguard measured on controller-feedback split | Proposal is the commitment to the instructor |
| 2026-11-25 | Data: torchvision GTSRB training set has 26,640 images / 888 tracks (not 39,209); split 18,420 / 4,110 / 4,110 | Actual download; split frozen as v1 |
| 2026-11-25 | Corruptions applied at model resolution (64x64) on the GPU; severity parameters fixed in `rcwaa/augment/corruptions.py` before Phase 3 | D-013 |
| 2026-11-25 | Safeguard reference = baseline clean probe accuracy per epoch (mean of 3 seeds); tau = 1 pp, eta = 10; rho = 0.5 | Defined before Phase 3 runs |
| 2026-11-25 | Phases 1-6 executed on local RTX 3050 (implementation and runs by Claude at the student's request; see AI Use Declaration) | Time constraint |
| 2026-11-25 | Input size switched 64 -> 96 for all methods (pre-registered D-006 check, decided on val only: baseline clean acc 81.6 -> 91.7, macro-F1 73.3 -> 86.9, 3 seeds). All Phase 1-6 runs repeated at 96 px; 64 px results archived in results/64px | D-006 |
| 2026-11-25 | Phase 7 executed once (all 21 frozen 96 px runs), results in results/phase7_test.md | Final evaluation |
| 2026-11-29 | Post-Phase-7 extras, validation only: unseen families (defocus, JPEG) on frozen checkpoints; safeguard stress test at rho = 0.9 (fixed vs RC-WAA vs RC-WAA without safeguard, 3 seeds). Results in results/extra_* | Not used for any decision on the main results |
| 2026-12-02 | Bug fix: final_eval.py derived NLL/ECE on test from one-hot hard predictions (not real logits). These values were never reported; they are removed from the test outputs and the script now stores label-based metrics only. Accuracy / macro-F1 / balanced accuracy / worst-class values are unaffected | Found in review |
