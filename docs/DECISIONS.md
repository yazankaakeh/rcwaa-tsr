# Architecture & Design Decisions

Short ADR-style log. Each entry: context → decision → consequences. Add a new entry before any major implementation change.

---

### D-001 — `src/` package layout + thin scripts
**Context:** Code will grow over 7 phases and be run from Colab notebooks and CLI.
**Decision:** All logic lives in the installable package `src/rcwaa`; `scripts/*.py` are thin CLIs; notebooks only call scripts.
**Consequences:** Notebooks never contain experimental logic, so a result can always be reproduced from a git commit + config. Tests can import the package.

### D-002 — Track-grouped, class-stratified split
**Context:** GTSRB train images are ~30-frame tracks of one physical sign.
**Decision:** Split by track within each class (70/15/15 train/probe/val). Frozen once, committed, fingerprint-verified on every run.
**Consequences:** Validation numbers will be *lower* than many tutorials report (they leak frames). This is intended.

### D-003 — Three-way split with a `probe` set
**Context:** Weakness-aware augmentation needs an error signal; using `val` for it would make `val` both target and judge.
**Decision:** Reserve a `probe` split used only for weakness estimation. Phase 1 does not read it.
**Consequences:** ~15 % less training data for all methods (equal for every method, so comparisons stay fair).

### D-004 — Official test set not downloaded before Phase 7
**Decision:** Phase 1–6 code only indexes `GTSRB/Training`. torchvision downloads the test archive only when `split="test"` is requested, which only `final_eval.py` will do.
**Consequences:** Accidental test peeking is physically impossible in the development phases.

### D-005 — ImageNet normalisation, no dataset statistics
**Decision:** Use ImageNet mean/std.
**Consequences:** Matches pretrained weights; no statistic is fitted on any split.

### D-006 — 64×64 input, full image (no ROI crop)
**Decision:** Resize the whole image to 64×64. 96×96 is a Phase-1 sensitivity check decided on `val`.
**Consequences:** Cheaper training on Colab; small final feature map (2×2). If 96 is clearly better on val, switch *before* Phase 2 and log it in PROTOCOL.

### D-007 — Model selection on val macro-F1, fixed epoch budget
**Decision:** No early stopping; train a fixed 30 epochs, keep the checkpoint with the best val macro-F1, also keep the last checkpoint.
**Consequences:** Identical compute budget across methods. Val metrics of the selected checkpoint are optimistically biased; the unbiased number comes from test in Phase 7.

### D-008 — Determinism settings
**Decision:** Seed Python/NumPy/PyTorch, seeded DataLoader generator and worker init, `cudnn.deterministic=True`, `benchmark=False`, `use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
**Consequences:** ~5–15 % slower. Some CUDA ops may still be non-deterministic (warned, not failed); we therefore rely on multiple seeds, not bitwise equality.

### D-009 — Datasets return `(image, label, index)`
**Decision:** Every dataset item carries its index into the global sample list.
**Consequences:** Predictions can be joined with any per-image metadata in Phase 2 (track, image size, brightness, blur) without re-running inference.

### D-010 — In-RAM image cache of decoded originals
**Context:** Colab has 2 vCPUs; decoding ~30 k `.ppm` files every epoch is a bottleneck.
**Decision:** Optionally decode once to uint8 arrays at **original resolution** before the DataLoader forks.
**Consequences:** ~0.3–0.5 GB RAM. Augmentations in later phases still operate on original-resolution images, so caching does not change what augmentation sees.

### D-011 — Resumable checkpoints
**Context:** Colab sessions disconnect.
**Decision:** `last.pt` stores model, optimiser, scheduler, AMP scaler, epoch, best score and RNG states; `--resume` continues the run in the same run directory.
**Consequences:** A resumed run is not guaranteed bitwise-identical to an uninterrupted one; resumes are recorded in `resume_log.txt`.

### D-012 — NumPy-only metrics
**Decision:** Implement metrics in NumPy with unit tests instead of depending on scikit-learn defaults.
**Consequences:** Exact metric definitions are visible and tested (e.g. macro averages ignore classes absent from the evaluated split).

### D-013 — GPU-side corruptions at model resolution
**Decision:** Corruptions (motion blur, Gaussian noise, brightness, contrast; severity 1-5) are applied per batch on the GPU to the 64x64 input in [0,1] space, for training, controller feedback and evaluation alike.
**Consequences:** Fast (an epoch takes ~7 s); corruption strength is defined at the resolution the deployed model sees. This deviates from D-010's "augment at original resolution".

### D-014 — On-disk decoded image cache
**Decision:** All training images are decoded once and pickled to `data/decoded_train_<key>.pkl`.
**Consequences:** Dataset build time drops from ~570 s to seconds on Windows. Pixel content is identical.

### D-015 — AugMix without JSD loss
**Decision:** Use torchvision `T.AugMix()` defaults on the resized image, with plain cross-entropy.
**Consequences:** A weaker AugMix than the original paper (which adds a Jensen-Shannon consistency loss). State this in the report.
