"""Image transforms.

Phase 1 implements only ``augmentation: none``. Standard and proposed
augmentations are added in Phases 3–5 and must:
  * be applied to the ``train`` split only (enforced by ``build_datasets``),
  * never use horizontal flips (semantics of left/right signs, PROTOCOL 3.4).
"""
from __future__ import annotations

from torchvision import transforms as T


def build_eval_transform(img_size: int, mean, std) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size), antialias=True),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def build_train_transform(name: str, img_size: int, mean, std) -> T.Compose:
    if name == "none":
        # Corruption-based methods (fixed / rcwaa) are applied on the GPU per batch,
        # see rcwaa.augment; the dataset itself stays un-augmented.
        return build_eval_transform(img_size, mean, std)
    if name == "augmix":
        # torchvision AugMix (Hendrycks et al. 2020) on the resized image; no JSD loss (D-015).
        return T.Compose([
            T.Resize((img_size, img_size), antialias=True),
            T.AugMix(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    raise NotImplementedError(
        f"augmentation='{name}' is not implemented yet (Phase 1 supports only 'none')."
    )
