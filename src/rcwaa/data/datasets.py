"""Dataset wrappers and loader construction."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..utils.seed import make_generator, seed_worker
from .gtsrb import Sample
from .transforms import build_eval_transform, build_train_transform


class GTSRBSubset(Dataset):
    """Items are ``(image, label, global_index)`` (D-009)."""

    def __init__(self, root: str | Path, samples: list[Sample], indices: list[int],
                 transform: Callable | None = None, cache: bool = False):
        self.root = Path(root)
        self.samples = samples
        self.indices = list(indices)
        self.transform = transform
        self._cache: list[np.ndarray] | None = None
        if cache:
            self.preload()

    def preload(self) -> None:
        """Decode every image once at original resolution (D-010), via the on-disk cache (D-014)."""
        arrays = decoded_cache(self.root, self.samples)
        self._cache = [arrays[i] for i in self.indices]

    def _read(self, global_idx: int) -> np.ndarray:
        with Image.open(self.root / self.samples[global_idx].rel_path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        gidx = self.indices[i]
        arr = self._cache[i] if self._cache is not None else self._read(gidx)
        img = Image.fromarray(arr)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.samples[gidx].label, gidx

    @property
    def labels(self) -> np.ndarray:
        return np.array([self.samples[i].label for i in self.indices])


_DECODED: dict = {}


def decoded_cache(root: Path, samples: list[Sample]) -> list[np.ndarray]:
    """All training images decoded once and pickled next to the data (D-014).

    Decoding ~27k small .ppm files takes ~10 min on Windows (per-file open cost);
    the pickle loads in seconds. Keyed by the sample list, so a changed index
    rebuilds it. Contents are identical to decoding the files directly.
    """
    key = hashlib.sha256("|".join(s.rel_path for s in samples).encode()).hexdigest()[:16]
    if key in _DECODED:
        return _DECODED[key]
    path = Path(root) / f"decoded_train_{key}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            arrays = pickle.load(f)
    else:
        arrays = []
        for s in samples:
            with Image.open(Path(root) / s.rel_path) as im:
                arrays.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(arrays, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
    _DECODED[key] = arrays
    return arrays


def build_datasets(cfg: dict, samples: list[Sample], split: dict[str, list[int]],
                   which: tuple[str, ...] = ("train", "val")) -> dict[str, GTSRBSubset]:
    """Augmentation is attached to the ``train`` split only; all others get the eval transform."""
    d = cfg["data"]
    eval_tf = build_eval_transform(d["img_size"], d["mean"], d["std"])
    train_tf = build_train_transform(d["augmentation"], d["img_size"], d["mean"], d["std"])
    out = {}
    for name in which:
        tf = train_tf if name == "train" else eval_tf
        out[name] = GTSRBSubset(d["root"], samples, split[name], tf, cache=d.get("cache_images", False))
    return out


def build_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int,
                 seed: int, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        persistent_workers=num_workers > 0,
    )
