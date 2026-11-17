"""Track-grouped, class-stratified train/probe/val split (D-002, D-003)."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .gtsrb import NUM_CLASSES, Sample, index_fingerprint

SPLIT_VERSION = 1
DEFAULT_FRACTIONS = {"train": 0.70, "probe": 0.15, "val": 0.15}
HELD_OUT = ("probe", "val")


class SplitIntegrityError(RuntimeError):
    pass


def make_track_split(
    samples: list[Sample],
    fractions: dict[str, float] = DEFAULT_FRACTIONS,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Assign whole tracks to splits, separately for each class.

    For each class the (sorted) track ids are shuffled with a fixed RNG; the
    first ``round(f_val * n)`` go to val, the next ``round(f_probe * n)`` to
    probe (each at least 1), the rest to train.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(f"Fractions must sum to 1, got {fractions}")
    if set(fractions) != {"train", *HELD_OUT}:
        raise ValueError(f"Fractions must have keys train/probe/val, got {list(fractions)}")

    rng = np.random.default_rng(seed)
    tracks_by_class: dict[int, list[str]] = defaultdict(list)
    for s in samples:
        if s.track not in tracks_by_class[s.label]:
            tracks_by_class[s.label].append(s.track)

    track_to_split: dict[str, str] = {}
    for label in sorted(tracks_by_class):
        tracks = sorted(tracks_by_class[label])
        n = len(tracks)
        if n < 3:
            raise SplitIntegrityError(f"Class {label} has only {n} tracks; need >= 3.")
        order = rng.permutation(n)
        n_val = max(1, int(round(fractions["val"] * n)))
        n_probe = max(1, int(round(fractions["probe"] * n)))
        if n_val + n_probe >= n:  # keep at least one training track
            n_val, n_probe = 1, 1
        for rank, idx in enumerate(order):
            if rank < n_val:
                split = "val"
            elif rank < n_val + n_probe:
                split = "probe"
            else:
                split = "train"
            track_to_split[tracks[idx]] = split

    out: dict[str, list[int]] = {"train": [], "probe": [], "val": []}
    for i, s in enumerate(samples):
        out[track_to_split[s.track]].append(i)
    check_no_track_leakage(out, samples)
    return out


def check_no_track_leakage(split: dict[str, list[int]], samples: list[Sample]) -> None:
    seen: dict[str, str] = {}
    all_idx: set[int] = set()
    for name, idxs in split.items():
        for i in idxs:
            if i in all_idx:
                raise SplitIntegrityError(f"Sample {i} appears in more than one split")
            all_idx.add(i)
            t = samples[i].track
            if t in seen and seen[t] != name:
                raise SplitIntegrityError(f"Track {t} appears in both '{seen[t]}' and '{name}'")
            seen[t] = name
    if len(all_idx) != len(samples):
        raise SplitIntegrityError("Split does not cover every sample exactly once")


def split_stats(split: dict[str, list[int]], samples: list[Sample]) -> dict:
    stats = {}
    for name, idxs in split.items():
        counts = np.bincount([samples[i].label for i in idxs], minlength=NUM_CLASSES)
        stats[name] = {
            "n_images": len(idxs),
            "n_tracks": len({samples[i].track for i in idxs}),
            "min_class_count": int(counts.min()),
            "per_class": counts.tolist(),
        }
    return stats


def save_split(path: str | Path, split: dict[str, list[int]], samples: list[Sample],
               seed: int, fractions: dict[str, float]) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SPLIT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "fractions": fractions,
        "grouping": "track (per class)",
        "dataset_fingerprint": index_fingerprint(samples),
        "n_samples": len(samples),
        "stats": split_stats(split, samples),
        # store relative paths, not indices, so the file is human-auditable
        "splits": {k: [samples[i].rel_path for i in v] for k, v in split.items()},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)
    return payload


def load_split(path: str | Path, samples: list[Sample]) -> tuple[dict[str, list[int]], dict]:
    """Load a frozen split and verify it against the current dataset index."""
    with open(path) as f:
        payload = json.load(f)
    fp = index_fingerprint(samples)
    if payload["dataset_fingerprint"] != fp:
        raise SplitIntegrityError(
            "Dataset fingerprint mismatch: the images on disk differ from those the split was "
            f"created for.\n  split file: {payload['dataset_fingerprint']}\n  on disk:    {fp}"
        )
    pos = {s.rel_path: i for i, s in enumerate(samples)}
    split = {k: [pos[p] for p in v] for k, v in payload["splits"].items()}
    check_no_track_leakage(split, samples)
    meta = {k: v for k, v in payload.items() if k != "splits"}
    return split, meta
