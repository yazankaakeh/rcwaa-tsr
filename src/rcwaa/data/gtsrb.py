"""GTSRB indexing.

Only the official *training* set is indexed here. The official test set is
handled exclusively by ``rcwaa.data.test_guard`` (Phase 7). See D-004.

On-disk layout created by ``torchvision.datasets.GTSRB(download=True)``::

    <root>/gtsrb/GTSRB/Training/<class:05d>/<track:05d>_<frame:05d>.ppm
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

NUM_CLASSES = 43

CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5t", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5t prohibited",
    "No entry", "General caution", "Dangerous curve left", "Dangerous curve right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5t",
]
assert len(CLASS_NAMES) == NUM_CLASSES

TRAIN_SUBDIR = Path("gtsrb") / "GTSRB" / "Training"


@dataclass(frozen=True)
class Sample:
    rel_path: str   # relative to <root>, POSIX style
    label: int
    track: str      # globally unique track id "<class>/<track>"


def training_dir(root: str | Path) -> Path:
    return Path(root) / TRAIN_SUBDIR


def download_training_set(root: str | Path) -> None:
    """Download only the official training split via torchvision."""
    from torchvision.datasets import GTSRB

    GTSRB(root=str(root), split="train", download=True)


def index_training_set(root: str | Path) -> list[Sample]:
    """Deterministically list all training images with label and track id."""
    root = Path(root)
    tdir = training_dir(root)
    if not tdir.is_dir():
        raise FileNotFoundError(
            f"{tdir} not found. Run `python scripts/prepare_data.py --data-root {root}` first."
        )
    samples: list[Sample] = []
    for class_dir in sorted(p for p in tdir.iterdir() if p.is_dir()):
        label = int(class_dir.name)
        if not 0 <= label < NUM_CLASSES:
            raise ValueError(f"Unexpected class folder {class_dir}")
        for img in sorted(class_dir.glob("*.ppm")):
            track_id = img.stem.split("_")[0]
            samples.append(
                Sample(
                    rel_path=img.relative_to(root).as_posix(),
                    label=label,
                    track=f"{label:02d}/{track_id}",
                )
            )
    if not samples:
        raise RuntimeError(f"No .ppm images found under {tdir}")
    return samples


def index_fingerprint(samples: list[Sample]) -> str:
    """SHA-256 over (path, label) pairs — detects a changed/partial dataset."""
    h = hashlib.sha256()
    for s in samples:
        h.update(f"{s.rel_path}|{s.label}\n".encode())
    return h.hexdigest()
