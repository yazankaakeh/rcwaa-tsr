import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture
def fake_gtsrb(tmp_path):
    """Tiny GTSRB-shaped tree: 43 classes x 5 tracks x 3 frames, random sizes."""
    rng = np.random.default_rng(0)
    base = tmp_path / "gtsrb" / "GTSRB" / "Training"
    for c in range(43):
        d = base / f"{c:05d}"
        d.mkdir(parents=True)
        for t in range(5):
            for fr in range(3):
                s = int(rng.integers(20, 50))
                arr = rng.integers(0, 255, (s, s, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{t:05d}_{fr:05d}.ppm")
    return tmp_path
