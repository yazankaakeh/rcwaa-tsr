import pytest

from rcwaa.data.gtsrb import Sample, index_training_set
from rcwaa.data.splits import (SplitIntegrityError, check_no_track_leakage, load_split,
                               make_track_split, save_split)


def synthetic(n_classes=5, tracks=20, frames=30):
    return [Sample(f"c{c}/t{t}_{f}.ppm", c, f"{c:02d}/{t}")
            for c in range(n_classes) for t in range(tracks) for f in range(frames)]


def test_tracks_never_cross_splits():
    s = synthetic()
    split = make_track_split(s, seed=0)
    check_no_track_leakage(split, s)
    tracks = {k: {s[i].track for i in v} for k, v in split.items()}
    assert not (tracks["train"] & tracks["val"])
    assert not (tracks["train"] & tracks["probe"])
    assert not (tracks["probe"] & tracks["val"])


def test_every_class_in_every_split_and_fractions():
    s = synthetic(tracks=20)
    split = make_track_split(s, seed=0)
    for name, expected in (("train", 14), ("probe", 3), ("val", 3)):
        for c in range(5):
            n_tracks = len({s[i].track for i in split[name] if s[i].label == c})
            assert n_tracks == expected


def test_deterministic_and_seed_sensitive():
    s = synthetic()
    assert make_track_split(s, seed=0) == make_track_split(s, seed=0)
    assert make_track_split(s, seed=0) != make_track_split(s, seed=1)


def test_leak_detection():
    s = synthetic()
    split = make_track_split(s, seed=0)
    split["val"].append(split["train"][0])  # same image in two splits
    with pytest.raises(SplitIntegrityError):
        check_no_track_leakage(split, s)


def test_roundtrip_and_fingerprint(fake_gtsrb, tmp_path):
    samples = index_training_set(fake_gtsrb)
    assert len(samples) == 43 * 5 * 3
    split = make_track_split(samples, seed=0)
    path = tmp_path / "split.json"
    save_split(path, split, samples, 0, {"train": .7, "probe": .15, "val": .15})
    loaded, _ = load_split(path, samples)
    assert loaded == split
    with pytest.raises(SplitIntegrityError):
        load_split(path, samples[:-1])  # dataset changed
