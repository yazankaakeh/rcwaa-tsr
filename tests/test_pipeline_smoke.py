"""End-to-end smoke test on a fake dataset (CPU, random init, 2 epochs)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def run(args, **kw):
    return subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True, **kw)


def test_prepare_train_resume_aggregate(fake_gtsrb, tmp_path):
    split = tmp_path / "split.json"
    r = run(["scripts/prepare_data.py", "--data-root", str(fake_gtsrb), "--split-file", str(split), "--no-download"])
    assert r.returncode == 0, r.stderr
    r = run(["scripts/prepare_data.py", "--data-root", str(fake_gtsrb), "--split-file", str(split), "--no-download"])
    assert "Verified existing split" in r.stdout

    common = ["scripts/train.py", "--data-root", str(fake_gtsrb), "--output-dir", str(tmp_path / "runs"),
              "--set", f"data.split_file={split}", "model.pretrained=false", "data.img_size=32",
              "train.epochs=2", "train.batch_size=32", "data.num_workers=0"]
    for seed in (0, 1):
        r = run([*common, "--seed", str(seed)])
        assert r.returncode == 0, r.stderr[-3000:]

    runs = sorted((tmp_path / "runs" / "baseline_noaug").iterdir())
    assert len(runs) == 2
    hashes = {p.name.split("__")[1] for p in runs}
    assert len(hashes) == 1, "seeds of one setting must share a config hash"
    for p in runs:
        for f in ("config.yaml", "env.json", "metrics.jsonl", "best.pt", "last.pt", "summary.json",
                  "val_predictions_best.npz", "val_per_class_best.csv", "val_confusion_best.csv"):
            assert (p / f).exists(), f
        lines = (p / "metrics.jsonl").read_text().strip().splitlines()
        assert len(lines) == 2

    # refuses to silently retrain
    r = run([*common, "--seed", "0"])
    assert r.returncode != 0 and "already complete" in (r.stdout + r.stderr)

    # resume: pretend the run was planned for 3 epochs and got interrupted after 2
    p = runs[0]
    (p / "summary.json").unlink()
    cfg_txt = (p / "config.yaml").read_text().replace("epochs: 2", "epochs: 3")
    (p / "config.yaml").write_text(cfg_txt)
    r = run(["scripts/train.py", "--resume", str(p)])
    assert r.returncode == 0, r.stderr[-3000:]
    assert "Resuming from epoch 2" in r.stdout
    assert len((p / "metrics.jsonl").read_text().strip().splitlines()) == 3
    assert (p / "resume_log.txt").exists() and (p / "summary.json").exists()

    r = run(["scripts/aggregate_runs.py", str(tmp_path / "runs" / "baseline_noaug")])
    assert r.returncode == 0, r.stderr
    assert "| baseline_noaug |" in r.stdout


def test_test_set_is_locked(monkeypatch):
    from rcwaa.data.test_guard import LockedTestSetError, assert_test_access_allowed
    monkeypatch.delenv("RCWAA_FINAL_EVAL", raising=False)
    with pytest.raises(LockedTestSetError):
        assert_test_access_allowed("unit test")


def test_train_code_never_touches_test_folder():
    for f in list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").glob("*.py")):
        if f.name == "test_guard.py":
            continue
        txt = f.read_text()
        assert "Final_Test" not in txt and 'split="test"' not in txt, f
