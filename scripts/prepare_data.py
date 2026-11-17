#!/usr/bin/env python
"""Phase 0/1: download the official GTSRB *training* set and create/verify the frozen split.

Usage
-----
    python scripts/prepare_data.py --data-root /content/data            # create or verify
    python scripts/prepare_data.py --data-root /content/data --verify-only

The split file is created once (seed 0) and must then be committed to git.
Re-creating it requires --force and must be logged in docs/PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import json
import sys

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT

from rcwaa.data.gtsrb import download_training_set, index_fingerprint, index_training_set, training_dir
from rcwaa.data.splits import DEFAULT_FRACTIONS, load_split, make_track_split, save_split, split_stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split-file", default=str(REPO_ROOT / "splits" / "gtsrb_tracksplit_v1.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split (log it!)")
    args = ap.parse_args()

    if not args.no_download and not training_dir(args.data_root).is_dir():
        print("Downloading official GTSRB training set (test set is NOT downloaded) ...")
        download_training_set(args.data_root)

    samples = index_training_set(args.data_root)
    print(f"Indexed {len(samples)} training images, {len({s.track for s in samples})} tracks.")
    print(f"Dataset fingerprint: {index_fingerprint(samples)}")

    from pathlib import Path
    split_path = Path(args.split_file)
    if split_path.exists() and not args.force:
        split, meta = load_split(split_path, samples)
        print(f"Verified existing split {split_path} (seed={meta['seed']}): no track leakage, fingerprint OK.")
    else:
        if args.verify_only:
            print(f"ERROR: {split_path} does not exist.", file=sys.stderr)
            return 1
        if split_path.exists():
            print("WARNING: overwriting existing split because --force was given. Log this in PROTOCOL.md.")
        split = make_track_split(samples, DEFAULT_FRACTIONS, seed=args.seed)
        save_split(split_path, split, samples, args.seed, DEFAULT_FRACTIONS)
        print(f"Created split {split_path}. Commit it to git now.")

    stats = split_stats(split, samples)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in stats.items()},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
