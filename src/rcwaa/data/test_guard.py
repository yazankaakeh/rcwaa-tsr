"""Gatekeeper for the official GTSRB test set (PROTOCOL §10, D-004).

The test set is only ever loaded through ``load_official_test``. It refuses
unless ``RCWAA_FINAL_EVAL=1`` is set and appends every access to
``TEST_ACCESS_LOG.md`` in the repository root.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

ENV_FLAG = "RCWAA_FINAL_EVAL"
LOG_FILE = Path(__file__).resolve().parents[3] / "TEST_ACCESS_LOG.md"


class LockedTestSetError(RuntimeError):
    pass


def assert_test_access_allowed(reason: str) -> None:
    if os.environ.get(ENV_FLAG) != "1":
        raise LockedTestSetError(
            "The official GTSRB test set is locked until Phase 7. "
            f"Set {ENV_FLAG}=1 only for the final, pre-registered evaluation."
        )
    with open(LOG_FILE, "a") as f:
        f.write(f"| {datetime.now(timezone.utc).isoformat()} | {reason} |\n")


def load_official_test(root: str | Path, reason: str, transform=None):
    assert_test_access_allowed(reason)
    from torchvision.datasets import GTSRB

    return GTSRB(root=str(root), split="test", download=True, transform=transform)
