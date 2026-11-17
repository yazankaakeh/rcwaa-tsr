"""YAML config loading with dotted CLI overrides and a stable hash."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def _deep_merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply overrides like ``train.epochs=5``. Values are parsed as YAML."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                raise KeyError(f"Unknown config section '{p}' in override {item!r}")
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"Unknown config key '{key}' (typo?). Add it to the YAML first.")
        node[parts[-1]] = value
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return apply_overrides(cfg, overrides or [])


HASH_EXCLUDE = (
    "seed",                # seeds of one setting share a hash so they can be aggregated
    "runtime",             # output paths, determinism flag
    "data.root",           # machine-specific path
    "data.num_workers",    # throughput only
    "data.cache_images",   # throughput only
)


def config_hash(cfg: dict, exclude: tuple[str, ...] = HASH_EXCLUDE) -> str:
    """Hash of the *scientific* settings: same hash => same experimental condition."""
    payload = copy.deepcopy(cfg)
    for key in exclude:
        node, parts = payload, key.split(".")
        for p in parts[:-1]:
            node = node.get(p, {})
        node.pop(parts[-1], None)
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


merge = _deep_merge
