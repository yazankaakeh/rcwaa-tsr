#!/usr/bin/env python
"""Train one model for one seed and record everything needed to reproduce it.

Usage
-----
    python scripts/train.py --config configs/baseline.yaml --seed 0
    python scripts/train.py --config configs/rcwaa.yaml --seed 1
    python scripts/train.py --resume runs/rcwaa/seed0__<hash>

Methods (PROTOCOL §6, Phase 5):
    data.augmentation=none, augment.method=none   -> standard training (Phase 1 baseline)
    augment.method=fixed                          -> fixed-probability corruption augmentation
    data.augmentation=augmix                      -> AugMix (torchvision, no JSD loss)
    augment.method=rcwaa                          -> proposed controller (+ safeguard)

Run directory  <output_dir>/<experiment>/seed<seed>__<config_hash>/
    config.yaml, env.json, metrics.jsonl, best.pt, last.pt,
    val_metrics_best.json, val_predictions_best.npz, val_per_class_best.csv,
    val_confusion_best.csv, robust_val_best.json, policy_trace.npz (rcwaa), summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT

import numpy as np
import torch
import torch.nn as nn

from rcwaa.augment.corruptions import FAMILIES, SEVERITY_PARAMS, Normalizer, corrupt_mixed
from rcwaa.augment.policy import AllocationPolicy
from rcwaa.data.datasets import build_datasets, build_loader
from rcwaa.data.gtsrb import CLASS_NAMES, index_training_set
from rcwaa.data.splits import load_split
from rcwaa.engine import build_optimizer, build_scheduler, predict, train_one_epoch
from rcwaa.eval.metrics import classification_metrics, scalar_view
from rcwaa.eval.robust import (ROBUST_KEYS, SEEN, all_conditions, cell_error, predict_conditions,
                               robust_report, to_device_tensors)
from rcwaa.models import build_model, count_parameters
from rcwaa.utils.config import config_hash, load_config, save_config
from rcwaa.utils.env import collect_env
from rcwaa.utils.seed import get_rng_state, seed_everything, set_rng_state

DEFAULT_AUGMENT = {"method": "none"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--seed", type=int, default=None, help="overrides cfg.seed")
    ap.add_argument("--data-root", default=None, help="overrides cfg.data.root")
    ap.add_argument("--output-dir", default=None, help="overrides cfg.runtime.output_dir")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", default=None, help="run directory to resume")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing run dir")
    return ap.parse_args()


def resolve_config(args) -> tuple[dict, Path, bool]:
    if args.resume:
        run_dir = Path(args.resume)
        cfg = load_config(run_dir / "config.yaml")
        return cfg, run_dir, True
    overrides = list(args.set)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.data_root:
        overrides.append(f"data.root={args.data_root}")
    if args.output_dir:
        overrides.append(f"runtime.output_dir={args.output_dir}")
    cfg = load_config(args.config, overrides)
    out = Path(cfg["runtime"]["output_dir"])
    if not out.is_absolute():
        out = REPO_ROOT / out
    run_dir = out / cfg["experiment"] / f"seed{cfg['seed']}__{config_hash(cfg)}"
    if run_dir.exists():
        if args.overwrite:
            shutil.rmtree(run_dir)
        elif (run_dir / "summary.json").exists():
            raise SystemExit(f"{run_dir} is already complete. Use --overwrite to retrain.")
        else:
            raise SystemExit(f"{run_dir} exists but is incomplete. Use --resume {run_dir}")
    run_dir.mkdir(parents=True)
    return cfg, run_dir, False


def write_per_class_csv(path: Path, m: dict) -> None:
    pc = m["per_class"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "support", "precision", "recall", "f1"])
        for c in range(len(CLASS_NAMES)):
            w.writerow([c, CLASS_NAMES[c], pc["support"][c], pc["precision"][c], pc["recall"][c], pc["f1"][c]])


def repo_path(p: str | None) -> Path | None:
    if not p:
        return None
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def main() -> None:
    args = parse_args()
    cfg, run_dir, resuming = resolve_config(args)
    seed = int(cfg["seed"])
    seed_everything(seed, deterministic=cfg["runtime"]["deterministic"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    aug = cfg.get("augment", DEFAULT_AUGMENT)
    method = aug["method"]
    ev = cfg["eval"]
    K = cfg["model"]["num_classes"]

    # ---------------- data ----------------
    split_file = repo_path(cfg["data"]["split_file"])
    samples = index_training_set(cfg["data"]["root"])
    split, split_meta = load_split(split_file, samples)
    need_probe = method == "rcwaa" or ev.get("log_probe_clean", False)
    which = ("train", "val", "probe") if need_probe else ("train", "val")
    t0 = time.time()
    dsets = build_datasets(cfg, samples, split, which=which)
    print(f"Datasets ready in {time.time() - t0:.1f}s | " + " ".join(f"{k}={len(v)}" for k, v in dsets.items()))
    nw = cfg["data"]["num_workers"]
    train_loader = build_loader(dsets["train"], cfg["train"]["batch_size"], True, nw, seed)
    val_loader = build_loader(dsets["val"], cfg["eval"]["batch_size"], False, nw, seed)
    norm = Normalizer(cfg["data"]["mean"], cfg["data"]["std"], device)
    probe_X = probe_y = None
    if need_probe:
        probe_X, probe_y, _ = to_device_tensors(dsets["probe"], device)

    # ---------------- augmentation policy (GPU side) ----------------
    policy, aug_gen, batch_hook, ref_curve = None, None, None, None
    if method in ("fixed", "rcwaa"):
        class_freq = np.bincount(dsets["train"].labels, minlength=K)
        policy = AllocationPolicy(K, class_freq, aug)
        init_file = repo_path(aug.get("controller", {}).get("init_error_file"))
        if method == "rcwaa" and init_file:
            policy.set_error(np.load(init_file))
        ref_file = repo_path(aug.get("safeguard", {}).get("reference_file"))
        if method == "rcwaa" and policy.use_safeguard:
            if not ref_file or not ref_file.exists():
                raise SystemExit(f"Safeguard reference curve missing: {ref_file} (run scripts/diagnose.py)")
            ref_curve = json.loads(ref_file.read_text())["probe_clean_acc_mean"]
        aug_gen = torch.Generator(device=device)
        aug_gen.manual_seed(seed + 7777)

        def batch_hook(x, y):
            fam, sev = policy.sample(y, aug_gen)
            if (fam >= 0).any():
                x = norm.from01(corrupt_mixed(norm.to01(x), fam, sev, aug_gen))
            return x
    elif method != "none":
        raise SystemExit(f"Unknown augment.method {method!r}")

    # ---------------- model / optim ----------------
    m = cfg["model"]
    model = build_model(m["name"], m["num_classes"], m["pretrained"], m["dropout"]).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, len(train_loader), cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])
    select_key = cfg["train"]["select_metric"]

    start_epoch, best_score, best_epoch = 0, -float("inf"), -1
    trace = {"P": [], "mu": [], "probe_err": []}
    if resuming:
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        train_loader.generator.set_state(ck["loader_generator"])
        if policy is not None:
            policy.load_state_dict(ck["policy"])
            aug_gen.set_state(ck["aug_gen"].cpu())
            trace = ck.get("trace", trace)
        start_epoch, best_score, best_epoch = ck["epoch"] + 1, ck["best_score"], ck["best_epoch"]
        with open(run_dir / "resume_log.txt", "a") as f:
            f.write(f"resumed at epoch {start_epoch} ({time.strftime('%Y-%m-%d %H:%M:%S')})\n")
        print(f"Resuming from epoch {start_epoch}")
    else:
        save_config(cfg, run_dir / "config.yaml")
        env = collect_env(REPO_ROOT)
        env.update({
            "config_hash": config_hash(cfg),
            "split_file": str(split_file.relative_to(REPO_ROOT)) if split_file.is_relative_to(REPO_ROOT) else str(split_file),
            "split_meta": {k: split_meta[k] for k in ("version", "seed", "fractions", "dataset_fingerprint")},
            "n_params": count_parameters(model),
            "device": str(device),
            "amp": amp,
            "corruption_families": list(FAMILIES),
            "corruption_severity_params": SEVERITY_PARAMS,
        })
        with open(run_dir / "env.json", "w") as f:
            json.dump(env, f, indent=2)
        if env.get("git_dirty"):
            print("WARNING: git working tree is dirty; commit before runs you intend to report.")

    # ---------------- train ----------------
    log_path = run_dir / "metrics.jsonl"
    run_t0 = time.time()
    feedback_every = int(aug.get("controller", {}).get("feedback_every", 1))
    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        tr = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, criterion,
                             device, amp, cfg["train"]["grad_clip_norm"], batch_hook=batch_hook)
        logits, y, _ = predict(model, val_loader, device, amp)
        vm = classification_metrics(logits, y, m["num_classes"], cfg["eval"]["ece_bins"])
        row = {"epoch": epoch, **tr, **scalar_view(vm, "val_")}

        # ---- probe split: clean accuracy log + controller feedback ----
        if need_probe:
            fb_t0 = time.time()
            do_feedback = method == "rcwaa" and (epoch + 1) % feedback_every == 0
            conds = all_conditions(SEEN) if do_feedback else [(None, None)]
            preds = predict_conditions(model, probe_X, norm, conds, amp, seed=4242)
            row["probe_clean_acc"] = float((preds[(None, None)] == probe_y).mean())
            if do_feedback:
                err = cell_error(preds, probe_y, K, SEEN)
                ref = ref_curve[min(epoch, len(ref_curve) - 1)] if ref_curve else None
                policy.feedback(err, row["probe_clean_acc"], ref)
                row["probe_mean_corr_err"] = float(np.nanmean(err))
                trace["probe_err"].append(err.astype(np.float32))
            row["feedback_time_s"] = time.time() - fb_t0
        if policy is not None:
            row.update(policy.summary())
            trace["P"].append(policy.P.astype(np.float32))
            trace["mu"].append(policy.mu)

        score = vm[select_key]
        improved = score > best_score
        if improved:
            best_score, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "score": score}, run_dir / "best.pt")
        row["is_best"] = improved
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        ck = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "rng": get_rng_state(), "loader_generator": train_loader.generator.get_state(),
            "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch,
        }
        if policy is not None:
            ck.update({"policy": policy.state_dict(), "aug_gen": aug_gen.get_state(), "trace": trace})
        torch.save(ck, run_dir / "last.pt")
        extra = f" probe={row['probe_clean_acc']:.4f}" if "probe_clean_acc" in row else ""
        if policy is not None:
            extra += f" mu={policy.mu:.2f} pmax={policy.P.max():.3f}"
        print(f"[{epoch + 1:02d}/{cfg['train']['epochs']}] loss={tr['train_loss']:.4f} "
              f"val_acc={vm['accuracy']:.4f} val_mF1={vm['macro_f1']:.4f}{extra} "
              f"{'*' if improved else ''} ({tr['epoch_time_s']:.0f}s)", flush=True)

    train_wall = time.time() - run_t0
    if policy is not None:
        np.savez_compressed(run_dir / "policy_trace.npz", P=np.array(trace["P"]), mu=np.array(trace["mu"]),
                            probe_err=np.array(trace["probe_err"]) if trace["probe_err"] else np.zeros(0))

    # ---------------- final val report of the selected checkpoint ----------------
    last_logits, last_y, _ = predict(model, val_loader, device, amp)
    last_vm = classification_metrics(last_logits, last_y, m["num_classes"], cfg["eval"]["ece_bins"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=False)["model"])
    logits, y, idx = predict(model, val_loader, device, amp)
    vm = classification_metrics(logits, y, m["num_classes"], cfg["eval"]["ece_bins"])
    np.savez_compressed(run_dir / "val_predictions_best.npz", logits=logits, targets=y, indices=idx)
    with open(run_dir / "val_metrics_best.json", "w") as f:
        json.dump(vm, f, indent=1)
    write_per_class_csv(run_dir / "val_per_class_best.csv", vm)
    np.savetxt(run_dir / "val_confusion_best.csv", np.array(vm["confusion_matrix"]), fmt="%d", delimiter=",")

    robust = None
    if ev.get("robust_final", True):
        val_X, val_y, _ = to_device_tensors(dsets["val"], device)
        rpreds = predict_conditions(model, val_X, norm, all_conditions(), amp, seed=9001)
        robust = robust_report(rpreds, val_y, K)
        robust["cell_error_seen"] = np.nan_to_num(cell_error(rpreds, val_y, K, SEEN), nan=-1).tolist()
        with open(run_dir / "robust_val_best.json", "w") as f:
            json.dump(robust, f, indent=1)

    summary = {
        "experiment": cfg["experiment"],
        "method": method if cfg["data"]["augmentation"] == "none" else cfg["data"]["augmentation"],
        "seed": seed,
        "config_hash": config_hash(cfg),
        "best_epoch": best_epoch,
        "select_metric": select_key,
        "val_best": scalar_view(vm),
        "val_last": scalar_view(last_vm),
        "val_robust": {k: robust[k] for k in ROBUST_KEYS if robust and k in robust},
        "train_wall_time_s": train_wall,
        "note": "Validation metrics only. Official test set untouched (Phase 7).",
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
