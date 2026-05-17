from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import rootutils
import torch
import yaml
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from torch.serialization import add_safe_globals

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataModule
from src.models.components.sar76 import SAR76
from src.models.sar76_module import SAR76Module


def build_datamodule(hparams: dict) -> PSMDataModule:
    data_cfg = dict(hparams["data"])
    data_cfg.pop("_target_", None)
    if data_cfg.get("data_dir") == "${paths.data_dir}":
        data_cfg["data_dir"] = str(Path(__file__).resolve().parents[1] / "data")
    data_cfg.setdefault("num_workers", 0)
    data_cfg.setdefault("pin_memory", False)
    return PSMDataModule(**data_cfg)


def build_model(hparams: dict) -> SAR76Module:
    model_cfg = dict(hparams["model"])
    net_cfg = dict(model_cfg.pop("net"))
    data_cfg = dict(hparams["data"])

    if net_cfg.get("input_size") == "${data.input_size}":
        net_cfg["input_size"] = data_cfg["input_size"]
    if net_cfg.get("window_size") == "${data.window_size}":
        net_cfg["window_size"] = data_cfg["window_size"]

    net_cfg.pop("_target_", None)
    model_cfg.pop("_target_", None)
    model_cfg.pop("optimizer", None)
    model_cfg.pop("scheduler", None)

    net = SAR76(**net_cfg)
    return SAR76Module(
        net=net,
        optimizer=torch.optim.Adam,
        scheduler=torch.optim.lr_scheduler.StepLR,
        **model_cfg,
    )


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    try:
        auc_pr = float(average_precision_score(labels, scores))
    except ValueError:
        auc_pr = float("nan")
    try:
        auc_roc = float(roc_auc_score(labels, scores))
    except ValueError:
        auc_roc = float("nan")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.nanargmax(f1))
    best_thr = float(thresholds[min(best_idx, len(thresholds) - 1)])
    pred = scores >= best_thr
    return {
        "auc_pr": auc_pr,
        "auc_roc": auc_roc,
        "best_f1": float(f1[best_idx]),
        "best_threshold": best_thr,
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "point_f1": float(f1_score(labels, pred, zero_division=0)),
    }


def recovery_mask(labels: np.ndarray, recovery_len: int) -> np.ndarray:
    mask = np.zeros_like(labels, dtype=bool)
    active = False
    for idx, val in enumerate(labels):
        if val == 1:
            active = True
        elif active:
            stop = min(len(labels), idx + recovery_len)
            mask[idx:stop] = labels[idx:stop] == 0
            active = False
    return mask


def recovery_fp_stats(labels: np.ndarray, scores: np.ndarray, threshold: float, recovery_len: int) -> dict[str, float | int]:
    mask = recovery_mask(labels, recovery_len)
    pred = scores >= threshold
    fp_count = int((pred & mask).sum())
    region_size = int(mask.sum())
    return {
        "recovery_region_size": region_size,
        "recovery_fp_count": fp_count,
        "recovery_fp_rate": float(fp_count / max(region_size, 1)),
    }


@torch.no_grad()
def run_hard_reset_with_release(
    model: SAR76Module,
    dm: PSMDataModule,
    device: torch.device,
    high_thr: float,
    low_thr: float,
    enter_count: int,
    exit_count: int,
    release_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dataset = dm.data_test
    base_data = dataset.data
    labels = dataset.labels.astype(int)
    window_size = dataset.window_size
    feature_dim = base_data.shape[1]

    scores = np.zeros(len(base_data), dtype=np.float32)
    state = "normal"
    high_run = 0
    low_run = 0
    release_progress = 0
    last_clean_point = base_data[0].copy()

    for idx in range(len(base_data)):
        if idx < window_size:
            prefix = np.repeat(base_data[[0]], window_size - idx - 1, axis=0)
            hist = base_data[: idx + 1].copy()
        else:
            prefix = None
            hist = base_data[idx - window_size + 1 : idx + 1].copy()

        if state == "anomaly" and idx > 0:
            cut = min(window_size - 1, idx)
            fill = np.repeat(last_clean_point[None, :], cut, axis=0)
            hist[:-1] = fill
        elif state == "recovery" and idx > 0:
            cut = min(window_size - 1, idx)
            release = min(release_progress, cut)
            keep_prefix = cut - release
            if keep_prefix > 0:
                fill = np.repeat(last_clean_point[None, :], keep_prefix, axis=0)
                hist[:keep_prefix] = fill

        window = np.concatenate([prefix, hist], axis=0) if prefix is not None else hist
        x = torch.as_tensor(window, dtype=torch.float32, device=device).reshape(1, window_size, feature_dim)
        out = model.model_step((x, torch.zeros(1, device=device)), mode="test")
        score = float(out["scores"].detach().cpu().numpy()[0])
        scores[idx] = score

        if state == "normal":
            if score >= high_thr:
                high_run += 1
            else:
                high_run = 0
            if high_run >= enter_count:
                state = "anomaly"
                low_run = 0
        elif state == "anomaly":
            if score <= low_thr:
                low_run += 1
            else:
                low_run = 0
            if low_run >= exit_count:
                state = "recovery" if release_steps > 0 else "normal"
                release_progress = 0
                high_run = 0
                low_run = 0
        else:
            release_progress += 1
            if score <= low_thr:
                last_clean_point = base_data[idx].copy()
            if release_progress >= release_steps:
                state = "normal"
                high_run = 0
                low_run = 0

        if state == "normal" and score <= low_thr:
            last_clean_point = base_data[idx].copy()

    return labels, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-score-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--high-k", type=float, default=1.0)
    parser.add_argument("--low-k", type=float, default=0.25)
    parser.add_argument("--enter-count", type=int, default=2)
    parser.add_argument("--exit-count", type=int, default=3)
    parser.add_argument("--recovery-len", type=int, default=20)
    parser.add_argument("--release-steps", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = np.loadtxt(args.baseline_score_dir / "labels.csv", delimiter=",").astype(int)
    baseline_scores = np.loadtxt(args.baseline_score_dir / "scores.csv", delimiter=",")
    val_thr_base = float(np.mean(baseline_scores) + np.std(baseline_scores))
    high_thr = float(np.mean(baseline_scores) + args.high_k * np.std(baseline_scores))
    low_thr = float(np.mean(baseline_scores) + args.low_k * np.std(baseline_scores))

    config_path = args.run_dir / ".hydra" / "config.yaml"
    hparams_path = args.run_dir / "csv" / "version_0" / "hparams.yaml"
    ckpt_path = args.run_dir / "checkpoints" / "last.ckpt"
    hparams = yaml.safe_load(
        config_path.read_text(encoding="utf-8") if config_path.exists() else hparams_path.read_text(encoding="utf-8")
    )
    dm = build_datamodule(hparams)
    dm.setup("test")
    model = build_model(hparams)
    add_safe_globals([partial])
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(args.device)

    release_labels, release_scores = run_hard_reset_with_release(
        model,
        dm,
        device=torch.device(args.device),
        high_thr=high_thr,
        low_thr=low_thr,
        enter_count=args.enter_count,
        exit_count=args.exit_count,
        release_steps=args.release_steps,
    )

    summary = {
        "config": {
            "run_dir": str(args.run_dir),
            "baseline_score_dir": str(args.baseline_score_dir),
            "high_thr": high_thr,
            "low_thr": low_thr,
            "enter_count": args.enter_count,
            "exit_count": args.exit_count,
            "recovery_len": args.recovery_len,
            "release_steps": args.release_steps,
        },
        "baseline": {
            "metrics": compute_metrics(labels, baseline_scores),
            "recovery": recovery_fp_stats(labels, baseline_scores, val_thr_base, args.recovery_len),
        },
        "hard_reset_release": {
            "metrics": compute_metrics(release_labels, release_scores),
            "recovery": recovery_fp_stats(release_labels, release_scores, val_thr_base, args.recovery_len),
        },
    }

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(args.output_dir / "scores.npz", labels=labels, baseline=baseline_scores, hard_reset_release=release_scores)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
