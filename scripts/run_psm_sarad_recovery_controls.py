from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import deque

import numpy as np
import rootutils
import torch
import yaml
from functools import partial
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
    in_seg = False
    end = -1
    for idx, val in enumerate(labels):
        if val == 1:
            in_seg = True
            end = idx
        elif in_seg:
            start = idx
            stop = min(len(labels), idx + recovery_len)
            mask[start:stop] = labels[start:stop] == 0
            in_seg = False
    if in_seg:
        start = end + 1
        stop = min(len(labels), start + recovery_len)
        mask[start:stop] = labels[start:stop] == 0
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


def hysteresis_filter(
    scores: np.ndarray,
    high_thr: float,
    low_thr: float,
    enter_count: int,
    exit_count: int,
    suppress_recovery_score: bool,
) -> tuple[np.ndarray, np.ndarray]:
    state = 0
    high_run = 0
    low_run = 0
    pred = np.zeros_like(scores, dtype=bool)
    filtered = scores.copy()

    for idx, score in enumerate(scores):
        if state == 0:
            if score >= high_thr:
                high_run += 1
            else:
                high_run = 0
            if high_run >= enter_count:
                state = 1
                low_run = 0
        else:
            if score <= low_thr:
                low_run += 1
            else:
                low_run = 0
            if suppress_recovery_score:
                filtered[idx] = min(filtered[idx], low_thr)
            if low_run >= exit_count:
                state = 0
                high_run = 0
                low_run = 0
        pred[idx] = state == 1
    return filtered, pred


@torch.no_grad()
def run_clean_context_reset(
    model: SAR76Module,
    dm: PSMDataModule,
    device: torch.device,
    high_thr: float,
    low_thr: float,
    enter_count: int,
    exit_count: int,
    reset_value: str,
    reset_tail_k: int,
    trigger_mode: str,
    trend_window: int,
    trend_delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dataset = dm.data_test
    base_data = dataset.data
    labels = dataset.labels.astype(int)
    window_size = dataset.window_size
    feature_dim = base_data.shape[1]

    scores = np.zeros(len(base_data), dtype=np.float32)
    state = 0
    high_run = 0
    low_run = 0
    last_clean_point = base_data[0].copy()
    recent_scores: list[float] = []

    for idx in range(len(base_data)):
        if idx < window_size:
            prefix = np.repeat(base_data[[0]], window_size - idx - 1, axis=0)
            hist = base_data[: idx + 1].copy()
        else:
            prefix = None
            hist = base_data[idx - window_size + 1 : idx + 1].copy()

        if state == 1 and idx > 0:
            cut = min(window_size - 1, idx, reset_tail_k)
            if reset_value == "last_clean":
                fill = np.repeat(last_clean_point[None, :], cut, axis=0)
            else:
                fill = np.repeat(base_data[[0]], cut, axis=0)
            if cut > 0:
                hist[-1 - cut : -1] = fill

        if prefix is not None:
            window = np.concatenate([prefix, hist], axis=0)
        else:
            window = hist

        x = torch.as_tensor(window, dtype=torch.float32, device=device).reshape(1, window_size, feature_dim)
        out = model.model_step((x, torch.zeros(1, device=device)), mode="test")
        score = float(out["scores"].detach().cpu().numpy()[0])
        scores[idx] = score
        recent_scores.append(score)

        is_high = score >= high_thr
        if trigger_mode == "high_only":
            trigger_ok = is_high
        else:
            if len(recent_scores) > trend_window:
                trend = score - recent_scores[-1 - trend_window]
            else:
                trend = 0.0
            trigger_ok = is_high and trend >= trend_delta

        if state == 0:
            if trigger_ok:
                high_run += 1
            else:
                high_run = 0
            if high_run >= enter_count:
                state = 1
                low_run = 0
        else:
            if score <= low_thr:
                low_run += 1
            else:
                low_run = 0
            if low_run >= exit_count:
                state = 0
                high_run = 0
                low_run = 0
                last_clean_point = base_data[idx].copy()
        if state == 0 and score <= low_thr:
            last_clean_point = base_data[idx].copy()

    return labels, scores


@torch.no_grad()
def run_clean_memory_update(
    model: SAR76Module,
    dm: PSMDataModule,
    device: torch.device,
    high_thr: float,
    low_thr: float,
    enter_count: int,
    exit_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dataset = dm.data_test
    base_data = dataset.data
    labels = dataset.labels.astype(int)
    window_size = dataset.window_size
    feature_dim = base_data.shape[1]

    scores = np.zeros(len(base_data), dtype=np.float32)
    state = 0
    high_run = 0
    low_run = 0

    clean_buffer: deque[np.ndarray] = deque(maxlen=window_size)
    seed_point = base_data[0].copy()
    for _ in range(window_size - 1):
        clean_buffer.append(seed_point.copy())

    for idx in range(len(base_data)):
        current_point = base_data[idx].copy()
        hist_points = list(clean_buffer)
        hist_points.append(current_point)
        window = np.stack(hist_points[-window_size:], axis=0)

        x = torch.as_tensor(window, dtype=torch.float32, device=device).reshape(1, window_size, feature_dim)
        out = model.model_step((x, torch.zeros(1, device=device)), mode="test")
        score = float(out["scores"].detach().cpu().numpy()[0])
        scores[idx] = score

        if state == 0:
            clean_buffer.append(current_point)
            if score >= high_thr:
                high_run += 1
            else:
                high_run = 0
            if high_run >= enter_count:
                state = 1
                low_run = 0
                high_run = 0
        else:
            if score <= low_thr:
                low_run += 1
            else:
                low_run = 0
            if low_run >= exit_count:
                state = 0
                high_run = 0
                low_run = 0
                clean_buffer.append(current_point)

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
    parser.add_argument("--reset-tail-k", type=int, default=9)
    parser.add_argument("--trigger-mode", choices=["high_only", "high_rising"], default="high_only")
    parser.add_argument("--trend-window", type=int, default=3)
    parser.add_argument("--trend-delta", type=float, default=0.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    labels = np.loadtxt(args.baseline_score_dir / "labels.csv", delimiter=",").astype(int)
    baseline_scores = np.loadtxt(args.baseline_score_dir / "scores.csv", delimiter=",")

    val_thr_base = float(np.mean(baseline_scores) + np.std(baseline_scores))
    high_thr = float(np.mean(baseline_scores) + args.high_k * np.std(baseline_scores))
    low_thr = float(np.mean(baseline_scores) + args.low_k * np.std(baseline_scores))

    baseline_metrics = compute_metrics(labels, baseline_scores)
    baseline_recovery = recovery_fp_stats(labels, baseline_scores, val_thr_base, args.recovery_len)

    hyst_scores, hyst_pred = hysteresis_filter(
        baseline_scores,
        high_thr=high_thr,
        low_thr=low_thr,
        enter_count=args.enter_count,
        exit_count=args.exit_count,
        suppress_recovery_score=True,
    )
    hyst_metrics = compute_metrics(labels, hyst_scores)
    hyst_recovery = recovery_fp_stats(labels, hyst_scores, low_thr, args.recovery_len)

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

    reset_labels, reset_scores = run_clean_context_reset(
        model,
        dm,
        device=torch.device(args.device),
        high_thr=high_thr,
        low_thr=low_thr,
        enter_count=args.enter_count,
        exit_count=args.exit_count,
        reset_value="last_clean",
        reset_tail_k=args.reset_tail_k,
        trigger_mode=args.trigger_mode,
        trend_window=args.trend_window,
        trend_delta=args.trend_delta,
    )
    reset_metrics = compute_metrics(reset_labels, reset_scores)
    reset_recovery = recovery_fp_stats(reset_labels, reset_scores, val_thr_base, args.recovery_len)

    memory_labels, memory_scores = run_clean_memory_update(
        model,
        dm,
        device=torch.device(args.device),
        high_thr=high_thr,
        low_thr=low_thr,
        enter_count=args.enter_count,
        exit_count=args.exit_count,
    )
    memory_metrics = compute_metrics(memory_labels, memory_scores)
    memory_recovery = recovery_fp_stats(memory_labels, memory_scores, val_thr_base, args.recovery_len)

    summary = {
        "config": {
            "run_dir": str(args.run_dir),
            "baseline_score_dir": str(args.baseline_score_dir),
            "high_thr": high_thr,
            "low_thr": low_thr,
            "enter_count": args.enter_count,
            "exit_count": args.exit_count,
            "recovery_len": args.recovery_len,
            "reset_tail_k": args.reset_tail_k,
            "trigger_mode": args.trigger_mode,
            "trend_window": args.trend_window,
            "trend_delta": args.trend_delta,
        },
        "baseline": {
            "metrics": baseline_metrics,
            "recovery": baseline_recovery,
        },
        "hysteresis": {
            "metrics": hyst_metrics,
            "recovery": hyst_recovery,
        },
        "clean_context_reset": {
            "metrics": reset_metrics,
            "recovery": reset_recovery,
        },
        "clean_memory_update": {
            "metrics": memory_metrics,
            "recovery": memory_recovery,
        },
    }

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(
        args.output_dir / "scores.npz",
        labels=labels,
        baseline=baseline_scores,
        hysteresis=hyst_scores,
        hysteresis_pred=hyst_pred.astype(np.int32),
        reset=reset_scores,
        memory=memory_scores,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
