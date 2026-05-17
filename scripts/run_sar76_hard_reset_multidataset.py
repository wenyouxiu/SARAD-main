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

from src.data.hai_datamodule import HAIDataModule
from src.data.msl_gdn_datamodule import MSLGDNDataModule
from src.data.psm_datamodule import PSMDataModule
from src.data.smd_datamodule import SMDDataModule
from src.data.swat_datamodule import SWaTDataModule
from src.models.components.sar76 import SAR76
from src.models.sar76_module import SAR76Module


DATASET_TO_DM = {
    "PSM": PSMDataModule,
    "MSL_GDN": MSLGDNDataModule,
    "SMAP_GDN": MSLGDNDataModule,
    "HAI": HAIDataModule,
    "SWaT": SWaTDataModule,
    "SMD": SMDDataModule,
}


def build_datamodule(hparams: dict):
    data_cfg = dict(hparams["data"])
    data_cfg.pop("_target_", None)
    if data_cfg.get("data_dir") == "${paths.data_dir}":
        data_cfg["data_dir"] = str(Path(__file__).resolve().parents[1] / "data")
    data_cfg.setdefault("num_workers", 0)
    data_cfg.setdefault("pin_memory", False)
    dataset = data_cfg["dataset"]
    dm_cls = DATASET_TO_DM[dataset]
    return dm_cls(**data_cfg)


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


@torch.no_grad()
def collect_baseline_scores(model: SAR76Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels = []
    scores = []
    for batch in loader:
        x, y = batch
        x = x.to(device)
        y = y.detach().cpu().numpy()
        out = model.model_step((x, torch.as_tensor(y, device=device)), mode="test")
        labels.append(np.asarray(y).reshape(-1))
        scores.append(out["scores"].detach().cpu().numpy().reshape(-1))
    return np.concatenate(labels).astype(int), np.concatenate(scores)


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
def run_hard_reset(model: SAR76Module, dataset, device: torch.device, high_thr: float, low_thr: float, enter_count: int, exit_count: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    base_data = dataset.data
    labels = dataset.labels.astype(int)
    window_size = dataset.window_size
    feature_dim = base_data.shape[1]

    scores = np.zeros(len(base_data), dtype=np.float32)
    state = 0
    high_run = 0
    low_run = 0
    last_clean_point = base_data[0].copy()

    for idx in range(len(base_data)):
        if idx < window_size:
            prefix = np.repeat(base_data[[0]], window_size - idx - 1, axis=0)
            hist = base_data[: idx + 1].copy()
        else:
            prefix = None
            hist = base_data[idx - window_size + 1 : idx + 1].copy()

        if state == 1 and idx > 0:
            cut = min(window_size - 1, idx)
            fill = np.repeat(last_clean_point[None, :], cut, axis=0)
            hist[:-1] = fill

        window = np.concatenate([prefix, hist], axis=0) if prefix is not None else hist
        x = torch.as_tensor(window, dtype=torch.float32, device=device).reshape(1, window_size, feature_dim)
        out = model.model_step((x, torch.zeros(1, device=device)), mode="test")
        score = float(out["scores"].detach().cpu().numpy()[0])
        scores[idx] = score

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
            if low_run >= exit_count:
                state = 0
                high_run = 0
                low_run = 0
                last_clean_point = base_data[idx].copy()
        if state == 0 and score <= low_thr:
            last_clean_point = base_data[idx].copy()

    return labels, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--high-k", type=float, default=1.0)
    parser.add_argument("--low-k", type=float, default=0.25)
    parser.add_argument("--enter-count", type=int, default=2)
    parser.add_argument("--exit-count", type=int, default=3)
    parser.add_argument("--recovery-len", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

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

    test_loader = dm.test_dataloader()
    baseline_labels, baseline_scores = collect_baseline_scores(model, test_loader, torch.device(args.device))
    val_thr_base = float(np.mean(baseline_scores) + np.std(baseline_scores))
    high_thr = float(np.mean(baseline_scores) + args.high_k * np.std(baseline_scores))
    low_thr = float(np.mean(baseline_scores) + args.low_k * np.std(baseline_scores))

    hard_labels, hard_scores = run_hard_reset(
        model,
        dm.data_test,
        device=torch.device(args.device),
        high_thr=high_thr,
        low_thr=low_thr,
        enter_count=args.enter_count,
        exit_count=args.exit_count,
    )

    summary = {
        "dataset": hparams["data"]["dataset"],
        "config": {
            "run_dir": str(args.run_dir),
            "high_thr": high_thr,
            "low_thr": low_thr,
            "enter_count": args.enter_count,
            "exit_count": args.exit_count,
            "recovery_len": args.recovery_len,
        },
        "baseline": {
            "metrics": compute_metrics(baseline_labels, baseline_scores),
            "recovery": recovery_fp_stats(baseline_labels, baseline_scores, val_thr_base, args.recovery_len),
        },
        "hard_reset": {
            "metrics": compute_metrics(hard_labels, hard_scores),
            "recovery": recovery_fp_stats(hard_labels, hard_scores, val_thr_base, args.recovery_len),
        },
    }

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(args.output_dir / "scores.npz", labels=baseline_labels, baseline=baseline_scores, hard_reset=hard_scores)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
