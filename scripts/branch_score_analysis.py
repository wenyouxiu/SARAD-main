from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.serialization import add_safe_globals
from functools import partial

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.msl_gdn_datamodule import MSLGDNDataModule
from src.data.psm_datamodule import PSMDataModule
from src.models.sar76_module import SAR76Module


DATASET_TO_DM = {
    "PSM": PSMDataModule,
    "MSL_GDN": MSLGDNDataModule,
    "SMAP_GDN": MSLGDNDataModule,
}


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def build_datamodule(hparams: dict):
    data_cfg = hparams["data"]
    dm_cls = DATASET_TO_DM[data_cfg["dataset"]]
    kwargs = {k: v for k, v in dict(data_cfg).items() if not str(k).startswith("_")}
    if kwargs.get("data_dir") == "${paths.data_dir}":
        kwargs["data_dir"] = str(Path(__file__).resolve().parents[1] / "data")
    kwargs.setdefault("num_workers", 0)
    kwargs.setdefault("pin_memory", False)
    return dm_cls(**kwargs)


def build_model(hparams: dict) -> SAR76Module:
    model_cfg = dict(hparams["model"])
    net_cfg = dict(model_cfg.pop("net"))
    data_cfg = dict(hparams["data"])
    optimizer_cfg = model_cfg.pop("optimizer")
    scheduler_cfg = model_cfg.pop("scheduler")

    if net_cfg.get("input_size") == "${data.input_size}":
        net_cfg["input_size"] = data_cfg["input_size"]
    if net_cfg.get("window_size") == "${data.window_size}":
        net_cfg["window_size"] = data_cfg["window_size"]

    net_target = net_cfg.pop("_target_")
    if net_target == "src.models.components.sar76.SAR76":
        from src.models.components.sar76 import SAR76

        net = SAR76(**net_cfg)
    elif net_target == "src.models.components.sar76_bg_value_gate.SAR76BGValueGate":
        from src.models.components.sar76_bg_value_gate import SAR76BGValueGate

        net = SAR76BGValueGate(**net_cfg)
    else:
        raise ValueError(f"Unsupported net target: {net_target}")

    optimizer = torch.optim.Adam
    scheduler = torch.optim.lr_scheduler.StepLR
    model_cfg.pop("_target_", None)
    return SAR76Module(
        net=net,
        optimizer=optimizer,
        scheduler=scheduler,
        **model_cfg,
    )


def summarize_scores(labels: np.ndarray, score_dict: dict[str, np.ndarray]) -> dict:
    labels = labels.astype(int)
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    summary: dict[str, dict] = {}
    for name, scores in score_dict.items():
        scores = np.asarray(scores, dtype=float)
        summary[name] = {
            "all_mean": float(scores.mean()),
            "all_std": float(scores.std()),
            "normal_mean": float(scores[normal_mask].mean()) if normal_mask.any() else None,
            "normal_std": float(scores[normal_mask].std()) if normal_mask.any() else None,
            "anomaly_mean": float(scores[anomaly_mask].mean()) if anomaly_mask.any() else None,
            "anomaly_std": float(scores[anomaly_mask].std()) if anomaly_mask.any() else None,
            "anomaly_normal_ratio": float(
                scores[anomaly_mask].mean() / max(scores[normal_mask].mean(), 1e-8)
            )
            if normal_mask.any() and anomaly_mask.any()
            else None,
        }
    return summary


def compute_topk_driver(labels: np.ndarray, score_dict: dict[str, np.ndarray], topk_ratio: float = 0.01) -> dict:
    final_scores = score_dict["final"]
    k = max(1, int(len(final_scores) * topk_ratio))
    top_idx = np.argsort(final_scores)[-k:]
    branch_names = [name for name in ["transition", "state", "value"] if name in score_dict]
    driver_counts = {name: 0 for name in branch_names}
    anomaly_hits = int(labels[top_idx].sum())
    for idx in top_idx:
        winner = max(branch_names, key=lambda name: score_dict[name][idx])
        driver_counts[winner] += 1
    return {
        "topk_ratio": topk_ratio,
        "topk_size": k,
        "topk_anomaly_count": anomaly_hits,
        "topk_anomaly_rate": float(anomaly_hits / k),
        "driver_counts": driver_counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="Training run directory containing hparams.yaml and checkpoint")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hparams_path = run_dir / "csv" / "version_0" / "hparams.yaml"
    ckpt_path = run_dir / "checkpoints" / "last.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    config_path = run_dir / ".hydra" / "config.yaml"
    hparams = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else yaml.safe_load(hparams_path.read_text(encoding="utf-8"))
    datamodule = build_datamodule(hparams)
    datamodule.setup("test")
    loader = datamodule.test_dataloader()

    model = build_model(hparams)
    add_safe_globals([partial])
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    all_labels = []
    all_final = []
    all_recon = []
    all_transition = []
    all_state = []
    all_value = []

    with torch.no_grad():
        for batch in loader:
            output = model.model_step(batch, mode="test")
            all_labels.append(_to_numpy(output["y"]))
            all_final.append(_to_numpy(output["scores"]))
            all_recon.append(_to_numpy(output["recon_scores"]))
            all_transition.append(_to_numpy(output["detec_scores"]))
            all_state.append(_to_numpy(output["bg_recon_scores"]))
            all_value.append(_to_numpy(output["value_recon_scores"]))

    labels = np.concatenate(all_labels).astype(int)
    score_dict = {
        "final": np.concatenate(all_final),
        "recon": np.concatenate(all_recon),
        "transition": np.concatenate(all_transition),
        "state": np.concatenate(all_state),
        "value": np.concatenate(all_value),
    }

    np.savez(
        output_dir / "branch_scores.npz",
        labels=labels,
        **score_dict,
    )

    summary = {
        "dataset": hparams["data"]["dataset"],
        "run_dir": str(run_dir),
        "score_summary": summarize_scores(labels, score_dict),
        "top1pct_driver": compute_topk_driver(labels, score_dict, topk_ratio=0.01),
        "top5pct_driver": compute_topk_driver(labels, score_dict, topk_ratio=0.05),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
