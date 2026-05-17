from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
import rootutils
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from torch.serialization import add_safe_globals

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.msl_gdn_datamodule import MSLGDNDataModule
from src.data.psm_datamodule import PSMDataModule
from src.models.sar76_module import SAR76Module


DATASET_TO_DM = {
    "PSM": PSMDataModule,
    "MSL_GDN": MSLGDNDataModule,
    "SMAP_GDN": MSLGDNDataModule,
}


def build_datamodule(hparams: dict):
    data_cfg = hparams["data"]
    dm_cls = DATASET_TO_DM[data_cfg["dataset"]]
    kwargs = {k: v for k, v in dict(data_cfg).items() if not str(k).startswith("_")}
    if kwargs.get("data_dir") == "${paths.data_dir}":
        kwargs["data_dir"] = str(Path(__file__).resolve().parents[1] / "data")
    kwargs["num_workers"] = 0
    kwargs["pin_memory"] = False
    return dm_cls(**kwargs)


def build_model(hparams: dict) -> SAR76Module:
    model_cfg = dict(hparams["model"])
    net_cfg = dict(model_cfg.pop("net"))
    data_cfg = dict(hparams["data"])

    if net_cfg.get("input_size") == "${data.input_size}":
        net_cfg["input_size"] = data_cfg["input_size"]
    if net_cfg.get("window_size") == "${data.window_size}":
        net_cfg["window_size"] = data_cfg["window_size"]

    net_target = net_cfg.pop("_target_")
    if net_target == "src.models.components.sar76.SAR76":
        from src.models.components.sar76 import SAR76

        net = SAR76(**net_cfg)
    elif net_target == "src.models.components.sar76_bg.SAR76BG":
        from src.models.components.sar76_bg import SAR76BG

        net = SAR76BG(**net_cfg)
    elif net_target == "src.models.components.sar76_bg_value.SAR76BGValue":
        from src.models.components.sar76_bg_value import SAR76BGValue

        net = SAR76BGValue(**net_cfg)
    elif net_target == "src.models.components.sar76_bg_value_gate.SAR76BGValueGate":
        from src.models.components.sar76_bg_value_gate import SAR76BGValueGate

        net = SAR76BGValueGate(**net_cfg)
    else:
        raise ValueError(f"Unsupported net target: {net_target}")

    model_cfg.pop("_target_", None)
    model_cfg.pop("optimizer")
    model_cfg.pop("scheduler")
    return SAR76Module(
        net=net,
        optimizer=torch.optim.Adam,
        scheduler=torch.optim.lr_scheduler.StepLR,
        **model_cfg,
    )


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_pr = auc(recall, precision)
    auc_roc = roc_auc_score(labels, scores)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    best_idx = int(np.nanargmax(f1))
    best_threshold = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) else 0.0
    return {
        "auc_pr": float(auc_pr),
        "auc_roc": float(auc_roc),
        "best_f1": float(f1[best_idx]),
        "best_threshold": best_threshold,
        "best_precision": float(precision[best_idx]),
        "best_recall": float(recall[best_idx]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=False)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = run_dir / ".hydra" / "config.yaml"
    ckpt_path = run_dir / "checkpoints" / "last.ckpt"

    hparams = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    datamodule = build_datamodule(hparams)
    datamodule.setup("test")
    loader = datamodule.test_dataloader()

    model = build_model(hparams)
    add_safe_globals([partial])
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    all_labels = []
    all_scores = []
    with torch.no_grad():
        for batch in loader:
            output = model.model_step(batch, mode="test")
            all_labels.append(output["y"].detach().cpu().numpy())
            all_scores.append(output["scores"].detach().cpu().numpy())

    labels = np.concatenate(all_labels).astype(int)
    scores = np.concatenate(all_scores)
    result = {
        "dataset": hparams["data"]["dataset"],
        "run_dir": str(run_dir),
        "metrics": compute_metrics(labels, scores),
    }

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
