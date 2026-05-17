from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
import rootutils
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
    if net_target == "src.models.components.sar76_bg_value_gate.SAR76BGValueGate":
        from src.models.components.sar76_bg_value_gate import SAR76BGValueGate

        net = SAR76BGValueGate(**net_cfg)
    elif net_target == "src.models.components.sar76.SAR76":
        from src.models.components.sar76 import SAR76

        net = SAR76(**net_cfg)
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


def collect_normal_windows(datamodule, max_samples: int) -> torch.Tensor:
    loader = datamodule.test_dataloader()
    windows = []
    with torch.no_grad():
        for x, y in loader:
            mask = y == 0
            if mask.any():
                windows.append(x[mask])
            count = sum(batch.size(0) for batch in windows)
            if count >= max_samples:
                break
    if not windows:
        raise RuntimeError("No normal windows found in test set.")
    return torch.cat(windows, dim=0)[:max_samples].float()


def make_channel_subset(num_channels: int, ratio: float = 0.2) -> torch.Tensor:
    subset_size = max(2, int(num_channels * ratio))
    return torch.arange(subset_size)


def structural_permute(x: torch.Tensor, channels: torch.Tensor, start: int, end: int) -> torch.Tensor:
    out = x.clone()
    permuted = out[:, start:end, channels].roll(shifts=1, dims=-1)
    out[:, start:end, channels] = permuted
    return out


def add_value_drift(x: torch.Tensor, channels: torch.Tensor, start: int, amplitude: float = 2.0) -> torch.Tensor:
    out = x.clone()
    steps = out.size(1) - start
    ramp = torch.linspace(0.0, amplitude, steps, device=out.device, dtype=out.dtype)
    signs = torch.where(
        torch.arange(channels.numel(), device=out.device) % 2 == 0,
        torch.tensor(1.0, device=out.device, dtype=out.dtype),
        torch.tensor(-1.0, device=out.device, dtype=out.dtype),
    )
    drift = ramp[:, None] * signs[None, :]
    out[:, start:, channels] = out[:, start:, channels] + drift.unsqueeze(0)
    return out


def add_value_spike(x: torch.Tensor, channels: torch.Tensor, start: int, amplitude: float = 3.0) -> torch.Tensor:
    out = x.clone()
    spike_idx = start + max(1, (out.size(1) - start) // 3)
    out[:, spike_idx, channels] = out[:, spike_idx, channels] + amplitude
    return out


def add_value_trend_flip(x: torch.Tensor, channels: torch.Tensor, start: int, scale: float = 1.5) -> torch.Tensor:
    out = x.clone()
    tail = out[:, start:, channels]
    centered = tail - tail.mean(dim=1, keepdim=True)
    out[:, start:, channels] = tail.mean(dim=1, keepdim=True) - scale * centered
    return out


def add_value_oscillation(
    x: torch.Tensor,
    channels: torch.Tensor,
    start: int,
    amplitude: float = 2.0,
    cycles: float = 2.0,
) -> torch.Tensor:
    out = x.clone()
    steps = out.size(1) - start
    phase = torch.linspace(0.0, 2.0 * torch.pi * cycles, steps, device=out.device, dtype=out.dtype)
    wave = amplitude * torch.sin(phase)
    signs = torch.where(
        torch.arange(channels.numel(), device=out.device) % 2 == 0,
        torch.tensor(1.0, device=out.device, dtype=out.dtype),
        torch.tensor(-1.0, device=out.device, dtype=out.dtype),
    )
    out[:, start:, channels] = out[:, start:, channels] + wave[:, None] * signs[None, :]
    return out


def extract_branch_scores(model: SAR76Module, x: torch.Tensor) -> dict[str, np.ndarray]:
    batch = (x, torch.zeros(x.size(0), dtype=torch.float32))
    output = model.model_step(batch, mode="test")
    return {
        "transition": output["detec_scores"].detach().cpu().numpy(),
        "state": output["bg_recon_scores"].detach().cpu().numpy(),
        "value": output["value_recon_scores"].detach().cpu().numpy(),
    }


def summarize_effects(clean: dict[str, np.ndarray], perturbed: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for perturb_name, pert_scores in perturbed.items():
        branch_summary: dict[str, float] = {}
        for branch_name, clean_scores in clean.items():
            delta = pert_scores[branch_name] - clean_scores
            clean_std = max(float(clean_scores.std()), 1e-8)
            branch_summary[branch_name] = float(delta.mean() / clean_std)
        summary[perturb_name] = branch_summary
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-samples", type=int, default=256)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = run_dir / ".hydra" / "config.yaml"
    ckpt_path = run_dir / "checkpoints" / "last.ckpt"
    hparams = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    datamodule = build_datamodule(hparams)
    datamodule.setup("test")
    clean_x = collect_normal_windows(datamodule, args.max_samples)

    model = build_model(hparams)
    add_safe_globals([partial])
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    num_channels = clean_x.size(-1)
    window_size = clean_x.size(1)
    half = window_size // 2
    channels = make_channel_subset(num_channels)

    perturbations = {
        "transition_like": structural_permute(clean_x, channels, half, window_size),
        "state_like": structural_permute(clean_x, channels, 0, window_size),
        "value_drift": add_value_drift(clean_x, channels, half, amplitude=2.0),
        "value_spike": add_value_spike(clean_x, channels, half, amplitude=3.0),
        "value_trend_flip": add_value_trend_flip(clean_x, channels, half, scale=1.5),
        "value_oscillation": add_value_oscillation(clean_x, channels, half, amplitude=2.0, cycles=2.0),
    }

    clean_scores = extract_branch_scores(model, clean_x)
    pert_scores = {name: extract_branch_scores(model, x) for name, x in perturbations.items()}
    effects = summarize_effects(clean_scores, pert_scores)

    dominant = {
        name: max(branches.items(), key=lambda kv: kv[1])[0]
        for name, branches in effects.items()
    }

    result = {
        "dataset": hparams["data"]["dataset"],
        "run_dir": str(run_dir),
        "max_samples": args.max_samples,
        "channel_subset_size": int(channels.numel()),
        "effects_z": effects,
        "dominant_branch": dominant,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
