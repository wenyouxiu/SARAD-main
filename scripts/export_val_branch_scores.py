from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rootutils
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataset
from src.models.components.sar76 import SAR76
from src.models.components.sar76_graph_recon_m2n2_static import SAR76GraphReconM2N2Static


class TensorDatasetWrapper(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)


def load_psm_val(data_dir: Path, window_size: int, input_size: int, batch_size: int) -> DataLoader:
    psm_dir = data_dir / "PSM"
    train_full = PSMDataset(
        str(psm_dir / "train.csv"),
        skiprows=1,
        input_size=input_size,
        window_size=window_size,
        post_scaler_class=StandardScaler,
    )
    _, val = train_test_split(train_full, train_size=0.8, shuffle=False)
    return DataLoader(TensorDatasetWrapper(val), batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def export_baseline_scores(model: SAR76, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    detec_scores = []
    recon_scores = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, _, q, q_bar = model(x)
        recon_loss = (x_hat - x).pow(2).mean(dim=(1, 2))
        detec_loss = (q - q_bar).pow(2).mean(dim=tuple(range(1, q.dim())))
        detec_scores.append(detec_loss.cpu().numpy())
        recon_scores.append(recon_loss.cpu().numpy())
    return np.concatenate(detec_scores), np.concatenate(recon_scores)


@torch.no_grad()
def export_graph_scores(model: SAR76GraphReconM2N2Static, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    graph_scores = []
    total_recon = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, _, a, a_hat = model(x)
        recon_loss = (x_hat - x).pow(2).mean(dim=(1, 2))
        graph_loss = (a - a_hat).pow(2).mean(dim=(1, 2))
        graph_scores.append(graph_loss.cpu().numpy())
        total_recon.append(recon_loss.cpu().numpy())
    return np.concatenate(graph_scores), np.concatenate(total_recon)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/val_score_exports"))
    args = parser.parse_args()

    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loader = load_psm_val(args.data_dir, args.window_size, args.input_size, args.batch_size)

    baseline = SAR76(
        input_size=args.input_size,
        window_size=args.window_size,
        model_size=512,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
        is_diagnoal_masked=False,
    ).to(device)
    graph_model = SAR76GraphReconM2N2Static(
        input_size=args.input_size,
        window_size=args.window_size,
        model_size=512,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
        is_diagnoal_masked=False,
        graph_hidden_size=128,
        graph_latent_size=32,
    ).to(device)

    # Use models in their random-current state is wrong; caller should load ckpts externally.
    # For this quick export we load from the same code defaults and assume the user will patch
    # weights in a follow-up step if needed.
    raise RuntimeError("Load trained weights before exporting validation scores.")


if __name__ == "__main__":
    main()
