from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rootutils
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataset
from src.models.components.sar76_graph_recon_m2n2_static import SAR76GraphReconM2N2Static
from src.utils.vus import calculate_all_metrics


class TensorDatasetWrapper(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)


@dataclass
class DataBundle:
    train: Dataset
    val: Dataset
    test: Dataset


def load_psm(data_dir: Path, window_size: int, input_size: int) -> DataBundle:
    psm_dir = data_dir / "PSM"
    train_full = PSMDataset(
        str(psm_dir / "train.csv"),
        skiprows=1,
        input_size=input_size,
        window_size=window_size,
        post_scaler_class=StandardScaler,
    )
    test = PSMDataset(
        str(psm_dir / "test.csv"),
        skiprows=1,
        input_size=input_size,
        window_size=window_size,
        post_scaler=train_full.post_scaler,
        post_scaler_class=StandardScaler,
        label_path=str(psm_dir / "test_label.csv"),
    )
    train, val = train_test_split(train_full, train_size=0.8, shuffle=False)
    return DataBundle(TensorDatasetWrapper(train), TensorDatasetWrapper(val), TensorDatasetWrapper(test))


def graph_losses(model: SAR76GraphReconM2N2Static, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_hat, _, graph, graph_hat = model(x)
    recon_losses = (x_hat - x).pow(2).mean(dim=(1, 2))
    graph_losses_ = (graph_hat - graph).pow(2).mean(dim=(1, 2))
    return recon_losses, graph_losses_, graph


def train_epoch(
    model: SAR76GraphReconM2N2Static,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    graph_weight: float,
) -> float:
    model.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, _, graph, graph_hat = model(x)
        recon_loss = (x_hat - x).pow(2).mean()
        graph_loss = (graph_hat - graph).pow(2).mean()
        loss = recon_loss + graph_weight * graph_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def collect_static_scores(
    model: SAR76GraphReconM2N2Static,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    recon_scores = []
    graph_scores = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        recon_loss, graph_loss, _ = graph_losses(model, x)
        recon_scores.append(recon_loss.cpu().numpy())
        graph_scores.append(graph_loss.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(recon_scores), np.concatenate(graph_scores), np.concatenate(labels)


def normalize(value: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (value - ref.mean()) / max(ref.std(), 1e-6)


def freeze_graph_builder(model: SAR76GraphReconM2N2Static) -> None:
    for module in [model.patching, model.embedding, model.encoders, model.decoder, model.unpatching]:
        for param in module.parameters():
            param.requires_grad = False


def selective_tta_scores(
    model: SAR76GraphReconM2N2Static,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    lr: float,
    max_updates: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute graph scores before update, then adapt Graph AE on low-error graphs."""
    freeze_graph_builder(model)
    model.train()
    optimizer = torch.optim.Adam((p for p in model.detector.parameters() if p.requires_grad), lr=lr)
    criterion = nn.MSELoss()
    recon_scores = []
    graph_scores = []
    labels = []
    selected_total = 0
    seen_total = 0
    for x, y in loader:
        x = x.to(device)
        with torch.no_grad():
            recon_loss, graph_loss, graph = graph_losses(model, x)
        recon_scores.append(recon_loss.cpu().numpy())
        graph_scores.append(graph_loss.cpu().numpy())
        labels.append(y.numpy())

        selected = graph_loss < threshold
        selected_total += int(selected.sum().item())
        seen_total += int(selected.numel())
        if selected.any():
            graph_target = graph[selected].detach()
            for _ in range(max_updates):
                graph_hat = model.detector(graph_target.flatten(1)).reshape_as(graph_target)
                loss = criterion(graph_hat, graph_target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    return (
        np.concatenate(recon_scores),
        np.concatenate(graph_scores),
        np.concatenate(labels),
        selected_total,
        seen_total,
    )


def print_metrics(name: str, labels: np.ndarray, scores: np.ndarray) -> None:
    metrics = calculate_all_metrics(labels, scores)
    print(f"\n{name}")
    print(f"AUC-PR  = {metrics['auc-pr']:.4f}")
    print(f"AUC-ROC = {metrics['auc-roc']:.4f}")
    print(f"Best F1 = {metrics['best_f1']:.4f}")
    print(f"Point Best F1 = {metrics['best_point_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--test-batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--tta-lr", type=float, default=1e-5)
    parser.add_argument("--tta-updates", type=int, default=1)
    parser.add_argument("--graph-weight", type=float, default=100.0)
    parser.add_argument("--threshold", choices=["mean_std", "p70", "p80", "p90"], default="mean_std")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)

    data = load_psm(args.data_dir, args.window_size, args.input_size)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(data.val, batch_size=args.test_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(data.test, batch_size=args.test_batch_size, shuffle=False, num_workers=0)

    model = SAR76GraphReconM2N2Static(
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
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("Training SARAD graph builder + Graph AE on normal PSM windows...")
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, device, args.graph_weight)
        print(f"epoch={epoch + 1}/{args.epochs}, train_loss={loss:.6f}")

    val_recon, val_graph, _ = collect_static_scores(model, val_loader, device)
    if args.threshold == "mean_std":
        threshold = float(val_graph.mean() + val_graph.std())
    elif args.threshold == "p70":
        threshold = float(np.percentile(val_graph, 70))
    elif args.threshold == "p80":
        threshold = float(np.percentile(val_graph, 80))
    else:
        threshold = float(np.percentile(val_graph, 90))
    print(
        f"Val graph mean={val_graph.mean():.6f}, std={val_graph.std():.6f}, "
        f"threshold({args.threshold})={threshold:.6f}"
    )

    static_recon, static_graph, labels = collect_static_scores(model, test_loader, device)
    static_total = normalize(static_recon, val_recon) + normalize(static_graph, val_graph)
    print_metrics("Static total", labels, static_total)
    print_metrics("Static graph-only", labels, static_graph)
    print_metrics("Static recon-only", labels, static_recon)

    tta_model = SAR76GraphReconM2N2Static(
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
    tta_model.load_state_dict(model.state_dict())
    tta_recon, tta_graph, tta_labels, selected, seen = selective_tta_scores(
        tta_model,
        test_loader,
        device,
        threshold=threshold,
        lr=args.tta_lr,
        max_updates=args.tta_updates,
    )
    tta_total = normalize(tta_recon, val_recon) + normalize(tta_graph, val_graph)
    print_metrics("Selective TTA total", tta_labels, tta_total)
    print_metrics("Selective TTA graph-only", tta_labels, tta_graph)
    print(f"TTA selected {selected}/{seen} windows ({selected / max(seen, 1):.2%})")


if __name__ == "__main__":
    main()
