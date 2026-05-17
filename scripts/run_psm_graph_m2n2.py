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
from torch.utils.data import DataLoader, Dataset, Subset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataset
from src.utils.vus import calculate_all_metrics


class GraphWindowDataset(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)


class GraphAE(nn.Module):
    def __init__(self, graph_size: int, hidden_size: int = 128, latent_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(graph_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
            nn.ReLU(),
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, graph_size),
        )

    def forward(self, graph: torch.Tensor) -> torch.Tensor:
        return self.net(graph.flatten(1)).reshape_as(graph)


def detrend_window(x: torch.Tensor) -> torch.Tensor:
    """Remove each variable's local linear trend inside a window."""
    length = x.size(1)
    if length <= 1:
        return x - x.mean(dim=1, keepdim=True)
    alpha = torch.linspace(0.0, 1.0, length, device=x.device, dtype=x.dtype).view(1, length, 1)
    baseline = x[:, :1, :] * (1.0 - alpha) + x[:, -1:, :] * alpha
    return x - baseline


def build_corr_graph(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Build absolute Pearson correlation graphs from windows.

    Args:
        x: [B, L, C]
    Returns:
        graph: [B, C, C]
    """
    x = detrend_window(x)
    x = x - x.mean(dim=1, keepdim=True)
    x = x / x.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    graph = torch.einsum("blc,bld->bcd", x, x) / x.size(1)
    graph = graph.abs().clamp(0.0, 1.0)
    eye = torch.eye(graph.size(-1), device=graph.device, dtype=graph.dtype).unsqueeze(0)
    graph = graph * (1.0 - eye)
    return graph


@torch.no_grad()
def collect_scores(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        graph = build_corr_graph(x)
        graph_hat = model(graph)
        loss = (graph - graph_hat).pow(2).mean(dim=(1, 2))
        scores.append(loss.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    losses = []
    criterion = nn.MSELoss()
    for x, _ in loader:
        x = x.to(device)
        graph = build_corr_graph(x)
        graph_hat = model(graph)
        loss = criterion(graph_hat, graph)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def selective_tta_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    lr: float,
    max_updates: int = 1,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Sequential-ish selective TTA.

    Scores are computed before adaptation. Then low-error samples in the current
    batch are used for one or more unsupervised AE update steps.
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scores = []
    labels = []
    selected_total = 0
    seen_total = 0
    criterion = nn.MSELoss()
    for x, y in loader:
        x = x.to(device)
        graph = build_corr_graph(x)
        with torch.no_grad():
            graph_hat = model(graph)
            loss_vec = (graph - graph_hat).pow(2).mean(dim=(1, 2))
        scores.append(loss_vec.detach().cpu().numpy())
        labels.append(y.numpy())
        selected = loss_vec < threshold
        selected_total += int(selected.sum().item())
        seen_total += int(selected.numel())
        if selected.any():
            selected_graph = graph[selected].detach()
            for _ in range(max_updates):
                pred = model(selected_graph)
                loss = criterion(pred, selected_graph)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    return np.concatenate(scores), np.concatenate(labels), selected_total, seen_total


def print_metrics(name: str, labels: np.ndarray, scores: np.ndarray) -> None:
    metrics = calculate_all_metrics(labels, scores)
    print(f"\n{name}")
    print(f"AUC-PR  = {metrics['auc-pr']:.4f}")
    print(f"AUC-ROC = {metrics['auc-roc']:.4f}")
    print(f"Best F1 = {metrics['best_f1']:.4f}")
    print(f"Point Best F1 = {metrics['best_point_f1']:.4f}")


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
    return DataBundle(GraphWindowDataset(train), GraphWindowDataset(val), GraphWindowDataset(test))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--test-batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--tta-lr", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--latent-size", type=int, default=32)
    parser.add_argument("--threshold", choices=["mean_std", "p80", "p90"], default="mean_std")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)

    data = load_psm(args.data_dir, args.window_size, args.input_size)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(data.val, batch_size=args.test_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(data.test, batch_size=args.test_batch_size, shuffle=False, num_workers=0)

    graph_size = args.input_size * args.input_size
    model = GraphAE(graph_size, args.hidden_size, args.latent_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("Training Graph AE on normal PSM correlation graphs...")
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        print(f"epoch={epoch + 1}/{args.epochs}, train_loss={loss:.6f}")

    val_scores, _ = collect_scores(model, val_loader, device)
    if args.threshold == "mean_std":
        threshold = float(val_scores.mean() + val_scores.std())
    elif args.threshold == "p80":
        threshold = float(np.percentile(val_scores, 80))
    else:
        threshold = float(np.percentile(val_scores, 90))
    print(
        f"Validation score mean={val_scores.mean():.6f}, std={val_scores.std():.6f}, "
        f"threshold({args.threshold})={threshold:.6f}"
    )

    static_scores, labels = collect_scores(model, test_loader, device)
    print_metrics("Static Graph AE", labels, static_scores)

    # Start TTA from the same trained weights.
    tta_model = GraphAE(graph_size, args.hidden_size, args.latent_size).to(device)
    tta_model.load_state_dict(model.state_dict())
    tta_scores, tta_labels, selected, seen = selective_tta_scores(
        tta_model,
        test_loader,
        device,
        threshold=threshold,
        lr=args.tta_lr,
        max_updates=1,
    )
    print_metrics("Selective TTA Graph AE", tta_labels, tta_scores)
    print(f"TTA selected {selected}/{seen} windows ({selected / max(seen, 1):.2%})")


if __name__ == "__main__":
    main()
