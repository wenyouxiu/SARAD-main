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
from src.models.components.sar76 import SAR76
from src.utils.vus import calculate_all_metrics


class TensorDatasetWrapper(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)


class GraphPredictor(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int = 256, latent_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
            nn.ReLU(),
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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


def patch_state_delta(x: torch.Tensor) -> torch.Tensor:
    """Low-order numeric state change between two patches."""
    _, length, _ = x.shape
    mid = length // 2
    x_prev = x[:, :mid]
    x_next = x[:, mid:]
    mean_delta = x_next.mean(dim=1) - x_prev.mean(dim=1)
    std_delta = x_next.std(dim=1, unbiased=False) - x_prev.std(dim=1, unbiased=False)
    last_delta = x_next[:, -1] - x_prev[:, -1]
    return torch.cat([mean_delta, std_delta, last_delta], dim=-1)


def freeze(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def extract_graph_pair(builder: SAR76, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return head-averaged previous/next patch attention graphs."""
    _, s_all, _, _ = builder(x)
    s_last = s_all[:, -1].detach()
    a_prev = s_last[:, 0].mean(dim=1)
    a_next = s_last[:, 1].mean(dim=1)
    return a_prev, a_next


def pretrain_builder(
    builder: SAR76,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    builder.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, _, _, _ = builder(x)
        loss = (x_hat - x).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def train_predictor_epoch(
    builder: SAR76,
    predictor: GraphPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    conditioned: bool,
) -> float:
    builder.eval()
    predictor.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        with torch.no_grad():
            a_prev, a_next = extract_graph_pair(builder, x)
            inputs = [a_prev.flatten(1)]
            if conditioned:
                inputs.append(patch_state_delta(x))
            pred_input = torch.cat(inputs, dim=-1)
            target = a_next.flatten(1)
        pred = predictor(pred_input)
        loss = (pred - target).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def collect_scores(
    builder: SAR76,
    predictor: GraphPredictor | None,
    loader: DataLoader,
    device: torch.device,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    builder.eval()
    if predictor is not None:
        predictor.eval()
    scores = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        a_prev, a_next = extract_graph_pair(builder, x)
        if mode == "raw_diff":
            pred = a_prev
        elif mode == "graph_pred":
            assert predictor is not None
            pred = predictor(a_prev.flatten(1)).reshape_as(a_next)
        elif mode == "state_cond":
            assert predictor is not None
            pred_input = torch.cat([a_prev.flatten(1), patch_state_delta(x)], dim=-1)
            pred = predictor(pred_input).reshape_as(a_next)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        loss = (pred - a_next).pow(2).mean(dim=(1, 2))
        scores.append(loss.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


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
    parser.add_argument("--test-batch-size", type=int, default=512)
    parser.add_argument("--builder-epochs", type=int, default=3)
    parser.add_argument("--predictor-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--pred-lr", type=float, default=7e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)

    data = load_psm(args.data_dir, args.window_size, args.input_size)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(data.test, batch_size=args.test_batch_size, shuffle=False, num_workers=0)

    builder = SAR76(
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
    builder_optimizer = torch.optim.Adam(builder.parameters(), lr=args.lr)
    print("Pretraining SARAD graph builder with numeric reconstruction...")
    for epoch in range(args.builder_epochs):
        loss = pretrain_builder(builder, train_loader, builder_optimizer, device)
        print(f"builder_epoch={epoch + 1}/{args.builder_epochs}, recon_loss={loss:.6f}")
    freeze(builder)

    graph_size = args.input_size * args.input_size
    dx_size = 3 * args.input_size
    graph_predictor = GraphPredictor(graph_size, graph_size).to(device)
    state_predictor = GraphPredictor(graph_size + dx_size, graph_size).to(device)
    graph_optimizer = torch.optim.Adam(graph_predictor.parameters(), lr=args.pred_lr)
    state_optimizer = torch.optim.Adam(state_predictor.parameters(), lr=args.pred_lr)

    print("Training graph-only predictor: A_prev -> A_next...")
    for epoch in range(args.predictor_epochs):
        loss = train_predictor_epoch(builder, graph_predictor, train_loader, graph_optimizer, device, conditioned=False)
        print(f"graph_pred_epoch={epoch + 1}/{args.predictor_epochs}, loss={loss:.6f}")

    print("Training state-conditioned predictor: A_prev + DeltaX -> A_next...")
    for epoch in range(args.predictor_epochs):
        loss = train_predictor_epoch(builder, state_predictor, train_loader, state_optimizer, device, conditioned=True)
        print(f"state_cond_epoch={epoch + 1}/{args.predictor_epochs}, loss={loss:.6f}")

    raw_scores, labels = collect_scores(builder, None, test_loader, device, "raw_diff")
    graph_scores, _ = collect_scores(builder, graph_predictor, test_loader, device, "graph_pred")
    state_scores, _ = collect_scores(builder, state_predictor, test_loader, device, "state_cond")

    print_metrics("Raw structural difference: MSE(A_prev, A_next)", labels, raw_scores)
    print_metrics("Graph evolution prediction: F(A_prev) -> A_next", labels, graph_scores)
    print_metrics("State-conditioned graph evolution: F(A_prev, DeltaX) -> A_next", labels, state_scores)


if __name__ == "__main__":
    main()
