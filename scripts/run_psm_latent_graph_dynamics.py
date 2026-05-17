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


@dataclass
class DataBundle:
    train: Dataset
    val: Dataset
    test: Dataset


class GraphAutoEncoder(nn.Module):
    def __init__(self, graph_size: int, hidden_size: int = 128, latent_size: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(graph_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, graph_size),
            nn.ReLU(),
        )

    def encode(self, graph: torch.Tensor) -> torch.Tensor:
        return self.encoder(graph.flatten(1))

    def decode(self, z: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        return self.decoder(z).reshape(shape)

    def forward(self, graph: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(graph)
        graph_hat = self.decode(z, graph.shape)
        return z, graph_hat


class LatentPredictor(nn.Module):
    def __init__(self, latent_size: int, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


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


def extract_graph_pair(builder: SAR76, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        _, s_all, _, _ = builder(x)
        s_last = s_all[:, -1]
        a_prev = s_last[:, 0].mean(dim=1)
        a_next = s_last[:, 1].mean(dim=1)
    return a_prev, a_next


def train_builder_epoch(builder: SAR76, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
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


def freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False


def train_graph_ae_epoch(
    builder: SAR76,
    graph_ae: GraphAutoEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    builder.eval()
    graph_ae.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        _, a_next = extract_graph_pair(builder, x)
        _, a_hat = graph_ae(a_next)
        loss = (a_hat - a_next).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def train_latent_predictor_epoch(
    builder: SAR76,
    graph_ae: GraphAutoEncoder,
    predictor: LatentPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    builder.eval()
    graph_ae.eval()
    predictor.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        a_prev, a_next = extract_graph_pair(builder, x)
        with torch.no_grad():
            z_prev = graph_ae.encode(a_prev)
            z_next = graph_ae.encode(a_next)
        z_next_hat = predictor(z_prev)
        loss = (z_next_hat - z_next).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def collect_scores(
    builder: SAR76,
    graph_ae: GraphAutoEncoder,
    predictor: LatentPredictor | None,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    builder.eval()
    graph_ae.eval()
    if predictor is not None:
        predictor.eval()
    graph_scores = []
    latent_dyn_scores = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        a_prev, a_next = extract_graph_pair(builder, x)
        z_next, a_hat = graph_ae(a_next)
        graph_loss = (a_hat - a_next).pow(2).mean(dim=(1, 2))
        if predictor is None:
            dyn_loss = torch.zeros_like(graph_loss)
        else:
            z_prev = graph_ae.encode(a_prev)
            z_next_hat = predictor(z_prev)
            a_next_hat = graph_ae.decode(z_next_hat, a_next.shape)
            dyn_loss = (a_next_hat - a_next).pow(2).mean(dim=(1, 2))
        graph_scores.append(graph_loss.cpu().numpy())
        latent_dyn_scores.append(dyn_loss.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(graph_scores), np.concatenate(latent_dyn_scores), np.concatenate(labels)


def print_metrics(name: str, labels: np.ndarray, scores: np.ndarray) -> None:
    metrics = calculate_all_metrics(labels, scores)
    print(f"\n{name}")
    print(f"AUC-PR  = {metrics['auc-pr']:.4f}")
    print(f"AUC-ROC = {metrics['auc-roc']:.4f}")
    print(f"Best F1 = {metrics['best_f1']:.4f}")
    print(f"Point Best F1 = {metrics['best_point_f1']:.4f}")


def normalize(scores: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (scores - ref.mean()) / max(ref.std(), 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--test-batch-size", type=int, default=512)
    parser.add_argument("--builder-epochs", type=int, default=3)
    parser.add_argument("--graph-ae-epochs", type=int, default=5)
    parser.add_argument("--predictor-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)

    data = load_psm(args.data_dir, args.window_size, args.input_size)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(data.val, batch_size=args.test_batch_size, shuffle=False, num_workers=0)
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
    print("Pretraining SARAD graph builder...")
    for epoch in range(args.builder_epochs):
        loss = train_builder_epoch(builder, train_loader, builder_optimizer, device)
        print(f"builder_epoch={epoch + 1}/{args.builder_epochs}, recon_loss={loss:.6f}")
    freeze(builder)

    graph_size = args.input_size * args.input_size
    graph_ae = GraphAutoEncoder(graph_size, hidden_size=128, latent_size=32).to(device)
    graph_ae_optimizer = torch.optim.Adam(graph_ae.parameters(), lr=args.lr)
    print("Training graph autoencoder on A_next...")
    for epoch in range(args.graph_ae_epochs):
        loss = train_graph_ae_epoch(builder, graph_ae, train_loader, graph_ae_optimizer, device)
        print(f"graph_ae_epoch={epoch + 1}/{args.graph_ae_epochs}, loss={loss:.6f}")

    predictor = LatentPredictor(latent_size=32, hidden_size=64).to(device)
    predictor_optimizer = torch.optim.Adam(predictor.parameters(), lr=args.lr)
    print("Training latent dynamics predictor z_prev -> z_next...")
    for epoch in range(args.predictor_epochs):
        loss = train_latent_predictor_epoch(builder, graph_ae, predictor, train_loader, predictor_optimizer, device)
        print(f"predictor_epoch={epoch + 1}/{args.predictor_epochs}, loss={loss:.6f}")

    val_graph, val_dyn, _ = collect_scores(builder, graph_ae, predictor, val_loader, device)
    test_graph, test_dyn, labels = collect_scores(builder, graph_ae, predictor, test_loader, device)

    total_scores = normalize(test_graph, val_graph) + normalize(test_dyn, val_dyn)

    print_metrics("Graph recon only", labels, test_graph)
    print_metrics("Latent dynamics only", labels, test_dyn)
    print_metrics("Latent graph dynamics total", labels, total_scores)


if __name__ == "__main__":
    main()
