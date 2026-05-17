from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rootutils
import torch
from sklearn.covariance import EmpiricalCovariance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataset
from src.models.components.sar76 import SAR76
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


def train_epoch_baseline(model: SAR76, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, _, q, q_bar = model(x)
        recon_loss = (x_hat - x).pow(2).mean()
        detec_loss = (q - q_bar).pow(2).mean()
        loss = recon_loss + 100.0 * detec_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def train_epoch_graph(model: SAR76GraphReconM2N2Static, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    losses = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, _, a, a_hat = model(x)
        recon_loss = (x_hat - x).pow(2).mean()
        graph_loss = (a - a_hat).pow(2).mean()
        loss = recon_loss + 100.0 * graph_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def collect_baseline_scores(model: SAR76, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    recon_scores = []
    detec_scores = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        x_hat, _, q, q_bar = model(x)
        recon = (x_hat - x).pow(2).mean(dim=(1, 2))
        detec = (q - q_bar).pow(2).mean(dim=tuple(range(1, q.dim())))
        recon_scores.append(recon.cpu().numpy())
        detec_scores.append(detec.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(recon_scores), np.concatenate(detec_scores), np.concatenate(labels)


@torch.no_grad()
def collect_graph_scores(model: SAR76GraphReconM2N2Static, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    recon_scores = []
    graph_scores = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        x_hat, _, a, a_hat = model(x)
        recon = (x_hat - x).pow(2).mean(dim=(1, 2))
        graph = (a - a_hat).pow(2).mean(dim=(1, 2))
        recon_scores.append(recon.cpu().numpy())
        graph_scores.append(graph.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(recon_scores), np.concatenate(graph_scores), np.concatenate(labels)


def zscore(test_scores: np.ndarray, val_scores: np.ndarray) -> np.ndarray:
    return (test_scores - val_scores.mean()) / max(val_scores.std(), 1e-6)


def print_metrics(name: str, labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = calculate_all_metrics(labels, scores)
    print(f"\n{name}")
    print(f"AUC-PR  = {metrics['auc-pr']:.4f}")
    print(f"AUC-ROC = {metrics['auc-roc']:.4f}")
    print(f"Best F1 = {metrics['best_f1']:.4f}")
    print(f"Point Best F1 = {metrics['best_point_f1']:.4f}")
    return metrics


def fit_joint_model(val_trans: np.ndarray, val_graph: np.ndarray) -> EmpiricalCovariance:
    x = np.stack([val_trans, val_graph], axis=1)
    return EmpiricalCovariance().fit(x)


def mahalanobis_scores(cov: EmpiricalCovariance, trans: np.ndarray, graph: np.ndarray) -> np.ndarray:
    x = np.stack([trans, graph], axis=1)
    return cov.mahalanobis(x)


def gated_transition_scores(
    z_trans: np.ndarray,
    z_graph: np.ndarray,
    eta: float = 0.2,
    k: float = 1.0,
    c: float = 0.0,
) -> np.ndarray:
    gate = eta + (1.0 - eta) / (1.0 + np.exp(-k * (z_graph - c)))
    return gate * z_trans


def graph_informed_transition_sum(
    z_trans: np.ndarray,
    z_graph: np.ndarray,
    eta: float = 0.2,
    k: float = 1.0,
    c: float = 0.0,
) -> np.ndarray:
    gate = eta + (1.0 - eta) / (1.0 + np.exp(-k * (z_graph - c)))
    return z_graph + gate * np.maximum(z_trans, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--test-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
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

    baseline_opt = torch.optim.Adam(baseline.parameters(), lr=args.lr)
    graph_opt = torch.optim.Adam(graph_model.parameters(), lr=args.lr)

    print("Training baseline SARAD...")
    for epoch in range(args.epochs):
        loss = train_epoch_baseline(baseline, train_loader, baseline_opt, device)
        print(f"baseline_epoch={epoch + 1}/{args.epochs}, loss={loss:.6f}")

    print("Training attention Graph Recon static...")
    for epoch in range(args.epochs):
        loss = train_epoch_graph(graph_model, train_loader, graph_opt, device)
        print(f"graph_epoch={epoch + 1}/{args.epochs}, loss={loss:.6f}")

    val_recon_b, val_trans, _ = collect_baseline_scores(baseline, val_loader, device)
    test_recon_b, test_trans, labels = collect_baseline_scores(baseline, test_loader, device)
    val_recon_g, val_graph, _ = collect_graph_scores(graph_model, val_loader, device)
    test_recon_g, test_graph, labels2 = collect_graph_scores(graph_model, test_loader, device)
    assert np.array_equal(labels, labels2)

    baseline_total = zscore(test_recon_b, val_recon_b) + zscore(test_trans, val_trans)
    graph_total = zscore(test_recon_g, val_recon_g) + zscore(test_graph, val_graph)
    z_trans = zscore(test_trans, val_trans)
    z_graph = zscore(test_graph, val_graph)
    joint_zsum = z_trans + z_graph
    cov = fit_joint_model(val_trans, val_graph)
    joint_maha = mahalanobis_scores(cov, test_trans, test_graph)
    gated_trans = gated_transition_scores(z_trans, z_graph, eta=0.2, k=1.0, c=0.0)
    gated_trans_soft = gated_transition_scores(z_trans, z_graph, eta=0.4, k=0.75, c=0.0)
    graph_informed_sum = graph_informed_transition_sum(z_trans, z_graph, eta=0.2, k=1.0, c=0.0)
    graph_informed_sum_soft = graph_informed_transition_sum(z_trans, z_graph, eta=0.4, k=0.75, c=0.0)

    print_metrics("Baseline total", labels, baseline_total)
    print_metrics("Transition only", labels, test_trans)
    print_metrics("Graph total", labels, graph_total)
    print_metrics("Graph only", labels, test_graph)
    print_metrics("Joint z-score sum (transition + graph)", labels, joint_zsum)
    print_metrics("Joint Mahalanobis normal-region", labels, joint_maha)
    print_metrics("Gated transition by graph (eta=0.2)", labels, gated_trans)
    print_metrics("Gated transition by graph (eta=0.4)", labels, gated_trans_soft)
    print_metrics("Graph + gated positive transition (eta=0.2)", labels, graph_informed_sum)
    print_metrics("Graph + gated positive transition (eta=0.4)", labels, graph_informed_sum_soft)


if __name__ == "__main__":
    main()
