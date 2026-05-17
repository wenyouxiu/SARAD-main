from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rootutils
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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


def build_model(args: argparse.Namespace, device: torch.device) -> SAR76GraphReconM2N2Static:
    return SAR76GraphReconM2N2Static(
        input_size=args.input_size,
        window_size=args.window_size,
        model_size=512,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
        is_diagnoal_masked=False,
        graph_hidden_size=args.graph_hidden_size,
        graph_latent_size=args.graph_latent_size,
    ).to(device)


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
def collect_outputs(
    model: SAR76GraphReconM2N2Static,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    recon_scores = []
    graph_scores = []
    graphs = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        x_hat, _, graph, graph_hat = model(x)
        recon_loss = (x_hat - x).pow(2).mean(dim=(1, 2))
        graph_loss = (graph_hat - graph).pow(2).mean(dim=(1, 2))
        recon_scores.append(recon_loss.cpu().numpy())
        graph_scores.append(graph_loss.cpu().numpy())
        graphs.append(graph.cpu().numpy())
        labels.append(y.numpy())
    return {
        "recon": np.concatenate(recon_scores),
        "graph": np.concatenate(graph_scores),
        "graphs": np.concatenate(graphs),
        "labels": np.concatenate(labels).astype(int),
    }


def zscore(value: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (value - ref.mean()) / max(ref.std(), 1e-6)


def build_normal_graph(train_graphs: np.ndarray) -> np.ndarray:
    return train_graphs.mean(axis=0)


def graph_distance(graphs: np.ndarray, normal_graph: np.ndarray) -> np.ndarray:
    return ((graphs - normal_graph[None, :, :]) ** 2).mean(axis=(1, 2))


def worsening_score(dist: np.ndarray, alpha: float) -> np.ndarray:
    prev = np.concatenate(([dist[0]], dist[:-1]))
    return dist + alpha * np.maximum(dist - prev, 0.0)


def find_anomaly_segments(labels: np.ndarray) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start = None
    for idx, val in enumerate(labels):
        if val == 1 and start is None:
            start = idx
        elif val == 0 and start is not None:
            segments.append((start, idx - 1))
            start = None
    if start is not None:
        segments.append((start, len(labels) - 1))
    return segments


def recovery_mask(labels: np.ndarray, recovery_len: int) -> np.ndarray:
    mask = np.zeros_like(labels, dtype=bool)
    for _, end in find_anomaly_segments(labels):
        start = end + 1
        stop = min(len(labels), start + recovery_len)
        if start < stop:
            mask[start:stop] = labels[start:stop] == 0
    return mask


def summarize_recovery_false_positives(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    recovery_len: int,
) -> dict[str, dict[str, float | int]]:
    mask = recovery_mask(labels, recovery_len)
    result: dict[str, dict[str, float | int]] = {}
    for name, value in scores.items():
        threshold = float(value.mean() + value.std())
        pred = value >= threshold
        fp_count = int((pred & mask).sum())
        region_size = int(mask.sum())
        result[name] = {
            "threshold": threshold,
            "recovery_region_size": region_size,
            "recovery_fp_count": fp_count,
            "recovery_fp_rate": float(fp_count / max(region_size, 1)),
            "recovery_score_mean": float(value[mask].mean()) if region_size > 0 else 0.0,
            "global_score_mean": float(value.mean()),
        }
    return result


def print_metrics(title: str, labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = calculate_all_metrics(labels, scores)
    print(f"\n{title}")
    print(f"AUC-PR  = {metrics['auc-pr']:.4f}")
    print(f"AUC-ROC = {metrics['auc-roc']:.4f}")
    print(f"Best F1 = {metrics['best_f1']:.4f}")
    return {
        "auc-pr": float(metrics["auc-pr"]),
        "auc-roc": float(metrics["auc-roc"]),
        "best_f1": float(metrics["best_f1"]),
        "best_point_f1": float(metrics["best_point_f1"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--graph-weight", type=float, default=100.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--recovery-len", type=int, default=20)
    parser.add_argument("--graph-hidden-size", type=int, default=128)
    parser.add_argument("--graph-latent-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/psm_graph_recovery_score"),
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    data = load_psm(args.data_dir, args.window_size, args.input_size)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(data.val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(data.test, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("Training graph recon model...")
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, device, args.graph_weight)
        print(f"epoch={epoch + 1}/{args.epochs}, train_loss={loss:.6f}")

    train_out = collect_outputs(model, train_loader, device)
    val_out = collect_outputs(model, val_loader, device)
    test_out = collect_outputs(model, test_loader, device)

    normal_graph = build_normal_graph(train_out["graphs"])

    d_train = graph_distance(train_out["graphs"], normal_graph)
    d_val = graph_distance(val_out["graphs"], normal_graph)
    d_test = graph_distance(test_out["graphs"], normal_graph)

    scores = {
        "graph_recon": test_out["graph"],
        "graph_distance": d_test,
        "recovery_aware": worsening_score(d_test, alpha=args.alpha),
        "graph_total": zscore(test_out["recon"], val_out["recon"]) + zscore(test_out["graph"], val_out["graph"]),
    }

    metrics = {
        name: print_metrics(name, test_out["labels"], value)
        for name, value in scores.items()
    }
    recovery_stats = summarize_recovery_false_positives(test_out["labels"], scores, args.recovery_len)

    summary = {
        "config": {
            "window_size": args.window_size,
            "input_size": args.input_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "graph_weight": args.graph_weight,
            "alpha": args.alpha,
            "recovery_len": args.recovery_len,
            "graph_hidden_size": args.graph_hidden_size,
            "graph_latent_size": args.graph_latent_size,
        },
        "val_distance_mean": float(d_val.mean()),
        "val_distance_std": float(d_val.std()),
        "metrics": metrics,
        "recovery_stats": recovery_stats,
    }

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(
        args.output_dir / "scores.npz",
        labels=test_out["labels"],
        graph_recon=scores["graph_recon"],
        graph_distance=scores["graph_distance"],
        recovery_aware=scores["recovery_aware"],
        graph_total=scores["graph_total"],
    )
    print("\nRecovery false-positive summary:")
    print(json.dumps(recovery_stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
