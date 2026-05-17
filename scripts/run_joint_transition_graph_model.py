from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import average_precision_score, roc_auc_score

from src.utils.vus import calculate_all_metrics


def load_scores(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    scores = pd.read_csv(run_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    labels = pd.read_csv(run_dir / "labels.csv", header=None).iloc[:, 0].to_numpy(dtype=np.int64)
    return scores, labels


def load_validation_scores(metrics_run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    metrics = pd.read_csv(metrics_run_dir / "metrics.csv")
    # not used for per-sample recovery; kept for compatibility if needed later
    raise NotImplementedError


def fit_joint_normal_model(val_trans: np.ndarray, val_graph: np.ndarray) -> tuple[np.ndarray, EmpiricalCovariance]:
    x = np.stack([val_trans, val_graph], axis=1)
    mean = x.mean(axis=0)
    cov = EmpiricalCovariance().fit(x)
    return mean, cov


def mahalanobis_scores(trans: np.ndarray, graph: np.ndarray, mean: np.ndarray, cov: EmpiricalCovariance) -> np.ndarray:
    x = np.stack([trans, graph], axis=1)
    return cov.mahalanobis(x)


def print_metrics(name: str, labels: np.ndarray, scores: np.ndarray) -> None:
    metrics = calculate_all_metrics(labels, scores)
    print(f"\n{name}")
    print(f"AUC-PR  = {metrics['auc-pr']:.4f}")
    print(f"AUC-ROC = {metrics['auc-roc']:.4f}")
    print(f"Best F1 = {metrics['best_f1']:.4f}")
    print(f"Point Best F1 = {metrics['best_point_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_total_dir", type=Path, required=True)
    parser.add_argument("--transition_dir", type=Path, required=True)
    parser.add_argument("--graph_total_dir", type=Path, required=True)
    parser.add_argument("--graph_detec_dir", type=Path, required=True)
    parser.add_argument("--val-transition", type=Path, required=True, help="Path to npy of validation transition scores.")
    parser.add_argument("--val-graph", type=Path, required=True, help="Path to npy of validation graph scores.")
    args = parser.parse_args()

    # Test scores
    base_total, labels = load_scores(args.baseline_total_dir)
    trans_scores, labels2 = load_scores(args.transition_dir)
    graph_total, labels3 = load_scores(args.graph_total_dir)
    graph_scores, labels4 = load_scores(args.graph_detec_dir)
    assert np.array_equal(labels, labels2) and np.array_equal(labels, labels3) and np.array_equal(labels, labels4)

    # Validation scores saved from an auxiliary export step
    val_trans = np.load(args.val_transition)
    val_graph = np.load(args.val_graph)
    mean, cov = fit_joint_normal_model(val_trans, val_graph)

    joint_scores = mahalanobis_scores(trans_scores, graph_scores, mean, cov)
    zsum_scores = (trans_scores - val_trans.mean()) / max(val_trans.std(), 1e-6) + (
        graph_scores - val_graph.mean()
    ) / max(val_graph.std(), 1e-6)

    print_metrics("Baseline total", labels, base_total)
    print_metrics("Transition only", labels, trans_scores)
    print_metrics("Graph total", labels, graph_total)
    print_metrics("Graph only", labels, graph_scores)
    print_metrics("Joint Mahalanobis (transition, graph)", labels, joint_scores)
    print_metrics("Joint z-score sum", labels, zsum_scores)


if __name__ == "__main__":
    main()
