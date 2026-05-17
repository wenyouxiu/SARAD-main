from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def load_scores(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    scores = pd.read_csv(run_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    labels = pd.read_csv(run_dir / "labels.csv", header=None).iloc[:, 0].to_numpy(dtype=np.int64)
    return scores, labels


def summarize_subset(name: str, labels: np.ndarray, trans_scores: np.ndarray, graph_scores: np.ndarray, graph_thr: float) -> None:
    n = len(labels)
    if n == 0:
        print(f"\n{name}: empty")
        return
    graph_high = graph_scores >= graph_thr
    print(f"\n{name}")
    print(f"count={n}, anomaly_ratio={labels.mean():.4f}")
    print(
        f"graph_high_ratio={graph_high.mean():.4f}, "
        f"graph_score_mean={graph_scores.mean():.6f}, graph_score_p50={np.percentile(graph_scores, 50):.6f}, "
        f"graph_score_p75={np.percentile(graph_scores, 75):.6f}"
    )
    if np.unique(labels).size > 1:
        print(
            f"graph subset AUC-PR={average_precision_score(labels, graph_scores):.4f}, "
            f"AUC-ROC={roc_auc_score(labels, graph_scores):.4f}"
        )
    print(
        f"transition_mean={trans_scores.mean():.6f}, transition_p50={np.percentile(trans_scores, 50):.6f}, "
        f"transition_p75={np.percentile(trans_scores, 75):.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transition_dir", type=Path, required=True)
    parser.add_argument("--graph_dir", type=Path, required=True)
    parser.add_argument("--trans-q", type=float, default=95.0, help="Percentile threshold for transition-high.")
    parser.add_argument("--graph-q", type=float, default=95.0, help="Percentile threshold for graph-high.")
    args = parser.parse_args()

    trans_scores, labels = load_scores(args.transition_dir)
    graph_scores, labels2 = load_scores(args.graph_dir)
    assert np.array_equal(labels, labels2)

    trans_thr = np.percentile(trans_scores, args.trans_q)
    graph_thr = np.percentile(graph_scores, args.graph_q)
    trans_high = trans_scores >= trans_thr
    graph_high = graph_scores >= graph_thr

    print(f"transition threshold p{args.trans_q:.1f} = {trans_thr:.6f}")
    print(f"graph threshold p{args.graph_q:.1f} = {graph_thr:.6f}")
    print(f"transition_high_ratio = {trans_high.mean():.4f}")
    print(f"graph_high_ratio = {graph_high.mean():.4f}")

    # Question 1: when transition falsely alarms (high transition, label 0), how does graph respond?
    idx_false_alarm = np.where(trans_high & (labels == 0))[0]
    summarize_subset(
        "Transition false alarms (transition high, label=0)",
        labels[idx_false_alarm],
        trans_scores[idx_false_alarm],
        graph_scores[idx_false_alarm],
        graph_thr,
    )

    # Question 2: when transition correctly alarms (transition high, label 1), how does graph respond?
    idx_true_alarm = np.where(trans_high & (labels == 1))[0]
    summarize_subset(
        "Transition true alarms (transition high, label=1)",
        labels[idx_true_alarm],
        trans_scores[idx_true_alarm],
        graph_scores[idx_true_alarm],
        graph_thr,
    )

    # Cross tables
    print("\nCross table within transition-high windows")
    for label_value, label_name in [(0, "normal"), (1, "anomaly")]:
        mask = trans_high & (labels == label_value)
        total = int(mask.sum())
        if total == 0:
            print(f"{label_name}: count=0")
            continue
        high = int((graph_high & mask).sum())
        low = total - high
        print(
            f"{label_name}: count={total}, graph_high={high} ({high / total:.2%}), "
            f"graph_low={low} ({low / total:.2%})"
        )

    # Symmetric view: graph high first, then transition response
    print("\nSymmetric view within graph-high windows")
    for label_value, label_name in [(0, "normal"), (1, "anomaly")]:
        mask = graph_high & (labels == label_value)
        total = int(mask.sum())
        if total == 0:
            print(f"{label_name}: count=0")
            continue
        high = int((trans_high & mask).sum())
        low = total - high
        print(
            f"{label_name}: count={total}, transition_high={high} ({high / total:.2%}), "
            f"transition_low={low} ({low / total:.2%})"
        )


if __name__ == "__main__":
    main()
