from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_scores(base_dir: Path, model_name: str, dataset: str, timestamp: str) -> tuple[np.ndarray, np.ndarray]:
    folder = base_dir / model_name / dataset / timestamp
    labels = np.loadtxt(folder / "labels.csv", delimiter=",", dtype=int)
    scores = np.loadtxt(folder / "scores.csv", delimiter=",")
    return labels, scores


def summarize_scores(labels: np.ndarray, score_dict: dict[str, np.ndarray]) -> dict:
    labels = labels.astype(int)
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    summary: dict[str, dict] = {}
    for name, scores in score_dict.items():
        scores = np.asarray(scores, dtype=float)
        summary[name] = {
            "all_mean": float(scores.mean()),
            "all_std": float(scores.std()),
            "normal_mean": float(scores[normal_mask].mean()) if normal_mask.any() else None,
            "normal_std": float(scores[normal_mask].std()) if normal_mask.any() else None,
            "anomaly_mean": float(scores[anomaly_mask].mean()) if anomaly_mask.any() else None,
            "anomaly_std": float(scores[anomaly_mask].std()) if anomaly_mask.any() else None,
            "anomaly_normal_ratio": float(
                scores[anomaly_mask].mean() / max(scores[normal_mask].mean(), 1e-8)
            )
            if normal_mask.any() and anomaly_mask.any()
            else None,
        }
    return summary


def compute_topk_driver(labels: np.ndarray, score_dict: dict[str, np.ndarray], topk_ratio: float) -> dict:
    final_scores = score_dict["final"]
    k = max(1, int(len(final_scores) * topk_ratio))
    top_idx = np.argsort(final_scores)[-k:]
    branch_names = [name for name in ["transition", "state", "value"] if name in score_dict]
    driver_counts = {name: 0 for name in branch_names}
    anomaly_hits = int(labels[top_idx].sum())
    for idx in top_idx:
        winner = max(branch_names, key=lambda name: score_dict[name][idx])
        driver_counts[winner] += 1
    return {
        "topk_ratio": topk_ratio,
        "topk_size": k,
        "topk_anomaly_count": anomaly_hits,
        "topk_anomaly_rate": float(anomaly_hits / k),
        "driver_counts": driver_counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    dataset = args.dataset
    timestamp = args.timestamp
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    labels, final_scores = load_scores(base_dir, "SAR76", dataset, timestamp)
    _, transition_scores = load_scores(base_dir, "SAR76-DE", dataset, timestamp)
    _, state_scores = load_scores(base_dir, "SAR76-BGR", dataset, timestamp)
    _, value_scores = load_scores(base_dir, "SAR76-VLR", dataset, timestamp)
    _, recon_scores = load_scores(base_dir, "SAR76-RE", dataset, timestamp)

    score_dict = {
        "final": final_scores,
        "transition": transition_scores,
        "state": state_scores,
        "value": value_scores,
        "recon": recon_scores,
    }

    summary = {
        "dataset": dataset,
        "timestamp": timestamp,
        "score_summary": summarize_scores(labels, score_dict),
        "top1pct_driver": compute_topk_driver(labels, score_dict, 0.01),
        "top5pct_driver": compute_topk_driver(labels, score_dict, 0.05),
    }
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
