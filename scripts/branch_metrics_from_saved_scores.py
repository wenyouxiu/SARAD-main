from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rootutils
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def load_scores(base_dir: Path, model_name: str, dataset: str, timestamp: str) -> tuple[np.ndarray, np.ndarray]:
    folder = base_dir / model_name / dataset / timestamp
    labels = np.loadtxt(folder / "labels.csv", delimiter=",", dtype=int)
    scores = np.loadtxt(folder / "scores.csv", delimiter=",")
    return labels, scores


def keep_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_pr = auc(recall, precision)
    auc_roc = roc_auc_score(labels, scores)

    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    best_idx = int(np.nanargmax(f1))
    best_threshold = (
        float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) > 0 else 0.0
    )

    return {
        "auc-pr": float(auc_pr),
        "auc-roc": float(auc_roc),
        "best_f1": float(f1[best_idx]),
        "best_threshold": best_threshold,
        "best_point_precision": float(precision[best_idx]),
        "best_point_recall": float(recall[best_idx]),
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
    _, recon_scores = load_scores(base_dir, "SAR76-RE", dataset, timestamp)

    result = {
        "dataset": dataset,
        "timestamp": timestamp,
        "metrics": {
            "final": keep_metrics(labels, final_scores),
            "transition": keep_metrics(labels, transition_scores),
            "recon": keep_metrics(labels, recon_scores),
        },
    }

    state_folder = base_dir / "SAR76-BGR" / dataset / timestamp
    if state_folder.exists():
        _, state_scores = load_scores(base_dir, "SAR76-BGR", dataset, timestamp)
        result["metrics"]["state"] = keep_metrics(labels, state_scores)

    value_folder = base_dir / "SAR76-VLR" / dataset / timestamp
    if value_folder.exists():
        _, value_scores = load_scores(base_dir, "SAR76-VLR", dataset, timestamp)
        result["metrics"]["value"] = keep_metrics(labels, value_scores)

    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
