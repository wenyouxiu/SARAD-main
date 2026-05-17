from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def find_segments(labels: np.ndarray) -> list[tuple[int, int]]:
    segments = []
    start = None
    for i, y in enumerate(labels.astype(int)):
        if y == 1 and start is None:
            start = i
        elif y == 0 and start is not None:
            segments.append((start, i - 1))
            start = None
    if start is not None:
        segments.append((start, len(labels) - 1))
    return segments


def classify_positions(labels: np.ndarray) -> dict[str, np.ndarray]:
    groups = {
        "normal": np.zeros_like(labels, dtype=bool),
        "start": np.zeros_like(labels, dtype=bool),
        "middle": np.zeros_like(labels, dtype=bool),
        "end": np.zeros_like(labels, dtype=bool),
        "short": np.zeros_like(labels, dtype=bool),
    }
    groups["normal"][labels == 0] = True

    for start, end in find_segments(labels):
        length = end - start + 1
        if length <= 2:
            groups["short"][start : end + 1] = True
            continue
        head_len = max(1, int(np.ceil(length * 0.2)))
        tail_len = max(1, int(np.ceil(length * 0.2)))
        head_end = min(end, start + head_len - 1)
        tail_start = max(start, end - tail_len + 1)
        groups["start"][start : head_end + 1] = True
        groups["end"][tail_start : end + 1] = True
        if tail_start > head_end + 1:
            groups["middle"][head_end + 1 : tail_start] = True
        else:
            overlap_start = head_end + 1
            overlap_end = tail_start - 1
            if overlap_end >= overlap_start:
                groups["middle"][overlap_start : overlap_end + 1] = True
    return groups


def summarize_group(name: str, mask: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    values = scores[mask]
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
    }


def effect_size(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    pooled = np.sqrt((a.var() + b.var()) / 2 + 1e-12)
    return float((a.mean() - b.mean()) / pooled)


def print_summary(title: str, scores: np.ndarray, groups: dict[str, np.ndarray]) -> None:
    print(f"\n{title}")
    for key in ["normal", "start", "middle", "end", "short"]:
        summary = summarize_group(key, groups[key], scores)
        if summary["count"] == 0:
            print(f"{key:>6}: count=0")
            continue
        print(
            f"{key:>6}: count={summary['count']:6d}, mean={summary['mean']:.6f}, std={summary['std']:.6f}, "
            f"p25={summary['p25']:.6f}, p50={summary['p50']:.6f}, p75={summary['p75']:.6f}"
        )

    normal = scores[groups["normal"]]
    start = scores[groups["start"]]
    middle = scores[groups["middle"]]
    end = scores[groups["end"]]
    print(
        "effect sizes vs normal: "
        f"start={effect_size(start, normal):.3f}, "
        f"middle={effect_size(middle, normal):.3f}, "
        f"end={effect_size(end, normal):.3f}"
    )
    if start.size > 0 and middle.size > 0:
        print(
            f"relative decay start->middle: mean_start={start.mean():.6f}, "
            f"mean_middle={middle.mean():.6f}, ratio={middle.mean() / max(start.mean(), 1e-12):.3f}"
        )


def print_metrics(name: str, labels: np.ndarray, scores: np.ndarray) -> None:
    auc_pr = average_precision_score(labels, scores)
    auc_roc = roc_auc_score(labels, scores)
    print(f"{name}: AUC-PR={auc_pr:.4f}, AUC-ROC={auc_roc:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sar76_dir", type=Path, required=True, help="Path to SAR76 total score directory.")
    parser.add_argument("--sar76_de_dir", type=Path, required=True, help="Path to SAR76-DE score directory.")
    parser.add_argument("--sar76_re_dir", type=Path, required=True, help="Path to SAR76-RE score directory.")
    args = parser.parse_args()

    total_scores = pd.read_csv(args.sar76_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    detec_scores = pd.read_csv(args.sar76_de_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    recon_scores = pd.read_csv(args.sar76_re_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    labels = pd.read_csv(args.sar76_dir / "labels.csv", header=None).iloc[:, 0].to_numpy(dtype=np.int64)

    assert len(total_scores) == len(detec_scores) == len(recon_scores) == len(labels)

    groups = classify_positions(labels)
    segments = find_segments(labels)
    print(f"num_segments={len(segments)}, avg_len={np.mean([e-s+1 for s,e in segments]):.2f}, median_len={np.median([e-s+1 for s,e in segments]):.2f}")
    print_metrics("SAR76 total", labels, total_scores)
    print_metrics("SAR76 detec", labels, detec_scores)
    print_metrics("SAR76 recon", labels, recon_scores)

    print_summary("Total score by anomaly phase", total_scores, groups)
    print_summary("Transition score by anomaly phase", detec_scores, groups)
    print_summary("Recon score by anomaly phase", recon_scores, groups)


if __name__ == "__main__":
    main()
