from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def load_run(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    scores = pd.read_csv(run_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    labels = pd.read_csv(run_dir / "labels.csv", header=None).iloc[:, 0].to_numpy(dtype=np.int64)
    return scores, labels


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
    }
    groups["normal"][labels == 0] = True
    for start, end in find_segments(labels):
        length = end - start + 1
        if length <= 2:
            groups["start"][start : end + 1] = True
            continue
        head_len = max(1, int(np.ceil(length * 0.2)))
        tail_len = max(1, int(np.ceil(length * 0.2)))
        head_end = min(end, start + head_len - 1)
        tail_start = max(start, end - tail_len + 1)
        groups["start"][start : head_end + 1] = True
        groups["end"][tail_start : end + 1] = True
        if tail_start > head_end + 1:
            groups["middle"][head_end + 1 : tail_start] = True
    return groups


def summarize(name: str, scores: np.ndarray, labels: np.ndarray) -> None:
    groups = classify_positions(labels)
    print(f"\n{name}")
    print(f"AUC-PR={average_precision_score(labels, scores):.4f}, AUC-ROC={roc_auc_score(labels, scores):.4f}")
    for key in ["normal", "start", "middle", "end"]:
        vals = scores[groups[key]]
        if vals.size == 0:
            print(f"{key:>6}: count=0")
        else:
            print(
                f"{key:>6}: count={vals.size:6d}, mean={vals.mean():.6f}, "
                f"p50={np.percentile(vals, 50):.6f}, p75={np.percentile(vals, 75):.6f}"
            )


def top_overlap(name_a: str, a: np.ndarray, name_b: str, b: np.ndarray, q: float = 99.0) -> None:
    thr_a = np.percentile(a, q)
    thr_b = np.percentile(b, q)
    idx_a = set(np.where(a >= thr_a)[0].tolist())
    idx_b = set(np.where(b >= thr_b)[0].tolist())
    inter = len(idx_a & idx_b)
    union = len(idx_a | idx_b)
    print(
        f"Top-{100-q:.1f}% overlap {name_a} vs {name_b}: "
        f"|A|={len(idx_a)}, |B|={len(idx_b)}, intersection={inter}, jaccard={inter / max(union, 1):.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_dir", type=Path, required=True)
    parser.add_argument("--baseline_detec_dir", type=Path, required=True)
    parser.add_argument("--candidate_dir", type=Path, required=True)
    parser.add_argument("--candidate_detec_dir", type=Path, required=True)
    args = parser.parse_args()

    base_total, labels = load_run(args.baseline_dir)
    base_detec, labels2 = load_run(args.baseline_detec_dir)
    cand_total, labels3 = load_run(args.candidate_dir)
    cand_detec, labels4 = load_run(args.candidate_detec_dir)
    assert np.array_equal(labels, labels2) and np.array_equal(labels, labels3) and np.array_equal(labels, labels4)

    summarize("Baseline total", base_total, labels)
    summarize("Baseline detec", base_detec, labels)
    summarize("Candidate total", cand_total, labels)
    summarize("Candidate detec", cand_detec, labels)

    print("\nPairwise score correlation")
    print(f"baseline_total vs candidate_total: {np.corrcoef(base_total, cand_total)[0,1]:.4f}")
    print(f"baseline_detec vs candidate_detec: {np.corrcoef(base_detec, cand_detec)[0,1]:.4f}")
    print(f"baseline_detec vs candidate_total: {np.corrcoef(base_detec, cand_total)[0,1]:.4f}")
    print(f"candidate_detec vs baseline_total: {np.corrcoef(cand_detec, base_total)[0,1]:.4f}")

    print("\nExtreme anomaly overlap")
    top_overlap("baseline_total", base_total, "candidate_total", cand_total)
    top_overlap("baseline_detec", base_detec, "candidate_detec", cand_detec)


if __name__ == "__main__":
    main()
