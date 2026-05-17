from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for idx, value in enumerate(mask.astype(bool)):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            out.append((start, idx - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    idx = int(np.nanargmax(f1))
    return float(thresholds[min(idx, len(thresholds) - 1)])


def top_segments(mask: np.ndarray, limit: int = 20) -> list[dict[str, int]]:
    result = []
    for start, end in sorted(segments(mask), key=lambda x: x[1] - x[0] + 1, reverse=True)[:limit]:
        result.append(
            {
                "start": int(start),
                "end": int(end),
                "length": int(end - start + 1),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.npz)
    labels = data["labels"].astype(int)
    baseline = data["baseline"]
    reset = data["reset"]

    bthr = best_threshold(labels, baseline)
    rthr = best_threshold(labels, reset)
    bpred = baseline >= bthr
    rpred = reset >= rthr

    bfp = bpred & (labels == 0)
    rfp = rpred & (labels == 0)
    bmiss = (~bpred) & (labels == 1)
    rmiss = (~rpred) & (labels == 1)

    removed_fp = bfp & (~rfp)
    new_fp = rfp & (~bfp)
    shared_fp = bfp & rfp

    removed_tp = bpred & (labels == 1) & (~rpred)
    new_tp = rpred & (labels == 1) & (~bpred)

    summary = {
        "baseline": {
            "threshold": bthr,
            "fp_points": int(bfp.sum()),
            "miss_points": int(bmiss.sum()),
            "fp_segments": len(segments(bfp)),
            "miss_segments": len(segments(bmiss)),
        },
        "reset": {
            "threshold": rthr,
            "fp_points": int(rfp.sum()),
            "miss_points": int(rmiss.sum()),
            "fp_segments": len(segments(rfp)),
            "miss_segments": len(segments(rmiss)),
        },
        "delta": {
            "removed_fp_points": int(removed_fp.sum()),
            "new_fp_points": int(new_fp.sum()),
            "shared_fp_points": int(shared_fp.sum()),
            "removed_tp_points": int(removed_tp.sum()),
            "new_tp_points": int(new_tp.sum()),
        },
        "top_removed_fp_segments": top_segments(removed_fp),
        "top_new_fp_segments": top_segments(new_fp),
        "top_baseline_miss_segments": top_segments(bmiss),
        "top_reset_miss_segments": top_segments(rmiss),
        "top_new_tp_segments": top_segments(new_tp),
        "top_removed_tp_segments": top_segments(removed_tp),
    }

    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
