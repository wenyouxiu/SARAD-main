from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rootutils
import torch
from sklearn.preprocessing import StandardScaler

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataset


def load_scores(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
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


def classify_positions(labels: np.ndarray) -> np.ndarray:
    phase = np.full(len(labels), "normal", dtype=object)
    for start, end in find_segments(labels):
        length = end - start + 1
        if length <= 2:
            phase[start : end + 1] = "start"
            continue
        head_len = max(1, int(np.ceil(length * 0.2)))
        tail_len = max(1, int(np.ceil(length * 0.2)))
        head_end = min(end, start + head_len - 1)
        tail_start = max(start, end - tail_len + 1)
        phase[start : head_end + 1] = "start"
        phase[tail_start : end + 1] = "end"
        if tail_start > head_end + 1:
            phase[head_end + 1 : tail_start] = "middle"
    return phase


def summarize_window(window: np.ndarray) -> dict[str, float]:
    mid = window.shape[0] // 2
    prev = window[:mid]
    nxt = window[mid:]
    delta_mean = nxt.mean(axis=0) - prev.mean(axis=0)
    delta_std = nxt.std(axis=0) - prev.std(axis=0)
    return {
        "delta_mean_abs_mean": float(np.mean(np.abs(delta_mean))),
        "delta_mean_abs_max": float(np.max(np.abs(delta_mean))),
        "delta_std_abs_mean": float(np.mean(np.abs(delta_std))),
        "delta_std_abs_max": float(np.max(np.abs(delta_std))),
        "window_std_mean": float(np.mean(window.std(axis=0))),
        "window_std_max": float(np.max(window.std(axis=0))),
    }


def load_test_windows(data_dir: Path, input_size: int, window_size: int) -> np.ndarray:
    train = PSMDataset(
        str(data_dir / "PSM" / "train.csv"),
        skiprows=1,
        input_size=input_size,
        window_size=window_size,
        post_scaler_class=StandardScaler,
    )
    test = PSMDataset(
        str(data_dir / "PSM" / "test.csv"),
        skiprows=1,
        input_size=input_size,
        window_size=window_size,
        post_scaler=train.post_scaler,
        post_scaler_class=StandardScaler,
        label_path=str(data_dir / "PSM" / "test_label.csv"),
    )
    windows = []
    for i in range(len(test)):
        x, _ = test[i]
        windows.append(x)
    return np.stack(windows, axis=0)


def print_distribution(title: str, idx: np.ndarray, labels: np.ndarray, phase: np.ndarray) -> None:
    print(f"\n{title}: count={idx.size}, anomaly_ratio={labels[idx].mean() if idx.size > 0 else float('nan'):.4f}")
    for key in ["normal", "start", "middle", "end"]:
        if idx.size == 0:
            count = 0
        else:
            count = int(np.sum(phase[idx] == key))
        ratio = count / idx.size if idx.size > 0 else 0.0
        print(f"  {key:>6}: {count:5d} ({ratio:.2%})")


def print_window_stats(title: str, idx: np.ndarray, windows: np.ndarray, trans_z: np.ndarray, graph_z: np.ndarray) -> None:
    print(f"\n{title} representative windows")
    for i in idx[:5]:
        stats = summarize_window(windows[i])
        print(
            f"  idx={int(i):6d}, trans_z={trans_z[i]:.3f}, graph_z={graph_z[i]:.3f}, "
            f"delta_mean_abs_mean={stats['delta_mean_abs_mean']:.4f}, delta_mean_abs_max={stats['delta_mean_abs_max']:.4f}, "
            f"delta_std_abs_mean={stats['delta_std_abs_mean']:.4f}, delta_std_abs_max={stats['delta_std_abs_max']:.4f}, "
            f"window_std_mean={stats['window_std_mean']:.4f}, window_std_max={stats['window_std_max']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transition_dir", type=Path, required=True)
    parser.add_argument("--graph_dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--graph-high-q", type=float, default=95.0)
    parser.add_argument("--graph-low-q", type=float, default=50.0)
    args = parser.parse_args()

    trans_scores, labels = load_scores(args.transition_dir)
    graph_scores, labels2 = load_scores(args.graph_dir)
    assert np.array_equal(labels, labels2)

    trans_z = (trans_scores - trans_scores.mean()) / max(trans_scores.std(), 1e-6)
    graph_z = (graph_scores - graph_scores.mean()) / max(graph_scores.std(), 1e-6)
    graph_high_thr = np.percentile(graph_scores, args.graph_high_q)
    graph_low_thr = np.percentile(graph_scores, args.graph_low_q)

    phase = classify_positions(labels)
    windows = load_test_windows(args.data_dir, args.input_size, args.window_size)

    fp_idx = np.where((labels == 0) & (graph_scores >= graph_high_thr))[0]
    fn_idx = np.where((labels == 1) & (graph_scores <= graph_low_thr))[0]

    print(f"graph_high threshold p{args.graph_high_q:.1f} = {graph_high_thr:.6f}")
    print(f"graph_low threshold p{args.graph_low_q:.1f} = {graph_low_thr:.6f}")

    print_distribution("Graph false positives (graph high, label=0)", fp_idx, labels, phase)
    print_distribution("Graph misses (graph low, label=1)", fn_idx, labels, phase)

    if fp_idx.size > 0:
        print(
            f"\nGraph false positives transition response: "
            f"mean_trans_z={trans_z[fp_idx].mean():.4f}, p50={np.percentile(trans_z[fp_idx], 50):.4f}, "
            f"p75={np.percentile(trans_z[fp_idx], 75):.4f}"
        )
    if fn_idx.size > 0:
        print(
            f"Graph misses transition response: "
            f"mean_trans_z={trans_z[fn_idx].mean():.4f}, p50={np.percentile(trans_z[fn_idx], 50):.4f}, "
            f"p75={np.percentile(trans_z[fn_idx], 75):.4f}"
        )

    print_window_stats("Graph false positives", fp_idx, windows, trans_z, graph_z)
    print_window_stats("Graph misses", fn_idx, windows, trans_z, graph_z)


if __name__ == "__main__":
    main()
