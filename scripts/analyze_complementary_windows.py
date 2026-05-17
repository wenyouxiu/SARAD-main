from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rootutils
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


def phase_distribution(name: str, idx: np.ndarray, phase: np.ndarray, labels: np.ndarray) -> None:
    if idx.size == 0:
        print(f"{name}: no windows")
        return
    print(f"\n{name}: count={idx.size}, anomaly_ratio={labels[idx].mean():.4f}")
    for key in ["normal", "start", "middle", "end"]:
        count = int(np.sum(phase[idx] == key))
        print(f"  {key:>6}: {count:5d} ({count / idx.size:.2%})")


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
        window, _ = test[i]
        windows.append(window)
    return np.stack(windows, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_detec_dir", type=Path, required=True)
    parser.add_argument("--candidate_detec_dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--high-z", type=float, default=2.0)
    parser.add_argument("--low-z", type=float, default=0.0)
    args = parser.parse_args()

    base_scores, labels = load_scores(args.baseline_detec_dir)
    cand_scores, labels2 = load_scores(args.candidate_detec_dir)
    assert np.array_equal(labels, labels2)

    phase = classify_positions(labels)
    base_z = (base_scores - base_scores.mean()) / max(base_scores.std(), 1e-6)
    cand_z = (cand_scores - cand_scores.mean()) / max(cand_scores.std(), 1e-6)

    base_high_cand_low = np.where((base_z >= args.high_z) & (cand_z <= args.low_z))[0]
    cand_high_base_low = np.where((cand_z >= args.high_z) & (base_z <= args.low_z))[0]

    phase_distribution("Baseline-high / Candidate-low", base_high_cand_low, phase, labels)
    phase_distribution("Candidate-high / Baseline-low", cand_high_base_low, phase, labels)

    windows = load_test_windows(args.data_dir, args.input_size, args.window_size)

    for name, idx in [
        ("Baseline-high / Candidate-low", base_high_cand_low),
        ("Candidate-high / Baseline-low", cand_high_base_low),
    ]:
        print(f"\n{name} representative windows")
        sample_idx = idx[:5]
        for i in sample_idx:
            summary = summarize_window(windows[i])
            print(
                f"  idx={int(i):6d}, label={int(labels[i])}, phase={phase[i]:>6}, "
                f"base_z={base_z[i]:.3f}, cand_z={cand_z[i]:.3f}, "
                f"delta_mean_abs_mean={summary['delta_mean_abs_mean']:.4f}, "
                f"delta_mean_abs_max={summary['delta_mean_abs_max']:.4f}, "
                f"delta_std_abs_mean={summary['delta_std_abs_mean']:.4f}, "
                f"delta_std_abs_max={summary['delta_std_abs_max']:.4f}"
            )


if __name__ == "__main__":
    main()
