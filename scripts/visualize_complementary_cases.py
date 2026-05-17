from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rootutils
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.psm_datamodule import PSMDataset
from src.models.components.sar76 import SAR76
from src.models.components.sar76_graph_recon_m2n2_static import SAR76GraphReconM2N2Static


def load_scores(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    scores = pd.read_csv(run_dir / "scores.csv", header=None).iloc[:, 0].to_numpy(dtype=np.float64)
    labels = pd.read_csv(run_dir / "labels.csv", header=None).iloc[:, 0].to_numpy(dtype=np.int64)
    return scores, labels


def load_test_dataset(data_dir: Path, input_size: int, window_size: int) -> PSMDataset:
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
    return test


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


def select_case_indices(
    base_scores: np.ndarray,
    cand_scores: np.ndarray,
    labels: np.ndarray,
    high_z: float,
    low_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_z = (base_scores - base_scores.mean()) / max(base_scores.std(), 1e-6)
    cand_z = (cand_scores - cand_scores.mean()) / max(cand_scores.std(), 1e-6)
    base_high_cand_low = np.where((base_z >= high_z) & (cand_z <= low_z))[0]
    cand_high_base_low = np.where((cand_z >= high_z) & (base_z <= low_z))[0]
    return base_high_cand_low, cand_high_base_low


@torch.no_grad()
def extract_graphs(model: SAR76, window: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    x = torch.as_tensor(window[None], dtype=torch.float32, device=device)
    _, s_all, _, _ = model(x)
    s_last = s_all[:, -1]
    a_prev = s_last[:, 0].mean(dim=1)[0].cpu().numpy()
    a_next = s_last[:, 1].mean(dim=1)[0].cpu().numpy()
    return a_prev, a_next


def plot_case(
    out_path: Path,
    window: np.ndarray,
    a_prev: np.ndarray,
    a_next: np.ndarray,
    title: str,
) -> None:
    delta = a_next - a_prev
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    fig.suptitle(title, fontsize=12)

    im0 = axes[0].imshow(window.T, aspect="auto", cmap="coolwarm")
    axes[0].set_title("window values")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("variable")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(a_prev, cmap="viridis")
    axes[1].set_title("A_prev")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(a_next, cmap="viridis")
    axes[2].set_title("A_next")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    vmax = np.max(np.abs(delta)) + 1e-8
    im3 = axes[3].imshow(delta, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[3].set_title("A_next - A_prev")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes[1:]:
        ax.set_xlabel("variable")
        ax.set_ylabel("variable")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_detec_dir", type=Path, required=True)
    parser.add_argument("--candidate_detec_dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--input-size", type=int, default=25)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--high-z", type=float, default=2.0)
    parser.add_argument("--low-z", type=float, default=0.0)
    parser.add_argument("--num-cases", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/case_study/complementary"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_scores, labels = load_scores(args.baseline_detec_dir)
    cand_scores, labels2 = load_scores(args.candidate_detec_dir)
    assert np.array_equal(labels, labels2)
    phases = classify_positions(labels)
    idx_a, idx_b = select_case_indices(base_scores, cand_scores, labels, args.high_z, args.low_z)

    test = load_test_dataset(args.data_dir, args.input_size, args.window_size)
    device = torch.device(args.device)

    model = SAR76(
        input_size=args.input_size,
        window_size=args.window_size,
        model_size=512,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
        is_diagnoal_masked=False,
    ).to(device)
    model.eval()

    selected = [
        ("baseline_high_candidate_low", idx_a[: args.num_cases]),
        ("candidate_high_baseline_low", idx_b[: args.num_cases]),
    ]
    for prefix, indices in selected:
        for rank, idx in enumerate(indices):
            window, _ = test[int(idx)]
            a_prev, a_next = extract_graphs(model, window, device)
            title = (
                f"{prefix} | idx={int(idx)} | label={int(labels[idx])} | phase={phases[idx]} | "
                f"base={base_scores[idx]:.6f} | cand={cand_scores[idx]:.6f}"
            )
            out_path = args.output_dir / f"{prefix}_{rank+1}_idx{int(idx)}.png"
            plot_case(out_path, window, a_prev, a_next, title)
            print(out_path)


if __name__ == "__main__":
    main()
