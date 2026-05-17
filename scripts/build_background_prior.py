from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def row_normalize(matrix: np.ndarray, topk: int | None) -> np.ndarray:
    matrix = np.maximum(matrix, 0.0)
    np.fill_diagonal(matrix, 0.0)

    if topk is not None and 0 < topk < matrix.shape[1]:
        keep = np.argpartition(-matrix, kth=topk - 1, axis=1)[:, :topk]
        mask = np.zeros_like(matrix, dtype=bool)
        rows = np.arange(matrix.shape[0])[:, None]
        mask[rows, keep] = True
        matrix = np.where(mask, matrix, 0.0)

    row_sum = matrix.sum(axis=1, keepdims=True)
    fallback = np.ones_like(matrix)
    np.fill_diagonal(fallback, 0.0)
    fallback = fallback / fallback.sum(axis=1, keepdims=True)
    return np.divide(matrix, row_sum, out=fallback, where=row_sum > 1e-12)


def build_prior(data: np.ndarray, mode: str, topk: int | None) -> np.ndarray:
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "corr":
        score = np.abs(corr)
    elif mode == "mi":
        rho2 = np.clip(corr * corr, 0.0, 1.0 - 1e-6)
        score = -0.5 * np.log1p(-rho2)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return row_normalize(score.astype(np.float32), topk=topk)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-size", type=int, required=True)
    parser.add_argument("--mode", choices=["corr", "mi"], required=True)
    parser.add_argument("--skiprows", type=int, default=1)
    parser.add_argument("--topk", type=int, default=8)
    args = parser.parse_args()

    data = np.genfromtxt(
        args.data,
        delimiter=",",
        skip_header=args.skiprows,
        usecols=range(1, args.input_size + 1),
        filling_values=0.0,
        dtype=np.float32,
    )
    prior = build_prior(data, mode=args.mode, topk=args.topk)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, prior)
    print(
        f"saved {args.mode} prior to {args.output} "
        f"shape={prior.shape} topk={args.topk} "
        f"min={prior.min():.6f} max={prior.max():.6f}"
    )


if __name__ == "__main__":
    main()
