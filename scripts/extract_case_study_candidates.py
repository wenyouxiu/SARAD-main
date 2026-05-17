from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rootutils
import yaml

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.msl_gdn_datamodule import MSLGDNDataModule
from src.data.psm_datamodule import PSMDataModule


DATASET_TO_DM = {
    "PSM": PSMDataModule,
    "MSL_GDN": MSLGDNDataModule,
    "SMAP_GDN": MSLGDNDataModule,
}


def load_scores(base_dir: Path, model_name: str, dataset: str, timestamp: str) -> tuple[np.ndarray, np.ndarray]:
    folder = base_dir / model_name / dataset / timestamp
    labels = np.loadtxt(folder / "labels.csv", delimiter=",", dtype=int)
    scores = np.loadtxt(folder / "scores.csv", delimiter=",")
    return labels, scores


def build_datamodule(config_path: Path):
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    dm_cls = DATASET_TO_DM[data_cfg["dataset"]]
    kwargs = {k: v for k, v in dict(data_cfg).items() if not str(k).startswith("_")}
    if kwargs.get("data_dir") == "${paths.data_dir}":
        kwargs["data_dir"] = str(Path(__file__).resolve().parents[1] / "data")
    kwargs["num_workers"] = 0
    kwargs["pin_memory"] = False
    dm = dm_cls(**kwargs)
    dm.setup("test")
    return dm, cfg["data"]["dataset"]


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(x.std(), 1e-8)


def extract_windows(dataset, indices: list[int]) -> np.ndarray:
    windows = []
    for idx in indices:
        x, _ = dataset[idx]
        windows.append(np.asarray(x))
    return np.stack(windows, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--focus-branch", required=True, choices=["value", "state", "transition"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dm, dataset_name = build_datamodule(run_dir / ".hydra" / "config.yaml")
    dataset = dm.data_test

    labels, final_scores = load_scores(base_dir, "SAR76", dataset_name, args.timestamp)
    _, transition_scores = load_scores(base_dir, "SAR76-DE", dataset_name, args.timestamp)
    _, state_scores = load_scores(base_dir, "SAR76-BGR", dataset_name, args.timestamp)
    _, value_scores = load_scores(base_dir, "SAR76-VLR", dataset_name, args.timestamp)

    score_map = {
        "final": final_scores,
        "transition": transition_scores,
        "state": state_scores,
        "value": value_scores,
    }
    z_map = {name: zscore(scores) for name, scores in score_map.items()}

    anomaly_idx = np.flatnonzero(labels == 1)
    focus = args.focus_branch
    other_branches = [name for name in ["transition", "state", "value"] if name != focus]

    dominance_margin = z_map[focus] - np.maximum.reduce([z_map[name] for name in other_branches])
    ranking_score = z_map["final"] + dominance_margin
    ranked_idx = anomaly_idx[np.argsort(ranking_score[anomaly_idx])[::-1]]

    selected = []
    used = set()
    for idx in ranked_idx:
        if idx in used:
            continue
        selected.append(int(idx))
        used.add(int(idx))
        if len(selected) >= args.top_k:
            break

    windows = extract_windows(dataset, selected)
    np.savez(
        output_dir / "case_windows.npz",
        indices=np.array(selected, dtype=int),
        labels=labels[np.array(selected)],
        windows=windows,
        final=final_scores[np.array(selected)],
        transition=transition_scores[np.array(selected)],
        state=state_scores[np.array(selected)],
        value=value_scores[np.array(selected)],
    )

    summary = []
    for idx in selected:
        item = {
            "index": int(idx),
            "label": int(labels[idx]),
            "final": float(final_scores[idx]),
            "transition": float(transition_scores[idx]),
            "state": float(state_scores[idx]),
            "value": float(value_scores[idx]),
            "final_z": float(z_map["final"][idx]),
            "transition_z": float(z_map["transition"][idx]),
            "state_z": float(z_map["state"][idx]),
            "value_z": float(z_map["value"][idx]),
            "dominance_margin": float(dominance_margin[idx]),
        }
        summary.append(item)

    result = {
        "dataset": dataset_name,
        "focus_branch": focus,
        "timestamp": args.timestamp,
        "selected_cases": summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
