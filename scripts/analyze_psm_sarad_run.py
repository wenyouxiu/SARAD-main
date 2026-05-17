from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def load_vector(path: Path, dtype=float) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=dtype)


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


def best_point_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.nanargmax(f1))
    thr = float(thresholds[min(best_idx, len(thresholds) - 1)])
    pred = scores >= thr
    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum((~pred) & (labels == 1)))
    tn = int(np.sum((~pred) & (labels == 0)))
    return thr, {
        "auc_pr": float(average_precision_score(labels, scores)),
        "auc_roc": float(roc_auc_score(labels, scores)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "threshold": thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def top_features(diagno: np.ndarray | None, idx: int, feature_names: list[str], k: int = 5) -> list[dict[str, float]]:
    if diagno is None:
        return []
    row = diagno[idx]
    order = np.argsort(-row)[:k]
    return [{"feature": feature_names[i], "contribution": float(row[i])} for i in order]


def summarize_segment(
    start: int,
    end: int,
    labels: np.ndarray,
    pred: np.ndarray,
    scores: np.ndarray,
    recon: np.ndarray,
    detec: np.ndarray,
    timestamps: np.ndarray,
    diagno: np.ndarray | None,
    feature_names: list[str],
) -> dict:
    sl = slice(start, end + 1)
    peak_rel = int(np.argmax(scores[sl]))
    peak_idx = start + peak_rel
    return {
        "start_idx": int(start),
        "end_idx": int(end),
        "start_time_min": float(timestamps[start]),
        "end_time_min": float(timestamps[end]),
        "length": int(end - start + 1),
        "label_ratio": float(labels[sl].mean()),
        "pred_ratio": float(pred[sl].mean()),
        "mean_score": float(scores[sl].mean()),
        "max_score": float(scores[sl].max()),
        "mean_recon": float(recon[sl].mean()),
        "mean_detec": float(detec[sl].mean()),
        "peak_idx": int(peak_idx),
        "peak_time_min": float(timestamps[peak_idx]),
        "peak_score": float(scores[peak_idx]),
        "peak_recon": float(recon[peak_idx]),
        "peak_detec": float(detec[peak_idx]),
        "top_features_at_peak": top_features(diagno, peak_idx, feature_names),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--timestamp", default="2026-05-17-13-06-14")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.root
    ts = args.timestamp
    run_dir = root / "logs" / "models" / "SAR76" / "PSM" / ts
    recon_dir = root / "logs" / "models" / "SAR76-RE" / "PSM" / ts
    detec_dir = root / "logs" / "models" / "SAR76-DE" / "PSM" / ts
    diag_path = root / "logs" / "diagnosis" / "SAR76" / "PSM" / ts / "diagno.csv"
    out_dir = args.out_dir or root / "output" / "analysis" / f"psm_sarad_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_vector(run_dir / "labels.csv", int).astype(int)
    scores = load_vector(run_dir / "scores.csv", float)
    recon = load_vector(recon_dir / "scores.csv", float)
    detec = load_vector(detec_dir / "scores.csv", float)
    diagno = load_vector(diag_path, float) if diag_path.exists() else None
    psm = pd.read_csv(root / "data" / "PSM" / "test.csv")
    timestamps = psm.iloc[: len(labels), 0].to_numpy(dtype=float)
    feature_names = list(psm.columns[1:])

    threshold, metrics = best_point_threshold(labels, scores)
    pred = scores >= threshold

    anomaly_segments = []
    for start, end in segments(labels == 1):
        item = summarize_segment(start, end, labels, pred, scores, recon, detec, timestamps, diagno, feature_names)
        item["detected"] = bool(np.any(pred[start : end + 1]))
        item["coverage"] = float(pred[start : end + 1].mean())
        anomaly_segments.append(item)

    false_alarm_segments = []
    for start, end in segments(pred & (labels == 0)):
        false_alarm_segments.append(
            summarize_segment(start, end, labels, pred, scores, recon, detec, timestamps, diagno, feature_names)
        )

    missed_segments = [s for s in anomaly_segments if not s["detected"]]
    weak_segments = [s for s in anomaly_segments if s["detected"] and s["coverage"] < 0.2]
    good_segments = sorted(
        [s for s in anomaly_segments if s["detected"]],
        key=lambda x: (x["coverage"], x["mean_score"]),
        reverse=True,
    )

    summary = {
        "timestamp": ts,
        "run_dir": str(run_dir),
        "metrics": metrics,
        "num_points": int(len(labels)),
        "anomaly_points": int(labels.sum()),
        "predicted_points": int(pred.sum()),
        "num_anomaly_segments": len(anomaly_segments),
        "detected_anomaly_segments": int(sum(s["detected"] for s in anomaly_segments)),
        "missed_anomaly_segments": len(missed_segments),
        "num_false_alarm_segments": len(false_alarm_segments),
        "top_good_segments": good_segments[:10],
        "top_false_alarm_segments": sorted(false_alarm_segments, key=lambda x: x["max_score"], reverse=True)[:20],
        "missed_segments": missed_segments,
        "weak_segments": weak_segments[:20],
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(anomaly_segments).drop(columns=["top_features_at_peak"]).to_csv(
        out_dir / "anomaly_segments.csv", index=False
    )
    pd.DataFrame(false_alarm_segments).drop(columns=["top_features_at_peak"]).to_csv(
        out_dir / "false_alarm_segments.csv", index=False
    )

    lines = [
        f"# SARAD PSM run analysis ({ts})",
        "",
        f"- Point best F1: {metrics['f1']:.4f}",
        f"- Precision / recall: {metrics['precision']:.4f} / {metrics['recall']:.4f}",
        f"- AUC-PR / AUC-ROC: {metrics['auc_pr']:.4f} / {metrics['auc_roc']:.4f}",
        f"- Threshold: {threshold:.6f}",
        f"- Anomaly segments: {len(anomaly_segments)}, detected: {summary['detected_anomaly_segments']}, missed: {len(missed_segments)}",
        f"- False-alarm segments: {len(false_alarm_segments)}",
        "",
        "## Strong detections",
    ]
    for item in good_segments[:5]:
        feats = ", ".join(f"{f['feature']}={f['contribution']:.2f}" for f in item["top_features_at_peak"])
        lines.append(
            f"- idx {item['start_idx']}-{item['end_idx']} coverage={item['coverage']:.2f}, "
            f"mean_score={item['mean_score']:.3f}, peak={item['peak_score']:.3f}; top features: {feats}"
        )
    lines.append("")
    lines.append("## Largest false alarms")
    for item in sorted(false_alarm_segments, key=lambda x: x["max_score"], reverse=True)[:8]:
        feats = ", ".join(f"{f['feature']}={f['contribution']:.2f}" for f in item["top_features_at_peak"])
        lines.append(
            f"- idx {item['start_idx']}-{item['end_idx']} len={item['length']}, "
            f"max_score={item['max_score']:.3f}, recon={item['mean_recon']:.5f}, detec={item['mean_detec']:.5f}; "
            f"top features: {feats}"
        )
    lines.append("")
    lines.append("## Missed anomaly segments")
    for item in missed_segments[:10]:
        feats = ", ".join(f"{f['feature']}={f['contribution']:.2f}" for f in item["top_features_at_peak"])
        lines.append(
            f"- idx {item['start_idx']}-{item['end_idx']} len={item['length']}, "
            f"max_score={item['max_score']:.3f}, recon={item['mean_recon']:.5f}, detec={item['mean_detec']:.5f}; "
            f"top features: {feats}"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2)[:6000])
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
