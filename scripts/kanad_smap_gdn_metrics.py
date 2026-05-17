from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_pr = auc(recall, precision)
    auc_roc = roc_auc_score(labels, scores)
    f1 = np.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall),
        0.0,
    )
    best_idx = int(np.nanargmax(f1))
    best_threshold = (
        float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) else 0.0
    )
    return {
        "auc_pr": float(auc_pr),
        "auc_roc": float(auc_roc),
        "best_f1": float(f1[best_idx]),
        "best_threshold": best_threshold,
        "best_precision": float(precision[best_idx]),
        "best_recall": float(recall[best_idx]),
    }


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tslib-root",
        default=r"D:\projects\code_recur\SARAD\tmp\Time-Series-Library",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            r"D:\projects\code_recur\SARAD\tmp\Time-Series-Library\checkpoints"
            r"\anomaly_detection_SMAP_GDN_KANAD_SMAP_ftM_sl64_ll48_pl96_dm6_nh8_el2_dl1_"
            r"df2048_expand2_dc4_fc1_ebtimeF_dtTrue_test_0\checkpoint.pth"
        ),
    )
    parser.add_argument(
        "--output",
        default=r"D:\projects\code_recur\SARAD\output\analysis\kanad_smap_gdn_metrics.json",
    )
    parser.add_argument(
        "--root_path",
        default=r"D:\projects\code_recur\SARAD\tmp\Time-Series-Library\dataset\SMAP",
    )
    parser.add_argument("--task_name", default="anomaly_detection")
    parser.add_argument("--model", default="KANAD")
    parser.add_argument("--model_id", default="SMAP_GDN")
    parser.add_argument("--data", default="SMAP")
    parser.add_argument("--features", default="M")
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--enc_in", type=int, default=25)
    parser.add_argument("--c_out", type=int, default=25)
    parser.add_argument("--d_model", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--d_conv", type=int, default=4)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--embed", default="timeF")
    parser.add_argument("--distil", type=bool, default=True)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--train_epochs", type=int, default=20)
    parser.add_argument("--anomaly_ratio", type=float, default=1.0)
    parser.add_argument("--use_multi_gpu", action="store_true", default=False)
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu_type", default="cuda")
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--augmentation_ratio", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--freq", default="h")
    parser.add_argument("--target", default="OT")
    parser.add_argument("--seasonal_patterns", default="Monthly")
    parser.add_argument("--inverse", action="store_true", default=False)
    parser.add_argument("--mask_rate", type=float, default=0.25)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--activation", default="gelu")
    parser.add_argument("--channel_independence", type=int, default=1)
    parser.add_argument("--decomp_method", default="moving_avg")
    parser.add_argument("--use_norm", type=int, default=1)
    parser.add_argument("--down_sampling_layers", type=int, default=0)
    parser.add_argument("--down_sampling_window", type=int, default=1)
    parser.add_argument("--down_sampling_method", default=None)
    parser.add_argument("--seg_len", type=int, default=96)
    parser.add_argument("--itr", type=int, default=1)
    parser.add_argument("--des", default="test")
    parser.add_argument("--loss", default="MSE")
    parser.add_argument("--lradj", default="type1")
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument("--p_hidden_dims", nargs="+", type=int, default=[128, 128])
    parser.add_argument("--p_hidden_layers", type=int, default=2)
    parser.add_argument("--use_dtw", action="store_true", default=False)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--node_dim", type=int, default=10)
    parser.add_argument("--gcn_depth", type=int, default=2)
    parser.add_argument("--gcn_dropout", type=float, default=0.3)
    parser.add_argument("--propalpha", type=float, default=0.3)
    parser.add_argument("--conv_channel", type=int, default=32)
    parser.add_argument("--skip_channel", type=int, default=32)
    parser.add_argument("--individual", action="store_true", default=False)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.5)
    parser.add_argument("--pos", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = build_args()
    tslib_root = Path(args.tslib_root)
    sys.path.insert(0, str(tslib_root))

    from data_provider.data_factory import data_provider
    from models import KANAD

    device = torch.device("cpu")
    model = KANAD.Model(args).float().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    _, test_loader = data_provider(args, flag="test")
    criterion = torch.nn.MSELoss(reduction="none")

    all_scores = []
    all_labels = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.float().to(device)
            outputs = model(batch_x, None, None, None)
            score = torch.mean(criterion(batch_x, outputs), dim=-1)
            all_scores.append(score.detach().cpu().numpy())
            all_labels.append(batch_y.detach().cpu().numpy())

    scores = np.concatenate(all_scores, axis=0).reshape(-1)
    labels = np.concatenate(all_labels, axis=0).reshape(-1).astype(int)
    result = {
        "method": "KAN-AD",
        "dataset": "SMAP_GDN",
        "protocol": "raw_score_auc_pr_auc_roc_best_f1_without_adjustment",
        "num_scores": int(scores.shape[0]),
        "num_positive_labels": int(labels.sum()),
        "metrics": compute_metrics(labels, scores),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
