import subprocess
import sys


def main():
    root = r"D:\projects\code_recur\SARAD\tmp\Time-Series-Library"
    cmd = [
        sys.executable,
        "run.py",
        "--task_name", "anomaly_detection",
        "--is_training", "1",
        "--root_path", "./dataset/SMAP",
        "--model_id", "SMAP_GDN",
        "--model", "KANAD",
        "--data", "SMAP",
        "--features", "M",
        "--seq_len", "64",
        "--d_model", "6",
        "--enc_in", "25",
        "--c_out", "25",
        "--anomaly_ratio", "1",
        "--learning_rate", "0.01",
        "--batch_size", "128",
        "--num_workers", "0",
        "--patience", "5",
        "--train_epochs", "20",
        "--no_use_gpu",
    ]
    completed = subprocess.run(cmd, cwd=root)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
