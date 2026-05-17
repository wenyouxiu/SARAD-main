import argparse
from pathlib import Path

import pandas as pd


def build_long_df(train_csv: Path, test_csv: Path, label_csv: Path) -> tuple[pd.DataFrame, int]:
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    labels = pd.read_csv(label_csv)

    # PSM format in this workspace: first col is timestamp-like index, remaining cols are features.
    feature_cols = list(train.columns[1:])
    train_len = len(train)

    # Match SARAD's loader behavior: missing numeric values are filled with 0.
    train[feature_cols] = train[feature_cols].fillna(0)
    test[feature_cols] = test[feature_cols].fillna(0)

    # Build a single sequence so TAB/CATCH can split by train_lens.
    test_with_label = test.copy()
    test_with_label["label"] = labels.iloc[:, 1].astype(int).values
    train_with_label = train.copy()
    train_with_label["label"] = 0

    full = pd.concat([train_with_label, test_with_label], axis=0, ignore_index=True)
    full = full[feature_cols + ["label"]]

    rows = []
    for col in feature_cols + ["label"]:
        rows.append(
            pd.DataFrame(
                {
                    "data": full[col].values,
                    "cols": col,
                }
            )
        )
    long_df = pd.concat(rows, axis=0, ignore_index=True)
    return long_df, train_len


def ensure_meta(meta_path: Path, file_name: str, train_len: int, total_len: int) -> None:
    columns = [
        "file_name",
        "freq",
        "if_univariate",
        "size",
        "length",
        "train_lens",
        "trend",
        "seasonal",
        "stationary",
        "transition",
        "shifting",
        "correlation",
    ]

    if meta_path.exists():
        meta = pd.read_csv(meta_path)
    else:
        meta = pd.DataFrame(columns=columns)

    meta = meta[meta["file_name"] != file_name] if not meta.empty else meta
    row = pd.DataFrame(
        [
            {
                "file_name": file_name,
                "freq": "other",
                "if_univariate": False,
                "size": "large",
                "length": total_len,
                "train_lens": train_len,
                "trend": "",
                "seasonal": "",
                "stationary": "",
                "transition": "",
                "shifting": "",
                "correlation": "",
            }
        ]
    )
    meta = pd.concat([meta, row], ignore_index=True)
    meta.to_csv(meta_path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sarad-data-dir", required=True)
    parser.add_argument("--tab-root", required=True)
    parser.add_argument("--output-name", default="PSM.csv")
    args = parser.parse_args()

    sarad_data_dir = Path(args.sarad_data_dir)
    tab_root = Path(args.tab_root)
    out_dir = tab_root / "dataset" / "anomaly_detect" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = tab_root / "dataset" / "anomaly_detect" / "DETECT_META.csv"
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    long_df, train_len = build_long_df(
        sarad_data_dir / "train.csv",
        sarad_data_dir / "test.csv",
        sarad_data_dir / "test_label.csv",
    )
    out_file = out_dir / args.output_name
    long_df.to_csv(out_file, index=False)
    ensure_meta(meta_path, args.output_name, train_len, train_len + len(pd.read_csv(sarad_data_dir / "test.csv")))

    print(
        {
            "output_file": str(out_file),
            "meta_file": str(meta_path),
            "train_len": train_len,
            "total_len": train_len + len(pd.read_csv(sarad_data_dir / "test.csv")),
            "rows_written": len(long_df),
        }
    )


if __name__ == "__main__":
    main()
