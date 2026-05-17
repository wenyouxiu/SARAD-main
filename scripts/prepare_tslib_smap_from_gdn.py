from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    src_dir = Path(r"D:\projects\diffusion_forecasting\GDN_official\data\smap")
    dst_dir = Path(r"D:\projects\code_recur\SARAD\tmp\Time-Series-Library\dataset\SMAP")
    dst_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(src_dir / "train.csv")
    test_df = pd.read_csv(src_dir / "test.csv")

    train = train_df.iloc[:, 1:].to_numpy(dtype=np.float32)
    test = test_df.iloc[:, 1:-1].to_numpy(dtype=np.float32)
    label = test_df.iloc[:, -1].to_numpy(dtype=np.float32)

    np.save(dst_dir / "SMAP_train.npy", train)
    np.save(dst_dir / "SMAP_test.npy", test)
    np.save(dst_dir / "SMAP_test_label.npy", label)

    print(
        {
            "train_shape": tuple(train.shape),
            "test_shape": tuple(test.shape),
            "label_shape": tuple(label.shape),
            "output_dir": str(dst_dir),
        }
    )


if __name__ == "__main__":
    main()
