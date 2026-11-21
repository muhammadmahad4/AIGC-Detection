"""Write the shared folds file. Run once; the output is committed to git and used by everyone.

    uv run python scripts/make_folds.py --train-csv ../../data/student_package_webp/train.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.folds import make_folds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", default="../../shared/folds/folds_v1.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.train_csv, dtype={"ID": str, "annotation": str})
    folds = make_folds(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(a.out, index=False)
    print(folds.groupby("fold").area_frac.describe()[["count", "mean", "50%"]])
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
