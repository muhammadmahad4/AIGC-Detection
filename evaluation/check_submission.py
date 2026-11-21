"""Check a Kaggle submission CSV before uploading it.

    python evaluation/check_submission.py submissions/2026-11-21_omer_e001_segformer_b3.csv

Checks: columns are exactly ID,Predicted; IDs keep their leading zeros and match the 500
public test images exactly; every RLE is valid for that image's size; no empty masks
(every image in this competition is edited, so an empty mask scores 0).
Exit code 0 = OK to upload, 1 = problems found.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rle import rle_problems  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission")
    ap.add_argument("--sample", default="data/student_package_webp/sample_submission.csv",
                    help="official sample submission (has ID, height, width)")
    a = ap.parse_args()

    sub = pd.read_csv(a.submission, dtype=str, keep_default_na=False)
    ref = pd.read_csv(a.sample, dtype={"ID": str})
    errors, warnings = [], []

    if list(sub.columns) != ["ID", "Predicted"]:
        errors.append(f"columns must be exactly ID,Predicted, got {list(sub.columns)}")
    else:
        if sub.ID.duplicated().any():
            errors.append(f"duplicate IDs: {sub.ID[sub.ID.duplicated()].tolist()[:5]}")
        missing = sorted(set(ref.ID) - set(sub.ID))
        extra = sorted(set(sub.ID) - set(ref.ID))
        if missing:
            errors.append(f"{len(missing)} test IDs missing, e.g. {missing[:5]} "
                          "(lost leading zeros? read IDs as strings)")
        if extra:
            errors.append(f"{len(extra)} IDs not in the test set, e.g. {extra[:5]}")

        sizes = ref.set_index("ID")[["height", "width"]]
        bad = 0
        for r in sub.itertuples(index=False):
            if r.ID not in sizes.index:
                continue
            h, w = sizes.loc[r.ID]
            problems = rle_problems(r.Predicted, h, w)
            if problems:
                bad += 1
                if bad <= 5:
                    errors.append(f"{r.ID}: {'; '.join(problems)}")
        if bad > 5:
            errors.append(f"... {bad} invalid RLE rows in total")

        empty = int((sub.Predicted.str.strip() == "").sum())
        if empty:
            warnings.append(f"{empty} empty masks: each scores 0, since every image has an edit")

    print(f"{a.submission}: {len(sub)} rows")
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    if errors:
        sys.exit(1)
    print("OK to upload.")


if __name__ == "__main__":
    main()
