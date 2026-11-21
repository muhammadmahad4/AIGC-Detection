"""Score a predictions CSV (Kaggle format: ID,Predicted) against the TRAINING labels.

This is how we compare work locally: Kaggle has the test labels, we don't. Predict the images
of one fold of shared/folds/folds_v1.csv (trained on the other folds), then:

    python evaluation/score.py my_fold0_preds.csv                 # fold 0 (the default)
    python evaluation/score.py my_preds.csv --fold all            # every ID in the CSV
    python evaluation/score.py my_preds.csv --per-image worst.csv # save per-image scores

Run from the repo root (paths below are relative to it), or pass --labels / --folds.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metric import competition_score, image_score  # noqa: E402
from rle import rle_problems, rle_to_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", help="CSV with columns ID,Predicted")
    ap.add_argument("--labels", default="data/student_package_webp/train.csv")
    ap.add_argument("--folds", default="shared/folds/folds_v1.csv")
    ap.add_argument("--fold", default="0", help="fold number, or 'all' to score every ID in the CSV")
    ap.add_argument("--per-image", default=None, help="write per-image IoU/Recall to this CSV")
    a = ap.parse_args()

    preds = pd.read_csv(a.predictions, dtype={"ID": str, "Predicted": str}, keep_default_na=False)
    if list(preds.columns) != ["ID", "Predicted"]:
        sys.exit(f"Columns must be exactly ID,Predicted, got {list(preds.columns)}")
    labels = pd.read_csv(a.labels, dtype={"ID": str, "annotation": str})
    folds = pd.read_csv(a.folds, dtype={"ID": str})

    if a.fold == "all":
        ids = preds.ID
    else:
        ids = folds.loc[folds.fold == int(a.fold), "ID"]
        missing = sorted(set(ids) - set(preds.ID))
        if missing:
            sys.exit(f"{len(missing)} fold-{a.fold} images have no prediction, e.g. {missing[:5]}")
        extra = len(set(preds.ID) - set(ids))
        if extra:
            print(f"note: ignoring {extra} predictions for images outside fold {a.fold}")

    df = (pd.DataFrame({"ID": list(ids)})
          .merge(preds, on="ID", how="left")
          .merge(labels, on="ID", how="left")
          .merge(folds[["ID", "area_frac"]], on="ID", how="left"))
    if df.annotation.isna().any():
        sys.exit(f"IDs not in the training labels: {df.loc[df.annotation.isna(), 'ID'].tolist()[:5]}")

    rows = []
    for r in df.itertuples(index=False):
        problems = rle_problems(r.Predicted, r.height, r.width)
        if problems:
            sys.exit(f"{r.ID}: invalid RLE: {'; '.join(problems)}")
        iou, rec = image_score(rle_to_mask(r.Predicted, r.height, r.width),
                               rle_to_mask(r.annotation, r.height, r.width))
        rows.append({"ID": r.ID, "iou": iou, "recall": rec, "area_frac": r.area_frac,
                     "empty_pred": r.Predicted.strip() == ""})
    s = pd.DataFrame(rows)

    print(f"images scored : {len(s)}  (fold {a.fold})")
    print(f"SCORE         : {competition_score(s.iou, s.recall):.5f}   = 0.7 * mIoU + 0.3 * mRecall")
    print(f"mIoU          : {s.iou.mean():.5f}")
    print(f"mRecall       : {s.recall.mean():.5f}")
    print(f"empty preds   : {int(s.empty_pred.sum())}  (each scores 0: every true mask is non-empty)")

    bins = pd.cut(s.area_frac, [0, 0.01, 0.05, 0.2, 1.0], labels=["<1%", "1-5%", "5-20%", ">20%"])
    by_size = s.groupby(bins, observed=False).agg(n=("iou", "size"), mIoU=("iou", "mean"),
                                                  mRecall=("recall", "mean"))
    print("\nBy edited-area size (share of image that is edited):")
    print(by_size.round(4).to_string())

    worst = s.assign(score=0.7 * s.iou + 0.3 * s.recall).nsmallest(10, "score")
    print("\nWorst 10 images:")
    print(worst[["ID", "score", "iou", "recall", "area_frac"]].round(4).to_string(index=False))

    if a.per_image:
        s.to_csv(a.per_image, index=False)
        print(f"\nPer-image scores written to {a.per_image}")


if __name__ == "__main__":
    main()
