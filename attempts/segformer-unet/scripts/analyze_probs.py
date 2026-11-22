"""Compare a model's probability maps on validation vs test images (gap diagnosis).

First save probability maps with predict.py (8-bit PNGs, one per image):
    sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0 --split val  --save-probs outputs/e001_segformer_b3_f0/probs_val
    sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0 --split test --save-probs outputs/e001_segformer_b3_f0/probs_test
Then (CPU only, a few minutes; fine on the login node):
    uv run python scripts/analyze_probs.py --run-dir outputs/e001_segformer_b3_f0

Per image it measures how confident and how large the prediction is. If test images look very
different from validation images on these measures, the model is unsure on test images.
For validation images it also shows which measures go with low scores.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.metric import image_score  # noqa: E402
from aigc.rle import rle_to_mask  # noqa: E402


def measure(prob, thr):
    pred = prob >= thr
    fallback = not pred.any()
    if fallback:
        pred = prob >= prob.max() * 0.5
    cand = prob >= 0.2
    small = pred[::4, ::4]
    return pred, {
        "max_prob": float(prob.max()),
        "pred_area_frac": float(pred.mean()),
        "fallback": fallback,
        "mean_prob_in_pred": float(prob[pred].mean()),
        "uncertain_ratio": float(((prob >= 0.2) & (prob < 0.8)).sum() / max(1, cand.sum())),
        "n_blobs": int(ndimage.label(small)[1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--val-probs", default=None, help="default <run-dir>/probs_val")
    ap.add_argument("--test-probs", default=None, help="default <run-dir>/probs_test")
    ap.add_argument("--threshold", type=float, default=None, help="default best.json best_thr")
    a = ap.parse_args()

    run = Path(a.run_dir)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    thr = a.threshold if a.threshold is not None else json.loads((run / "best.json").read_text())["best_thr"]
    labels = pd.read_csv(Path(cfg["data"]["data_dir"]) / "train.csv",
                         dtype={"ID": str, "annotation": str}).set_index("ID")

    rows = []
    for split, folder in [("val", a.val_probs or run / "probs_val"), ("test", a.test_probs or run / "probs_test")]:
        files = sorted(Path(folder).glob("*.png"))
        print(f"{split}: {len(files)} probability maps in {folder}", flush=True)
        for k, f in enumerate(files, 1):
            prob = np.asarray(Image.open(f), dtype=np.float32) / 255.0
            pred, m = measure(prob, thr)
            m.update({"split": split, "ID": f.stem})
            if split == "val":
                r = labels.loc[f.stem]
                gt = rle_to_mask(r.annotation, r.height, r.width)
                m["iou"], m["recall"] = image_score(pred, gt)
                m["score"] = 0.7 * m["iou"] + 0.3 * m["recall"]
                m["gt_area_frac"] = float(gt.mean())
            rows.append(m)
            if k % 250 == 0:
                print(f"  {k}/{len(files)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(run / "prob_analysis.csv", index=False)
    cols = ["max_prob", "mean_prob_in_pred", "uncertain_ratio", "pred_area_frac", "n_blobs", "fallback"]

    print(f"\nThreshold {thr}. Medians (fallback = share of images where nothing passed the threshold):")
    summary = df.groupby("split")[cols].median()
    summary["fallback"] = df.groupby("split")["fallback"].mean()
    print(summary.round(4).T.to_string())

    print("\nShare of images with low confidence:")
    for name, cond in [("max_prob < 0.8", df.max_prob < 0.8), ("mean_prob_in_pred < 0.7", df.mean_prob_in_pred < 0.7),
                       ("uncertain_ratio > 0.5", df.uncertain_ratio > 0.5), ("n_blobs > 5", df.n_blobs > 5)]:
        print(f"  {name:26s} " + "  ".join(f"{s}={cond[df.split == s].mean():.3f}" for s in ["val", "test"]))

    val = df[df.split == "val"]
    print(f"\nValidation score {0.7 * val.iou.mean() + 0.3 * val.recall.mean():.5f}. "
          "Correlation of each measure with the per-image score (validation):")
    print(val[cols[:-1] + ["gt_area_frac"]].corrwith(val.score).round(3).to_string())

    print("\nValidation score by confidence bucket (mean_prob_in_pred), with how many test images fall in each:")
    bins = [0, 0.6, 0.7, 0.8, 0.9, 1.0]
    vb = pd.cut(val.mean_prob_in_pred, bins)
    tb = pd.cut(df[df.split == "test"].mean_prob_in_pred, bins)
    table = pd.DataFrame({"val_n": vb.value_counts(sort=False), "val_score": val.groupby(vb, observed=False).score.mean(),
                          "test_n": tb.value_counts(sort=False)})
    table["expected_test_contribution"] = table.val_score * table.test_n / max(1, table.test_n.sum())
    print(table.round(4).to_string())
    print(f"Test score expected if test images behaved like validation images of the same confidence: "
          f"{table.expected_test_contribution.sum():.4f} (Kaggle public was 0.94034)")
    print(f"\nPer-image table: {run / 'prob_analysis.csv'}")


if __name__ == "__main__":
    main()
