"""Tune post-processing on saved validation probability maps, then apply it to the test maps.

Post-processing = threshold + drop small extra regions. A predicted region is dropped when it is
smaller than `min_rel` x the largest predicted region in that image (the largest is always kept,
so a mask is never empty). Why: on the test set E001 predicts more fragmented, larger masks than on
validation, while true masks are concentrated in one main region (87% of training images have
>=95% of edited pixels in their largest region). Small extra regions are probably false.

Needs saved probability maps (predict.py --save-probs ...; see analyze_probs.py). CPU only:

    uv run python scripts/postprocess.py --run-dir outputs/e001_segformer_b3_f0 \
        --out ../../outbox/2026-11-22_omer_e001_segformer_b3_pp.csv

Prints a table of validation scores for every (threshold, min_rel) pair, picks the best, and
writes a test submission with it. The (thr, min_rel=0) column is plain thresholding (no cleanup).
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

from aigc.rle import mask_to_rle, rle_to_mask  # noqa: E402

THRESHOLDS = [0.3, 0.4, 0.5, 0.6]
MIN_RELS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]   # 1.0 = keep only the largest region
EIGHT = np.ones((3, 3), dtype=bool)                       # diagonal pixels count as connected


def load_prob(path):
    return np.asarray(Image.open(path), dtype=np.float32) / 255.0


def components(prob, thr):
    """Label connected regions of the thresholded map. Falls back like predict.py if empty."""
    pred = prob >= thr
    if not pred.any():
        pred = prob >= prob.max() * 0.5
    lab, n = ndimage.label(pred, structure=EIGHT)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return lab, sizes


def apply(prob, thr, min_rel):
    lab, sizes = components(prob, thr)
    keep = np.flatnonzero(sizes >= min_rel * sizes.max()) + 1
    return np.isin(lab, keep).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--val-probs", default=None, help="default <run-dir>/probs_val")
    ap.add_argument("--test-probs", default=None, help="default <run-dir>/probs_test")
    ap.add_argument("--out", default=None, help="test submission CSV, default <run-dir>/submission_pp.csv")
    ap.add_argument("--limit", type=int, default=None, help="first N validation images only (debugging)")
    ap.add_argument("--thr", type=float, default=None,
                    help="force this threshold for the test CSV instead of the validation best")
    ap.add_argument("--min-rel", type=float, default=None,
                    help="force this min_rel for the test CSV instead of the validation best (Kaggle probe)")
    a = ap.parse_args()

    run = Path(a.run_dir)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    labels = pd.read_csv(Path(cfg["data"]["data_dir"]) / "train.csv",
                         dtype={"ID": str, "annotation": str}).set_index("ID")
    val_files = sorted(Path(a.val_probs or run / "probs_val").glob("*.png"))[: a.limit]
    print(f"validation maps: {len(val_files)}", flush=True)

    # iou[t, m, i], rec[t, m, i]: computed from per-region overlap counts, no mask rebuilding.
    iou = np.zeros((len(THRESHOLDS), len(MIN_RELS), len(val_files)))
    rec = np.zeros_like(iou)
    for i, f in enumerate(val_files):
        prob = load_prob(f)
        r = labels.loc[f.stem]
        gt = rle_to_mask(r.annotation, r.height, r.width).astype(bool)
        g = gt.sum()
        for t, thr in enumerate(THRESHOLDS):
            lab, sizes = components(prob, thr)
            tp_per = np.bincount(lab.ravel(), weights=gt.ravel(), minlength=len(sizes) + 1)[1:]
            for m, min_rel in enumerate(MIN_RELS):
                keep = sizes >= min_rel * sizes.max()
                tp, p = tp_per[keep].sum(), sizes[keep].sum()
                iou[t, m, i] = tp / (p + g - tp) if (p + g - tp) else 1.0
                rec[t, m, i] = tp / g if g else (1.0 if p == 0 else 0.0)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(val_files)}", flush=True)

    score = 0.7 * iou.mean(2) + 0.3 * rec.mean(2)
    table = pd.DataFrame(score, index=[f"thr {t}" for t in THRESHOLDS],
                         columns=[f"min_rel {m}" for m in MIN_RELS])
    print("\nValidation score (rows: threshold, columns: drop regions smaller than min_rel x largest):")
    print(table.round(5).to_string())

    best_thr = json.loads((run / "best.json").read_text())["best_thr"]
    t0 = THRESHOLDS.index(best_thr) if best_thr in THRESHOLDS else 1
    t, m = np.unravel_index(score.argmax(), score.shape)
    thr, min_rel = THRESHOLDS[t], MIN_RELS[m]
    print(f"\nBaseline (thr {THRESHOLDS[t0]}, no cleanup): {score[t0, 0]:.5f}")
    print(f"Best: thr {thr}, min_rel {min_rel}: {score[t, m]:.5f}  "
          f"(mIoU {iou[t, m].mean():.5f}, mRecall {rec[t, m].mean():.5f}, gain {score[t, m] - score[t0, 0]:+.5f})")
    changed = (np.abs(iou[t, m] - iou[t0, 0]) > 1e-9).sum()
    print(f"Images whose score changed vs baseline: {changed} of {len(val_files)}")
    if a.thr is not None or a.min_rel is not None:
        thr = a.thr if a.thr is not None else thr
        min_rel = a.min_rel if a.min_rel is not None else min_rel
        if thr in THRESHOLDS and min_rel in MIN_RELS:
            fs = score[THRESHOLDS.index(thr), MIN_RELS.index(min_rel)]
            print(f"Forced for the test CSV: thr {thr}, min_rel {min_rel} (validation {fs:.5f}, "
                  f"{fs - score[t0, 0]:+.5f} vs baseline)")
        else:
            print(f"Forced for the test CSV: thr {thr}, min_rel {min_rel} (not in the validation grid)")

    test_files = sorted(Path(a.test_probs or run / "probs_test").glob("*.png"))
    if not test_files:
        print("No test maps found; skipping the submission.")
        return
    rows, n_dropped = [], 0
    for f in test_files:
        prob = load_prob(f)
        mask = apply(prob, thr, min_rel)
        n_dropped += int(mask.sum() < apply(prob, thr, 0.0).sum())
        rows.append({"ID": f.stem, "Predicted": mask_to_rle(mask)})
    out = Path(a.out or run / "submission_pp.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["ID", "Predicted"]).to_csv(out, index=False)
    print(f"\nTest: {len(rows)} images, cleanup removed regions in {n_dropped}. Wrote {out}")
    print("Check it before uploading: python ../../evaluation/check_submission.py "
          f"{out} --sample ../../data/student_package_webp/sample_submission.csv")


if __name__ == "__main__":
    main()
