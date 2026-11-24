"""Turn a trained run's test probability maps into pseudo-labels for training (E008).

The public test images come from the two editors of the hidden test set (Grok, Step1X), which the
training set may not contain. Training on the model's own confident predictions for them lets the
next model learn those editors' traces.

    # 1. probability maps of the 500 public test images (from the teacher run)
    sbatch scripts/slurm_predict.sh --run-dir outputs/e007_unet_lovasz_b5_long_f0 --hflip-tta \
        --save-probs outputs/e007_unet_lovasz_b5_long_f0/probs_test --out ../../outbox/<name>.csv
    # 2. pseudo-labels (login node, CPU, ~2 min)
    uv run python scripts/make_pseudo.py --probs-dir outputs/e007_unet_lovasz_b5_long_f0/probs_test \
        --threshold 0.4 --out outputs/pseudo/e007_test_pseudo.csv

Each mask uses the same rule as the submission (threshold, never empty). Images whose prediction is
least crisp are dropped: confidence = pixels with p >= 0.9 / pixels with p > 0.1, so 1.0 means
every candidate pixel is confidently edited; we keep the most confident --keep-frac of images.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.rle import mask_to_rle  # noqa: E402


def pseudo_label(prob_u8, threshold):
    """uint8 probability map (0-255) -> (mask uint8, confidence in [0, 1])."""
    p = prob_u8.astype(np.float32) / 255.0
    mask = p >= threshold
    if not mask.any():                       # never-empty rule, as in aigc.metric.binarize
        mask = p >= p.max() * 0.5
    candidate = int((p > 0.1).sum())
    confident = int((p >= 0.9).sum())
    conf = confident / candidate if candidate else 0.0
    return mask.astype(np.uint8), conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-dir", required=True, help="folder of <ID>.png from predict.py --save-probs")
    ap.add_argument("--threshold", type=float, required=True, help="the teacher run's best_thr")
    ap.add_argument("--keep-frac", type=float, default=0.8, help="keep this share of most confident images")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = sorted(Path(a.probs_dir).glob("*.png"))
    if not files:
        sys.exit(f"No PNGs in {a.probs_dir}")
    rows = []
    for f in files:
        with Image.open(f) as im:
            prob = np.asarray(im)
        mask, conf = pseudo_label(prob, a.threshold)
        h, w = mask.shape
        rows.append({"ID": f.stem, "annotation": mask_to_rle(mask), "height": h, "width": w,
                     "area_frac": round(float(mask.mean()), 5), "confidence": round(conf, 4)})
    df = pd.DataFrame(rows).sort_values("confidence", ascending=False)
    n_keep = int(round(len(df) * a.keep_frac))
    kept = df.iloc[:n_keep]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out, index=False)
    df.to_csv(out.with_name(out.stem + "_all.csv"), index=False)   # every image, for inspection
    q = df.confidence.quantile([0.1, 0.25, 0.5, 0.75]).round(3).tolist()
    print(f"{len(df)} probability maps, threshold {a.threshold}")
    print(f"confidence quantiles 10/25/50/75%: {q}")
    print(f"kept {len(kept)} images (confidence >= {kept.confidence.min():.3f}), "
          f"median edit area {kept.area_frac.median():.3%}")
    print(f"wrote {out} (and {out.stem}_all.csv with all images)")


if __name__ == "__main__":
    main()
