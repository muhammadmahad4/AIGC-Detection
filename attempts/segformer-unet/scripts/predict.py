"""Predict full-resolution masks with a trained run and write a Kaggle submission.

    # Kaggle submission for the 500 public test images
    uv run python scripts/predict.py --run-dir outputs/e001_segformer_b3_f0

    # Consistency check: re-score the run's validation fold through this same code path.
    # The score must match best.json; if it does not, the submission pipeline has a bug.
    uv run python scripts/predict.py --run-dir outputs/e001_segformer_b3_f0 --split val

Uses best.pth and the best threshold from best.json unless --threshold is given.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.data import load_image, normalize, read_train_csv  # noqa: E402
from aigc.infer import predict_prob  # noqa: E402
from aigc.jpegtrace import aux_maps  # noqa: E402
from aigc.metric import binarize, image_score  # noqa: E402
from aigc.models import build_model  # noqa: E402
from aigc.rle import mask_to_rle, rle_to_mask  # noqa: E402


def load_run(run_dir, device):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_model(cfg["model"], pretrained=False)
    state = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True)
    broken = [k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if broken:
        raise ValueError(f"best.pth has inf/NaN in {broken[:5]} (fp16 overflow). "
                         f"Rebuild it: python scripts/export_best.py --run-dir {run_dir}")
    model.load_state_dict(state)  # fp16 weights are cast to the model's fp32 parameters
    best = json.loads((run_dir / "best.json").read_text())
    meta = json.loads((run_dir / "meta.json").read_text())
    return cfg, model.to(device).eval(), best, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--data-dir", default=None, help="defaults to the run's data.data_dir")
    ap.add_argument("--threshold", type=float, default=None, help="defaults to best.json best_thr")
    ap.add_argument("--hflip-tta", action="store_true")
    ap.add_argument("--tta8", action="store_true",
                    help="average all 8 flips/rotations (~4x slower than --hflip-tta; use sbatch --time=01:30:00)")
    ap.add_argument("--out", default=None, help="defaults to <run-dir>/submission.csv")
    ap.add_argument("--save-probs", default=None, help="folder for 8-bit PNG probability maps")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (debugging)")
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    cfg, model, best, meta = load_run(run_dir, device)
    data_dir = Path(a.data_dir or cfg["data"]["data_dir"])
    thr = a.threshold if a.threshold is not None else best["best_thr"]
    vcfg = cfg["val"]

    if a.split == "test":
        image_dir = data_dir / "test" / "images"
        df = pd.read_csv(data_dir / "sample_submission.csv", dtype={"ID": str})
    else:
        image_dir = data_dir / "train" / "images"
        folds = pd.read_csv(cfg["data"]["folds_csv"], dtype={"ID": str})
        df = read_train_csv(data_dir).merge(folds[["ID", "fold"]], on="ID")
        df = df[df.fold == meta["fold"]]
    if a.limit:
        df = df.iloc[: a.limit]
    if a.save_probs:
        Path(a.save_probs).mkdir(parents=True, exist_ok=True)

    print(f"run={run_dir.name} split={a.split} images={len(df)} threshold={thr} "
          f"hflip_tta={a.hflip_tta} tta8={a.tta8} device={device}", flush=True)

    rows, scores, t0 = [], [], time.time()
    for k, row in enumerate(df.itertuples(index=False), 1):
        img = load_image(image_dir / f"{row.ID}.webp")
        h, w = img.shape[:2]
        if cfg["data"].get("aux"):   # E015: JPEG-trace maps, computed exactly as for the training cache
            img = np.concatenate([img, aux_maps(img)], axis=-1)
        x = normalize(img)[None].to(device)
        prob = predict_prob(model, x, tile=vcfg["tile"], overlap=vcfg["overlap"],
                            batch_size=vcfg["batch_size"], hflip_tta=a.hflip_tta, amp_dtype=amp,
                            tta8=a.tta8)
        mask = binarize(prob, thr).cpu().numpy().astype(np.uint8)
        if mask.shape != (h, w):
            raise ValueError(f"{row.ID}: mask {mask.shape} != image {(h, w)}")
        if a.save_probs:
            Image.fromarray((prob * 255).round().byte().cpu().numpy()).save(
                Path(a.save_probs) / f"{row.ID}.png")

        if a.split == "test":
            rows.append({"ID": row.ID, "Predicted": mask_to_rle(mask)})
        else:
            scores.append(image_score(mask, rle_to_mask(row.annotation, h, w)))
        if k == 1 or k % 100 == 0 or k == len(df):
            print(f"{k}/{len(df)}  {time.time() - t0:.0f}s", flush=True)

    if a.split == "test":
        sub = pd.DataFrame(rows, columns=["ID", "Predicted"])
        empty = int((sub.Predicted == "").sum())
        out = Path(a.out or run_dir / "submission.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out, index=False)
        print(f"Wrote {out}: {len(sub)} rows, {empty} empty masks")
    else:
        s = np.array(scores)
        score = 0.7 * s[:, 0].mean() + 0.3 * s[:, 1].mean()
        print(f"val score={score:.5f} mIoU={s[:, 0].mean():.5f} mRecall={s[:, 1].mean():.5f} "
              f"(best.json score@best={best['score@best']:.5f})")


if __name__ == "__main__":
    main()
