"""Survey all train + public test images: near-duplicate "sibling" images and basic statistics.

Why: if several training images are edits of the same source photo, a random fold split puts
siblings on both sides, the model partly memorises the photo, and the validation score is
inflated. Test images come from other photos, so Kaggle scores lower. This script finds siblings
with perceptual hashes and also records size / colour statistics to compare train vs test.

    python evaluation/analysis/image_survey.py --zip docs/CS4487_course_project_trainingset_webp.zip --out <dir>
    python evaluation/analysis/image_survey.py --images-dir data/student_package_webp --out <dir>

Needs: numpy, pandas, pillow, scipy. Writes <out>/image_stats.csv and <out>/similar_pairs.csv.
"""

import argparse
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

PREFIX = "student_package_webp/"
_zip = None


def _open(source, name):
    global _zip
    if source.endswith(".zip"):
        if _zip is None:
            _zip = zipfile.ZipFile(source)
        data = _zip.read(PREFIX + name)
        return Image.open(io.BytesIO(data)), len(data)
    path = Path(source) / name
    return Image.open(path), path.stat().st_size


def _phash(gray32):
    """64-bit perceptual hash: low-frequency DCT coefficients above their median."""
    d = dctn(gray32.astype(np.float64), norm="ortho")[:8, :8].ravel()[1:]   # drop DC term
    bits = d > np.median(d)
    return int("".join("1" if b else "0" for b in bits) + "0", 2)


def survey_one(args):
    source, split, image_id = args
    im, nbytes = _open(source, f"{split}/images/{image_id}.webp")
    with im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        small = rgb.reduce(max(1, min(w, h) // 256))          # fast box downscale before stats
        arr = np.asarray(small, dtype=np.float32) / 255.0
        hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
        g32 = np.asarray(small.convert("L").resize((32, 32), Image.LANCZOS))
        g16 = np.asarray(small.convert("L").resize((16, 16), Image.LANCZOS), dtype=np.uint8)
    return {
        "split": split, "ID": image_id, "width": w, "height": h,
        "megapixels": round(w * h / 1e6, 3), "bytes_per_pixel": round(nbytes / (w * h), 4),
        "brightness": round(float(arr.mean()), 4), "contrast": round(float(arr.std()), 4),
        "saturation": round(float(hsv[..., 1].mean()), 4),
        "phash": _phash(g32), "thumb": g16.tobytes().hex(),
    }


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", help="the course dataset zip")
    src.add_argument("--images-dir", help="the extracted student_package_webp folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-distance", type=int, default=12, help="report pairs within this many differing hash bits")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    source = a.zip or a.images_dir
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.zip:
        z = zipfile.ZipFile(a.zip)
        train = pd.read_csv(io.BytesIO(z.read(PREFIX + "train.csv")), dtype={"ID": str})
        test = pd.read_csv(io.BytesIO(z.read(PREFIX + "test.csv")), dtype={"ID": str})
    else:
        train = pd.read_csv(Path(source) / "train.csv", dtype={"ID": str})
        test = pd.read_csv(Path(source) / "test.csv", dtype={"ID": str})

    jobs = [(source, "train", i) for i in train.ID] + [(source, "test", i) for i in test.ID]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(survey_one, jobs, chunksize=16), 1):
            rows.append(r)
            if k % 500 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)}", flush=True)
    stats = pd.DataFrame(rows)
    stats.drop(columns=["thumb"]).to_csv(out / "image_stats.csv", index=False)

    # All pairs within max-distance bits (5,500^2 / 2 = 15M pairs, vectorised per row).
    h = np.array([np.uint64(x) for x in stats.phash], dtype=np.uint64)
    pairs = []
    for i in range(len(h) - 1):
        d = np.bitwise_count(h[i] ^ h[i + 1:])
        for j in np.flatnonzero(d <= a.max_distance) + i + 1:
            pairs.append((i, int(j), int(d[j - i - 1])))

    thumbs = [np.frombuffer(bytes.fromhex(t), dtype=np.uint8).astype(np.float32) for t in stats.thumb]
    recs = []
    for i, j, d in pairs:
        a_, b_ = stats.iloc[i], stats.iloc[j]
        recs.append({"id_a": a_.ID, "split_a": a_.split, "id_b": b_.ID, "split_b": b_.split,
                     "hash_distance": d, "same_size": (a_.width, a_.height) == (b_.width, b_.height),
                     "thumb_mean_abs_diff": round(float(np.abs(thumbs[i] - thumbs[j]).mean()), 2)})
    pd.DataFrame(recs).to_csv(out / "similar_pairs.csv", index=False)
    print(f"Wrote {out / 'image_stats.csv'} and {out / 'similar_pairs.csv'} ({len(recs)} pairs)")


if __name__ == "__main__":
    main()
