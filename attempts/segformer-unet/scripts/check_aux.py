"""Check the JPEG-trace maps on real training images before E015 trains on them (login node, CPU, ~2 min).

    uv run --frozen python scripts/check_aux.py --n 40
    # test photos (Grok / Step1X), using a submission's predicted masks in place of ground truth:
    uv run --frozen python scripts/check_aux.py --n 40 --masks-csv ../../submissions/<best>.csv

For each image: does it keep a JPEG trace, and do the two maps separate edited from untouched pixels?
A working lattice map is high (~0.9) outside the edit and ~0.5 or lower inside it; a working colour-table
map is ~1.0 outside and clearly lower inside.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.data import load_image, read_train_csv  # noqa: E402
from aigc.jpegtrace import colour_table_map, lattice_map  # noqa: E402
from aigc.rle import rle_to_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../../data/student_package_webp")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--masks-csv", default=None,
                    help="check public test photos, with this submission's masks standing in for ground truth")
    a = ap.parse_args()
    if a.masks_csv:
        import pandas as pd
        sub = pd.read_csv(a.masks_csv, dtype={"ID": str, "Predicted": str})
        sizes = pd.read_csv(Path(a.data_dir) / "test.csv", dtype={"ID": str})[["ID", "height", "width"]]
        df = sub.merge(sizes, on="ID").rename(columns={"Predicted": "annotation"}).sample(a.n, random_state=0)
        folder = "test"
    else:
        df = read_train_csv(a.data_dir).sample(a.n, random_state=0)
        folder = "train"
    rows, t0 = [], time.time()
    for r in df.itertuples():
        img = load_image(Path(a.data_dir) / folder / "images" / f"{r.ID}.webp")
        m = rle_to_mask(r.annotation, r.height, r.width).astype(bool)
        lat, tab = lattice_map(img), colour_table_map(img)
        trace = not np.allclose(lat, 0.5)
        rows.append((trace, lat[~m].mean(), lat[m].mean(), tab[~m].mean(), tab[m].mean()))
        print(f"{r.ID} {img.shape[1]}x{img.shape[0]} trace={'yes' if trace else 'no '} "
              f"lattice out {lat[~m].mean():.2f} in {lat[m].mean():.2f} | "
              f"table out {tab[~m].mean():.2f} in {tab[m].mean():.2f}", flush=True)
    t = np.array(rows, dtype=float)
    k = t[:, 0] == 1
    print(f"\n{len(t)} images in {time.time() - t0:.0f}s; JPEG trace found in {int(k.sum())} ({k.mean():.0%})")
    if k.any():
        print(f"lattice (images with a trace): outside {t[k, 1].mean():.3f}  inside {t[k, 2].mean():.3f}")
    print(f"colour table (all images):       outside {t[:, 3].mean():.3f}  inside {t[:, 4].mean():.3f}")


if __name__ == "__main__":
    main()
