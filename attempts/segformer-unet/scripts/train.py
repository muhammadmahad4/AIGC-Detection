"""Train one fold. Re-running the same command resumes from <out>/<run>/last.pt.
Run from attempts/segformer-unet.

    uv run python scripts/train.py --config configs/e001_segformer_b3.yaml --fold 0

Exit code 0: finished. Exit code 3: time budget reached, run again to resume.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.config import load_config  # noqa: E402
from aigc.train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0, help="-1: train on all labelled photos, no validation")
    ap.add_argument("--run-name", default=None, help="defaults to <config stem>_f<fold> (_all for fold -1)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--data-dir", default=None, help="override data.data_dir")
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="save and exit with code 3 before this many minutes elapse")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data"]["data_dir"] = a.data_dir
    run = a.run_name or f"{Path(a.config).stem}_{'all' if a.fold < 0 else f'f{a.fold}'}"
    sys.exit(train(cfg, a.fold, Path(a.out) / run, a.time_budget_min))


if __name__ == "__main__":
    main()
