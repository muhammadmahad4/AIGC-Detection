"""Template: a PyTorch training loop that survives the HPC's 2-hour job limit.

Copy into your attempt (e.g. attempts/<name>/train.py) and replace the parts marked TODO.
It runs as-is with a toy model, so you can test the save/resume behaviour first:

    python train.py --run-dir outputs/test --epochs 5 --time-budget-min 0.05   # stops early, exit 3
    python train.py --run-dir outputs/test --epochs 5                          # resumes, exit 0

The pattern:
  1. After every epoch, save EVERYTHING needed to continue (model, optimizer, scheduler,
     epoch, best score) to <run-dir>/last.pt. Save to a temp file, then rename, so a job
     killed mid-save never leaves a corrupt checkpoint.
  2. On start, if <run-dir>/last.pt exists, load it and continue from the next epoch.
  3. Before each epoch, if the next epoch would not finish within --time-budget-min,
     exit with code 3. The Slurm template resubmits the job when it sees exit code 3.
  4. Save the best model separately (best.pth) as a plain state_dict: that file is what
     predictions, submissions and the final model.pth use.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

EXIT_RESUME = 3   # the Slurm template resubmits on this code
DATA_DIR = Path.home() / "AIGC-Detection" / "data" / "student_package_webp"   # dataset on the HPC
FOLDS_CSV = Path(__file__).resolve().parents[2] / "evaluation" / "folds_v1.csv"  # if this file sits in attempts/<name>/


def build_model():
    # TODO: your real model.
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 1))


def train_one_epoch(model, opt, device):
    # TODO: loop over your DataLoader. Toy version: random tensors.
    model.train()
    x = torch.randn(4, 3, 64, 64, device=device)
    y = (torch.rand(4, 1, 64, 64, device=device) > 0.9).float()
    loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


def validate(model, device):
    # TODO: predict fold 0 of evaluation/folds_v1.csv and compute the competition score.
    return float(torch.rand(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="exit with code 3 before this many minutes; use ~110 for a 2-hour job")
    a = ap.parse_args()

    run_dir = Path(a.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    start_epoch, best = 0, -1.0

    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)  # load on CPU, then copy into the model
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed from epoch {ck['epoch']} (best {best:.4f})", flush=True)

    epoch_time = None
    for epoch in range(start_epoch, a.epochs):
        if a.time_budget_min and epoch_time is not None:
            if (time.time() - t_start) + epoch_time + 60 > a.time_budget_min * 60:
                print(f"Time budget reached before epoch {epoch}; exiting for resume.", flush=True)
                return EXIT_RESUME

        t0 = time.time()
        loss = train_one_epoch(model, opt, device)
        sched.step()
        score = validate(model, device)
        epoch_time = time.time() - t0

        if score > best:
            best = score
            torch.save(model.state_dict(), run_dir / "best.pth")
            (run_dir / "best.json").write_text(json.dumps({"epoch": epoch, "score": score}))

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best}, run_dir / "last.tmp")
        (run_dir / "last.tmp").replace(last)          # atomic: never a half-written last.pt
        # flush=True makes the line appear in the Slurm log immediately
        print(json.dumps({"epoch": epoch, "loss": round(loss, 4), "score": round(score, 4),
                          "sec": round(epoch_time, 1)}), flush=True)

    (run_dir / "DONE").write_text(f"best={best:.5f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
