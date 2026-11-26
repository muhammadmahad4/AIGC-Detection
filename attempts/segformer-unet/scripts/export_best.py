"""Rebuild best.pth from last.pt (the full-precision training state of the last finished epoch).

Use when best.pth is broken (fp16 overflow, see aigc.train.compact_state) and the best epoch was
the last one, so last.pt holds exactly the best EMA weights. Run on the login node, CPU only:

    uv run --frozen python scripts/export_best.py --run-dir outputs/e011_pseudo2_convnext_l_f0
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc.train import compact_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)

    best = json.loads((run_dir / "best.json").read_text())
    ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    if ck["epoch"] != best["epoch"]:
        sys.exit(f"last.pt is epoch {ck['epoch']} but the best epoch is {best['epoch']}: "
                 "its weights are not the best ones, so best.pth cannot be rebuilt from it.")
    state = compact_state(ck["ema"])
    bad = [k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        sys.exit(f"last.pt itself has inf/NaN in {bad[:5]}")
    old = run_dir / "best.pth"
    if old.exists():
        old.rename(run_dir / "best_fp16_broken.pth")
    torch.save(state, old)
    n32 = sum(1 for v in state.values() if v.dtype == torch.float32)
    print(f"wrote {old} from last.pt (epoch {ck['epoch']}): {len(state)} tensors, {n32} kept in fp32")


if __name__ == "__main__":
    main()
