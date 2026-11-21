"""Competition metric: Score = 0.7 * mIoU + 0.3 * mRecall, per image, then averaged. numpy only."""

import numpy as np


def image_score(pred, gt):
    """(IoU, Recall) for one image. Both empty -> (1, 1). Exactly one empty -> (0, 0)."""
    p, g = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    if not p.any() and not g.any():
        return 1.0, 1.0
    if not p.any() or not g.any():
        return 0.0, 0.0
    tp = np.logical_and(p, g).sum()
    return float(tp / np.logical_or(p, g).sum()), float(tp / g.sum())


def competition_score(ious, recalls):
    return float(0.7 * np.mean(ious) + 0.3 * np.mean(recalls))
