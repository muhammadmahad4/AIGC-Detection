"""Competition metric: Score = 0.7 * mIoU + 0.3 * mRecall, computed per image then averaged."""

import numpy as np
import torch


def image_score(pred, gt):
    """(IoU, Recall) for one image. Both empty -> (1, 1). Exactly one empty -> (0, 0)."""
    p, g = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    if not p.any() and not g.any():
        return 1.0, 1.0
    if not p.any() or not g.any():
        return 0.0, 0.0
    tp = (p & g).sum()
    return float(tp / (p | g).sum()), float(tp / g.sum())


def competition_score(preds, gts):
    s = np.array([image_score(p, g) for p, g in zip(preds, gts)])
    return float(0.7 * s[:, 0].mean() + 0.3 * s[:, 1].mean())


def binarize(prob, threshold, never_empty=True):
    """Threshold a probability map. With never_empty, an empty result falls back to the
    pixels above half the image's max probability (the training set has no empty masks)."""
    mask = prob >= threshold
    if never_empty and not mask.any():
        mask = prob >= prob.max() * 0.5
    return mask


@torch.no_grad()
def scores_at_thresholds(prob, gt, thresholds, never_empty=True):
    """IoU and Recall of one image at several thresholds. prob, gt: (H, W) tensors on any device.
    Returns two lists aligned with thresholds."""
    g = gt.bool()
    g_sum = g.sum()
    ious, recalls = [], []
    for t in thresholds:
        p = binarize(prob, t, never_empty)
        p_any, g_any = bool(p.any()), bool(g_sum > 0)
        if not p_any and not g_any:
            ious.append(1.0); recalls.append(1.0); continue
        if not p_any or not g_any:
            ious.append(0.0); recalls.append(0.0); continue
        tp = (p & g).sum()
        ious.append(float(tp / (p | g).sum()))
        recalls.append(float(tp / g_sum))
    return ious, recalls
