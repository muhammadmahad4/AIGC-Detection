"""Losses. Dice and Lovasz are computed per image to mirror the per-image metric."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _lovasz_grad(gt_sorted):
    """Gradient of the Lovasz extension of the Jaccard loss w.r.t. sorted errors (Berman et al. 2018)."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_hinge(logits, target):
    """Lovasz hinge loss, averaged over images. A smooth surrogate that directly optimises IoU.

    logits, target: (B, 1, H, W). Works for crops without any edited pixel too.
    """
    losses = []
    for lg, t in zip(logits.float().flatten(1), target.float().flatten(1)):
        signs = 2.0 * t - 1.0
        errors = 1.0 - lg * signs
        errors_sorted, perm = torch.sort(errors, descending=True)
        grad = _lovasz_grad(t[perm])
        losses.append(torch.dot(F.relu(errors_sorted), grad))
    return torch.stack(losses).mean()


class BCEDice(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, lovasz_weight=0.0, eps=1.0):
        super().__init__()
        self.bce_weight, self.dice_weight, self.lovasz_weight, self.eps = bce_weight, dice_weight, lovasz_weight, eps

    def forward(self, logits, target):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        inter = (p * t).sum(1)
        dice = 1 - (2 * inter + self.eps) / (p.sum(1) + t.sum(1) + self.eps)
        loss = self.bce_weight * bce + self.dice_weight * dice.mean()
        if self.lovasz_weight:
            loss = loss + self.lovasz_weight * lovasz_hinge(logits, target)
        return loss


def build_loss(cfg):
    name = cfg.get("name", "bce_dice")
    if name == "bce_dice":
        return BCEDice(cfg.get("bce_weight", 1.0), cfg.get("dice_weight", 1.0), cfg.get("lovasz_weight", 0.0))
    raise ValueError(f"Unknown loss: {name}")
