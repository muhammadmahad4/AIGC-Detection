"""Losses. Dice is computed per image to mirror the per-image metric."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDice(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, eps=1.0):
        super().__init__()
        self.bce_weight, self.dice_weight, self.eps = bce_weight, dice_weight, eps

    def forward(self, logits, target):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        inter = (p * t).sum(1)
        dice = 1 - (2 * inter + self.eps) / (p.sum(1) + t.sum(1) + self.eps)
        return self.bce_weight * bce + self.dice_weight * dice.mean()


def build_loss(cfg):
    name = cfg.get("name", "bce_dice")
    if name == "bce_dice":
        return BCEDice(cfg.get("bce_weight", 1.0), cfg.get("dice_weight", 1.0))
    raise ValueError(f"Unknown loss: {name}")
