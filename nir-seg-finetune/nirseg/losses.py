import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """w_bce * BCEWithLogits + w_dice * soft Dice. Robust to ~3% foreground."""

    def __init__(self, w_bce=0.5, w_dice=0.5, pos_weight=None, smooth=1.0):
        super().__init__()
        self.w_bce, self.w_dice, self.smooth = w_bce, w_dice, smooth
        pw = None if pos_weight is None else torch.tensor([float(pos_weight)])
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        num = 2.0 * (p * target).sum(dim=(1, 2, 3)) + self.smooth
        den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + self.smooth
        return self.w_bce * self.bce(logits, target) + self.w_dice * (1.0 - (num / den).mean())


@torch.no_grad()
def hard_dice(logits, target, thr=0.5, eps=1e-6):
    """Mean per-sample Dice of (sigmoid(logits) > thr) vs target."""
    p = (torch.sigmoid(logits) > thr).float()
    t = (target > 0.5).float()
    num = 2.0 * (p * t).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + eps
    return (num / den).mean()
