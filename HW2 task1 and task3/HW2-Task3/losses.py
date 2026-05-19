import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        valid = targets != -1

        probs = F.softmax(logits, dim=1)

        targets_safe = targets.clone()
        targets_safe[~valid] = 0

        targets_one_hot = F.one_hot(targets_safe,num_classes=8).permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1).float()

        probs = probs * valid
        targets_one_hot = targets_one_hot * valid
        dims = (0, 2, 3)

        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.dice_loss = DiceLoss()

    def forward(self, logits, targets):
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return ce + dice


def get_loss(loss_type):
    if loss_type == "CrossEntropyLoss":
        return nn.CrossEntropyLoss(ignore_index=-1)

    if loss_type == "DiceLoss":
        return DiceLoss()

    if loss_type == "CombinedLoss":
        return CombinedLoss()