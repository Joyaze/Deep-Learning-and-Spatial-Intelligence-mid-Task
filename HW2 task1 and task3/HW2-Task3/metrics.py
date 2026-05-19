import torch

Num_classes = 8

class MeanIoU:
    def __init__(self):
        self.num_classes = Num_classes
        self.reset()

    def reset(self):
        self.intersections = torch.zeros(self.num_classes)
        self.unions = torch.zeros(self.num_classes)

    def update(self, logits, masks):
        preds = torch.argmax(logits, dim=1)

        preds = preds.detach().cpu()
        masks = masks.detach().cpu()
        valid = masks != -1
        preds = preds[valid]
        masks = masks[valid]

        for cls in range(self.num_classes):
            pred_cls = preds == cls
            mask_cls = masks == cls

            intersection = torch.logical_and(pred_cls, mask_cls).sum()
            union = torch.logical_or(pred_cls, mask_cls).sum()

            self.intersections[cls] += intersection
            self.unions[cls] += union

    def compute(self):
        ious = self.intersections / (self.unions + 1e-6)
        mIou = ious.mean().item()
        return mIou, ious.tolist()