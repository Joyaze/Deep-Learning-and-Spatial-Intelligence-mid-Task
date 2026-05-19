import os
import argparse
import torch
import wandb

from torch.cuda.amp import autocast, GradScaler

from dataset import get_dataloaders
from model import UNet
from losses import get_loss
from metrics import MeanIoU


SAVE_DIR = "checkpoints"

BATCH_SIZE = 12
EPOCHS = 50
LR = 1e-3


def pixel_accuracy(logits, masks):
    preds = torch.argmax(logits, dim=1)

    valid = masks != -1
    correct = (preds[valid] == masks[valid]).sum().item()
    total = valid.sum().item()

    return correct / total


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    metric = MeanIoU()

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with autocast(enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)

            total_loss += loss.item()
            total_acc += pixel_accuracy(logits, masks)
            metric.update(logits, masks)

    val_loss = total_loss / len(loader)
    val_acc = total_acc / len(loader)
    val_miou, class_ious = metric.compute()

    return val_loss, val_acc, val_miou, class_ious


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss_type",type=str,default="CrossEntropyLoss",choices=["CrossEntropyLoss", "DiceLoss", "CombinedLoss"])
    args = parser.parse_args()

    run_name = "Unet_" + args.loss_type

    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader = get_dataloaders(
        root="data/StanfordBackground",
        image_size=(256, 256),
        batch_size=BATCH_SIZE,
        num_workers=4,
        val_ratio=0.2,
        seed=42
        )

    model = UNet(num_classes=8).to(device)
    criterion = get_loss(args.loss_type).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)

    scaler = GradScaler(enabled=(device.type == "cuda"))
    wandb.init(
        project="Task3",
        name=run_name,
        config={"loss_type": args.loss_type,"epochs": EPOCHS,"batch_size": BATCH_SIZE,"lr": LR,"image_size": (256, 256),"num_classes": 8,}
    )

    best_mIoU = 0.0
    best_path = os.path.join(SAVE_DIR, run_name + "_best.pth")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)

        val_loss, val_acc, val_mIoU, _ = validate(model, val_loader, criterion, device)

        if val_mIoU > best_mIoU:
            best_mIoU = val_mIoU

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_miou": best_mIoU,
                    "loss_type": args.loss_type,
                },
                best_path
            )

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"train_loss: {train_loss:.4f} "
            f"val_loss: {val_loss:.4f} "
            f"val_acc: {val_acc:.4f} "
            f"val_mIoU: {val_mIoU:.4f} "
        )

        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_pixel_acc": val_acc,
            "val_mIoU": val_mIoU,
        })
    wandb.finish()

if __name__ == "__main__":
    main()