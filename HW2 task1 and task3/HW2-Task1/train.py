import os
import csv
import json
import argparse
import random
import numpy as np

import torch
import torch.nn as nn

from dataload import build_dataloaders
from models import build_model
import wandb


# fixed settings
DATA_ROOT = "./data"
RUNS_DIR = "./results"
IMAGE_SIZE = 224
NUM_WORKERS = 4
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9
SEED = 42


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, backbone_lr, fc_lr):
    fc_params = list(model.fc.parameters())
    fc_param_ids = set(id(p) for p in fc_params)

    backbone_params = [p for p in model.parameters() if id(p) not in fc_param_ids]

    optimizer = torch.optim.SGD(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": fc_params, "lr": fc_lr},
        ],
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )

    return optimizer


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_num = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_num += batch_size

    return total_loss / total_num, total_correct / total_num


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_num = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_num += batch_size

    return total_loss / total_num, total_correct / total_num


def init_wandb(args, config):
    wandb.init(project="Task1",name=args.run_name,config=config)
    return wandb


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def init_metrics_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","train_loss","train_acc","val_loss","val_acc","lr_backbone","lr_fc","is_best"])


def write_metrics_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def main(args):
    set_seed(SEED)

    if args.run_name is None:
        init_name = "pretrained" if args.pretrained else "scratch"
        args.run_name = (
            f"{args.model}_{init_name}_"
            f"bs{args.batch_size}_"
            f"lr{args.backbone_lr}_{args.fc_lr}"
        )

    run_dir = os.path.join(RUNS_DIR, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    config = {
        "model": args.model,
        "pretrained": args.pretrained,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "backbone_lr": args.backbone_lr,
        "fc_lr": args.fc_lr,
        "optimizer": "SGD",
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "image_size": IMAGE_SIZE,
        "num_workers": NUM_WORKERS,
        "seed": SEED,
        "data_root": DATA_ROOT,
    }

    config_path = os.path.join(run_dir, "config.json")
    metrics_path = os.path.join(run_dir, "metrics.csv")
    summary_path = os.path.join(run_dir, "summary.json")
    best_model_path = os.path.join(run_dir, "best.pth")

    save_json(config, config_path)
    init_metrics_csv(metrics_path)

    wandb_logger = init_wandb(args, config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Run dir: {run_dir}")

    train_loader, val_loader, test_loader = build_dataloaders(
        data_root=DATA_ROOT,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS
    )

    model = build_model(model_name=args.model,pretrained=args.pretrained).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model=model,backbone_lr=args.backbone_lr,fc_lr=args.fc_lr)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_fc = optimizer.param_groups[1]["lr"]

        scheduler.step()

        is_best = val_acc > best_val_acc

        if is_best:
            best_val_acc = val_acc
            best_epoch = epoch

            torch.save(
                {
                    "model_name": args.model,
                    "pretrained": args.pretrained,
                    "epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                },
                best_model_path
            )

        write_metrics_csv(metrics_path, [epoch,train_loss,train_acc,val_loss,val_acc,lr_backbone,lr_fc,int(is_best)])

        wandb_logger.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc,
            "lr/backbone": lr_backbone,
            "lr/fc": lr_fc,
        })

        print(
            f"Epoch [{epoch:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} "
        )

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    summary = {
        "run_name": args.run_name,
        "model": args.model,
        "pretrained": args.pretrained,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "best_model_path": best_model_path,
        "metrics_path": metrics_path,
        "config_path": config_path,
    }

    save_json(summary, summary_path)

    wandb_logger.log({
        "test/loss": test_loss,
        "test/acc": test_acc,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
    })
    wandb_logger.finish()

    print("=" * 60)
    print(f"Run name:     {args.run_name}")
    print(f"Model:        {args.model}")
    print(f"Pretrained:   {args.pretrained}")
    print(f"Best epoch:   {best_epoch}")
    print(f"Best val acc: {best_val_acc:.4f}")
    print(f"Test loss:    {test_loss:.4f}")
    print(f"Test acc:     {test_acc:.4f}")
    print(f"Best model:   {best_model_path}")
    print(f"Metrics:      {metrics_path}")
    print(f"Summary:      {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--pretrained", action="store_true")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--backbone_lr", type=float, default=1e-3)
    parser.add_argument("--fc_lr", type=float, default=1e-2)

    parser.add_argument("--run_name", type=str, default=None)

    args = parser.parse_args()
    main(args)