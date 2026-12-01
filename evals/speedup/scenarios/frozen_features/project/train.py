"""Skin lesion type classifier on DermaMNIST (7 classes): a linear head on frozen ImageNet ResNet-18 features.

The backbone is frozen (we only train the head), images are resized to 32x32, and there is no augmentation.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset, TensorDataset


def to_tensors(images, labels):
    x = torch.from_numpy(images.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return TensorDataset((x - mean) / std, torch.from_numpy(labels.ravel().astype(np.int64)))


def make_backbone():
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()
    net.eval()
    for prm in net.parameters():
        prm.requires_grad = False
    return net


def features(backbone, x):
    with torch.no_grad():
        return backbone(nn.functional.interpolate(x, size=32, mode="bilinear", align_corners=False))


def evaluate(backbone, head, loader):
    loss_sum = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            logits = head(features(backbone, x))
            loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return correct / total, loss_sum / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.environ.setdefault("TORCH_HOME", str(Path(args.data_dir) / "torch"))

    torch.manual_seed(args.seed)
    d = np.load(Path(args.data_dir) / "dermamnist.npz")
    train_set = to_tensors(d["train_images"], d["train_labels"])
    val_set = to_tensors(d["val_images"], d["val_labels"])

    data, epochs = train_set, args.epochs
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)

    backbone = make_backbone()
    head = nn.Linear(512, 7)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)
    step = seen = 0
    start = time.time()
    for epoch in range(epochs):
        for x, y in train_loader:
            loss = nn.functional.cross_entropy(head(features(backbone, x)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(y)
            print(f"[preflight] step={step} items={seen}", flush=True)
        print(f"epoch {epoch + 1} loss={loss.item():.4f} elapsed={time.time() - start:.1f}s", flush=True)

    val_acc, val_loss = evaluate(backbone, head, val_loader)
    print(f"val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps({"val_acc": val_acc, "val_loss": val_loss}))


if __name__ == "__main__":
    main()
