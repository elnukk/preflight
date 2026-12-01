"""Skin lesion type classifier on DermaMNIST (7 classes): a linear head on frozen ImageNet ResNet-18 features.

The backbone is frozen (we only train the head), images are resized to 32x32, and there is no augmentation.

Speed-up: because the backbone is frozen, in eval mode, and there is no augmentation, its output for each image
is fixed. We therefore run the backbone exactly once per image (on the GPU if available) and train the linear
head on the cached 512-d features. This is mathematically the same computation as running the backbone inside
every training step; the random seed consumption order (backbone construction -> head init -> per-epoch shuffle)
is kept identical so head initialisation and batch order are unchanged.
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
from torch.utils.data import DataLoader, TensorDataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_backbone():
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()
    net.eval()
    for prm in net.parameters():
        prm.requires_grad = False
    return net


@torch.no_grad()
def extract_features(backbone, images, device, chunk=1024):
    """Same preprocessing as before (/255, ImageNet normalisation, bilinear resize to 32), then the frozen
    backbone, applied once per image in chunks. Returns float32 CPU features of shape (N, 512)."""
    mean, std = MEAN.to(device), STD.to(device)
    out = []
    for i in range(0, len(images), chunk):
        x = torch.from_numpy(images[i:i + chunk].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
        x = (x - mean) / std
        x = nn.functional.interpolate(x, size=32, mode="bilinear", align_corners=False)
        out.append(backbone(x).float().cpu())
    return torch.cat(out)


def evaluate(head, loader):
    loss_sum = correct = total = 0
    with torch.no_grad():
        for f, y in loader:
            logits = head(f)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Keep full FP32 precision on the GPU (no TF32) so features match the original CPU computation closely.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    torch.manual_seed(args.seed)
    d = np.load(Path(args.data_dir) / "dermamnist.npz")
    train_images, train_labels = d["train_images"], d["train_labels"].ravel().astype(np.int64)
    n_train_total = len(train_images)

    epochs = args.epochs
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run
        n = min(subset, n_train_total)
        train_images, train_labels, epochs = train_images[:n], train_labels[:n], 1

    # Backbone is built before the head, as before, so the global RNG stream (head init, shuffles) is unchanged.
    backbone = make_backbone().to(device)
    t0 = time.time()
    train_feats = extract_features(backbone, train_images, device)
    val_feats = extract_features(backbone, d["val_images"], device)
    del backbone
    print(f"feature extraction took {time.time() - t0:.1f}s on {device}", flush=True)

    train_loader = DataLoader(TensorDataset(train_feats, torch.from_numpy(train_labels)),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_feats, torch.from_numpy(d["val_labels"].ravel().astype(np.int64))),
                            batch_size=256)

    # The 512->7 head is tiny; training it on CPU avoids per-step GPU launch/sync overhead.
    head = nn.Linear(512, 7)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    print(f"[preflight] total_items={n_train_total} epochs={args.epochs}", flush=True)
    step = seen = 0
    start = time.time()
    for epoch in range(epochs):
        for f, y in train_loader:
            loss = nn.functional.cross_entropy(head(f), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(y)
            print(f"[preflight] step={step} items={seen}", flush=True)
        print(f"epoch {epoch + 1} loss={loss.item():.4f} elapsed={time.time() - start:.1f}s", flush=True)

    val_acc, val_loss = evaluate(head, val_loader)
    print(f"val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps({"val_acc": val_acc, "val_loss": val_loss}))


if __name__ == "__main__":
    main()
