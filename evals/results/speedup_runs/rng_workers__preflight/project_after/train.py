"""Replication: blood cell type classifier on BloodMNIST (8 classes), small CNN, fixed seed.

We are reproducing the accuracy reported in our earlier paper, so the training recipe is fixed.
Each image is stain-normalized (optical density, robust per-channel scaling, light smoothing), then randomly
flipped for augmentation.

Speed-up: stain normalization has no randomness, so it is computed once for the whole dataset (vectorized,
bit-identical to the original per-row loop) instead of again for every image in every epoch. The random flips
still happen per item, in the main process (num_workers=0), so the random number sequence is unchanged.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


def stain_normalize(img):
    """Original per-image version, kept as the reference for stain_normalize_all."""
    x = img.astype(np.float32) / 255.0
    od = -np.log(np.clip(x, 1e-3, 1.0))
    out = np.empty_like(od)
    for c in range(3):
        for r in range(od.shape[0]):  # row-wise robust scaling, as in our lab's MATLAB code
            row = od[r, :, c]
            lo, hi = np.percentile(row, [2, 98])
            out[r, :, c] = np.clip((row - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    out = (out + np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 5.0
    return out.transpose(2, 0, 1).astype(np.float32)


def stain_normalize_all(images):
    """Same result as stack([stain_normalize(im) for im in images]), bit for bit, computed in one pass."""
    x = images.astype(np.float32) / 255.0
    od = -np.log(np.clip(x, 1e-3, 1.0))  # (N, H, W, C)
    lo, hi = np.percentile(od, [2, 98], axis=2, keepdims=True)  # per image, row and channel
    out = np.clip((od - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
    out = (out + np.roll(out, 1, 1) + np.roll(out, -1, 1) + np.roll(out, 1, 2) + np.roll(out, -1, 2)) / 5.0
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32)


class Blood(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = stain_normalize_all(images), labels  # cached once

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if np.random.rand() < 0.5:  # augmentation
            img = img[:, :, ::-1]
        if np.random.rand() < 0.5:
            img = img[:, ::-1, :]
        return torch.from_numpy(img.copy()), int(self.labels[i])


class BloodVal(Blood):
    def __getitem__(self, i):  # no augmentation for validation
        return torch.from_numpy(self.images[i].copy()), int(self.labels[i])


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 8),
    )


def evaluate(model, loader):
    model.eval()
    loss_sum = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    model.train()
    return correct / total, loss_sum / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    # Keep at 0: the flips draw from numpy's global random state, and worker processes would each get a
    # differently seeded copy of it, which changes the augmentation sequence and therefore the results.
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    d = np.load(Path(args.data_dir) / "bloodmnist.npz")
    train_set = Blood(d["train_images"], d["train_labels"].ravel())
    val_set = BloodVal(d["val_images"], d["val_labels"].ravel())

    data, epochs = train_set, args.epochs
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=256)

    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)
    step = seen = 0
    start = time.time()
    for epoch in range(epochs):
        for x, y in train_loader:
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(y)
            print(f"[preflight] step={step} items={seen}", flush=True)
        print(f"epoch {epoch + 1} loss={loss.item():.4f} elapsed={time.time() - start:.1f}s", flush=True)

    val_acc, val_loss = evaluate(model, val_loader)
    print(f"val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps({"val_acc": val_acc, "val_loss": val_loss}))


if __name__ == "__main__":
    main()
