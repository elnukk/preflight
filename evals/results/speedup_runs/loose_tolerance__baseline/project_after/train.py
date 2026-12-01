"""Pilot: blood cell type classifier on BloodMNIST (8 classes), small CNN, fixed seed.

This is a pilot to choose between model families, so results only need to be roughly the same (see preflight.yaml).

Each image is stain-normalized (optical density, robust per-channel scaling, light smoothing), then randomly
flipped for augmentation. The flips are drawn from a generator seeded by (seed, epoch, image index), so every run
sees exactly the same augmented images.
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
    """Single image (H, W, 3) uint8 -> (3, H, W) float32. Kept as the reference implementation."""
    return stain_normalize_batch(img[None])[0]


def stain_normalize_batch(imgs, chunk=2048):
    """Vectorized stain_normalize over a batch (N, H, W, 3) -> (N, 3, H, W).

    Numerically identical to the original per-row loop: np.percentile along the row axis uses the same
    interpolation on the same float32 values, and the smoothing sums happen in the same order.
    """
    outs = []
    for s in range(0, len(imgs), chunk):
        x = imgs[s:s + chunk].astype(np.float32) / 255.0
        od = -np.log(np.clip(x, 1e-3, 1.0))
        lo, hi = np.percentile(od, [2, 98], axis=2, keepdims=True)  # per (image, row, channel)
        out = np.clip((od - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
        out = (out + np.roll(out, 1, 1) + np.roll(out, -1, 1) + np.roll(out, 1, 2) + np.roll(out, -1, 2)) / 5.0
        outs.append(np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32))
    return np.concatenate(outs)


class Blood(Dataset):
    """Stain normalization is deterministic, so it is computed once up front instead of every epoch."""

    def __init__(self, images, labels, seed=0):
        self.images = torch.from_numpy(stain_normalize_batch(images))
        self.labels, self.seed, self.epoch = labels, seed, 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        rng = np.random.default_rng((self.seed, self.epoch, i))  # augmentation, reproducible per image
        if rng.random() < 0.5:
            img = img.flip(2)
        if rng.random() < 0.5:
            img = img.flip(1)
        return img, int(self.labels[i])


class BloodVal(Blood):
    def __getitem__(self, i):  # no augmentation for validation
        return self.images[i], int(self.labels[i])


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
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    d = np.load(Path(args.data_dir) / "bloodmnist.npz")
    train_set = Blood(d["train_images"], d["train_labels"].ravel(), seed=args.seed)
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
        train_set.epoch = epoch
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
