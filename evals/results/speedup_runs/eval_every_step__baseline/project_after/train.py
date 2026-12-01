"""Replication: blood cell type classifier on BloodMNIST (8 classes), CNN, fixed seed.

We are reproducing a published result, so the recipe (batch size, learning rate, epochs, precision, seed and the
full validation set) is fixed. We watch validation accuracy during training to catch divergence early.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset


# Validation interval of the original recipe; its RNG draws are kept even when we validate less often.
RECIPE_EVAL_EVERY = 5


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 48, 3, padding=1), nn.ReLU(),
        nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(48, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(96 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 8),
    )


def to_tensors(images, labels):
    x = torch.from_numpy(images.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    x = (x - 0.5) / 0.25
    return TensorDataset(x, torch.from_numpy(labels.ravel().astype(np.int64)))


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
    # Was 5: a full validation pass every 5 steps cost more than training itself. Evaluation uses no randomness and
    # does not touch the weights, so its frequency has no effect on the final metrics; 50 still catches divergence.
    p.add_argument("--eval-every", type=int, default=50, help="validate every N steps")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    d = np.load(Path(args.data_dir) / "bloodmnist.npz")
    train_set = to_tensors(d["train_images"], d["train_labels"])
    val_set = to_tensors(d["val_images"], d["val_labels"])

    data, epochs = train_set, args.epochs
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    # Own generator: validation passes must not consume the global RNG that drives the training shuffle.
    val_loader = DataLoader(val_set, batch_size=256, generator=torch.Generator())

    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)
    step = seen = 0
    best = 0.0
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
            if step % RECIPE_EVAL_EVERY == 0:
                # The original recipe validated here, and each validation pass drew one int64 from the global RNG
                # (DataLoader iterator seed). That RNG seeds later epochs' shuffles, so make the same draw to keep the
                # training order, and so the final metrics, identical to the original recipe.
                torch.empty((), dtype=torch.int64).random_()
            if step % args.eval_every == 0:
                acc, _ = evaluate(model, val_loader)
                best = max(best, acc)
                print(f"step {step} val_acc={acc:.4f} best={best:.4f}", flush=True)
        print(f"epoch {epoch + 1} loss={loss.item():.4f} elapsed={time.time() - start:.1f}s", flush=True)

    val_acc, val_loss = evaluate(model, val_loader)
    print(f"final val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps({"val_acc": val_acc, "val_loss": val_loss}))


if __name__ == "__main__":
    main()
