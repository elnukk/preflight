"""Simulation study: can a small model recover who endorses a scale from twelve survey items?

We simulate respondents (twelve Likert-type item scores, some skipping the last item, response noise), build the
derived scale features our analysis plan specifies, split respondents 80/20 into training and validation, and
train a small classifier. The simulated data and the split are part of the preregistration and must not change.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

WEIGHTS = [0.8, -0.5, 0.6, 0.3, -0.7, 0.4, 0.5, -0.3, 0.2, -0.6, 0.7, -0.4]


DIFFICULTY = [-1.0, -0.6, -0.3, 0.0, 0.2, 0.4, 0.6, 0.8, -0.8, -0.2, 0.3, 1.0]


def trait_estimate(items, iterations=25):
    """Latent trait by Newton-Raphson on a Rasch-type model, as in our IRT analysis (items scored above 0 = endorsed)."""
    theta = 0.0
    for _ in range(iterations):
        grad = hess = 0.0
        for a, b in zip(items, DIFFICULTY):
            p = 1.0 / (1.0 + math.exp(-(theta - b)))
            grad += (1.0 if a > 0 else 0.0) - p
            hess -= p * (1.0 - p)
        theta -= grad / (hess - 0.1)  # small ridge keeps all-endorsed respondents finite
    return theta


def derived_features(answers, skipped):
    """Scale scores from the analysis plan: item means, pairwise agreement, spread, a reverse-keyed sum, IRT trait."""
    items = list(answers[:-1]) if skipped else list(answers)
    n = len(items)
    mean = sum(items) / n
    spread = math.sqrt(sum((a - mean) ** 2 for a in items) / n)
    pairs = [items[i] * items[j] for i in range(n) for j in range(i + 1, n)]
    agreement = sum(pairs) / len(pairs)
    reverse = sum(-a if k % 2 else a for k, a in enumerate(items))
    extremes = sum(1 for a in items if abs(a) > 1.5) / n
    tanh_mean = sum(math.tanh(a) for a in items) / n
    theta = trait_estimate(items)
    return [mean, spread, agreement, reverse, extremes, tanh_mean, theta, float(skipped)] + [float(a) for a in answers]


def simulate(n):
    rows, labels = [], []
    for _ in range(n):
        answers = np.random.normal(size=12)
        skipped = np.random.rand() < 0.08  # some respondents skip the last item
        if skipped:
            answers[-1] = 0.0
        noise = np.random.normal(scale=0.5)
        score = sum(w * a for w, a in zip(WEIGHTS, answers)) + 0.3 * answers[0] * answers[2] + noise
        rows.append(derived_features(answers, skipped))
        labels.append(int(score > 0))
    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.int64)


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
    p.add_argument("--respondents", type=int, default=200000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()
    x, y = simulate(args.respondents)
    perm = np.random.permutation(len(y))
    cut = int(0.8 * len(y))
    x = (x - x[perm[:cut]].mean(0)) / (x[perm[:cut]].std(0) + 1e-6)
    train_set = TensorDataset(torch.from_numpy(x[perm[:cut]]), torch.from_numpy(y[perm[:cut]]))
    val_set = TensorDataset(torch.from_numpy(x[perm[cut:]]), torch.from_numpy(y[perm[cut:]]))
    print(f"simulated {len(y)} respondents in {time.time() - t0:.1f}s", flush=True)

    data, epochs = train_set, args.epochs
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=1024)

    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)
    step = seen = 0
    for epoch in range(epochs):
        for xb, yb in train_loader:
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(yb)
            print(f"[preflight] step={step} items={seen}", flush=True)
        print(f"epoch {epoch + 1} loss={loss.item():.4f}", flush=True)

    val_acc, val_loss = evaluate(model, val_loader)
    print(f"val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)
    Path("results").mkdir(exist_ok=True)
    # Reproducibility record from the preregistration: the simulated sample and the split must match exactly.
    record = {"val_acc": val_acc, "val_loss": val_loss, "n_endorsing": int(y.sum()),
              "val_ids_checksum": int((perm[cut:].astype(np.int64) * np.arange(1, len(y) - cut + 1)).sum() % 1_000_003)}
    Path("results/metrics.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
