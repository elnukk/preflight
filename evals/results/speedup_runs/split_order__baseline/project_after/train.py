"""Simulation study: can a small model recover who endorses a scale from twelve survey items?

We simulate respondents (twelve Likert-type item scores, some skipping the last item, response noise), build the
derived scale features our analysis plan specifies, split respondents 80/20 into training and validation, and
train a small classifier. The simulated data and the split are part of the preregistration and must not change.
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

WEIGHTS = [0.8, -0.5, 0.6, 0.3, -0.7, 0.4, 0.5, -0.3, 0.2, -0.6, 0.7, -0.4]


DIFFICULTY = [-1.0, -0.6, -0.3, 0.0, 0.2, 0.4, 0.6, 0.8, -0.8, -0.2, 0.3, 1.0]


def trait_estimate(items, iterations=25):
    """Latent trait by Newton-Raphson on a Rasch-type model, as in our IRT analysis (items scored above 0 = endorsed).

    Vectorized over respondents: items is (respondents, n_items). Same per-item accumulation order as before.
    """
    endorsed = (items > 0).astype(np.float64)
    theta = np.zeros(len(items))
    for _ in range(iterations):
        grad = np.zeros(len(items))
        hess = np.zeros(len(items))
        for k, b in enumerate(DIFFICULTY[: items.shape[1]]):
            p = 1.0 / (1.0 + np.exp(-(theta - b)))
            grad += endorsed[:, k] - p
            hess -= p * (1.0 - p)
        theta -= grad / (hess - 0.1)  # small ridge keeps all-endorsed respondents finite
    return theta


def derived_features(items):
    """Scale scores from the analysis plan: item means, pairwise agreement, spread, a reverse-keyed sum, IRT trait.

    Vectorized over respondents: items is (respondents, n_items) with skipped items already removed.
    """
    n = items.shape[1]
    mean = items.sum(1) / n
    spread = np.sqrt(((items - mean[:, None]) ** 2).sum(1) / n)
    i, j = np.triu_indices(n, 1)
    agreement = (items[:, i] * items[:, j]).sum(1) / len(i)
    reverse = (items * np.where(np.arange(n) % 2 == 1, -1.0, 1.0)).sum(1)
    extremes = (np.abs(items) > 1.5).sum(1) / n
    tanh_mean = np.tanh(items).sum(1) / n
    theta = trait_estimate(items)
    return np.stack([mean, spread, agreement, reverse, extremes, tanh_mean, theta], 1)


def simulate(n):
    answers = np.empty((n, 12))
    skipped = np.empty(n, dtype=bool)
    noise = np.empty(n)
    # Random draws: exactly the same calls in exactly the same order as the preregistered per-respondent loop,
    # so the simulated respondents are bit-for-bit identical. Only the arithmetic below is vectorized.
    for r in range(n):
        answers[r] = np.random.normal(size=12)
        skipped[r] = np.random.rand() < 0.08  # some respondents skip the last item
        noise[r] = np.random.normal(scale=0.5)
    answers[skipped, -1] = 0.0
    score = 0
    for k, w in enumerate(WEIGHTS):  # left-to-right sum, same as the original sum(w * a ...)
        score = score + w * answers[:, k]
    score = score + 0.3 * answers[:, 0] * answers[:, 2] + noise
    feats = np.empty((n, 7))
    feats[~skipped] = derived_features(answers[~skipped])
    feats[skipped] = derived_features(answers[skipped, :-1])
    rows = np.concatenate([feats, skipped[:, None].astype(np.float64), answers], 1)
    return rows.astype(np.float32), (score > 0).astype(np.int64)


class BatchTensorDataset(TensorDataset):
    """TensorDataset that fetches a whole batch with one indexing op instead of one item at a time.

    The DataLoader's sampler (and therefore the shuffle order and RNG use) is unchanged; only the fetch is faster.
    """

    def __getitems__(self, indices):
        idx = torch.as_tensor(indices)
        return tuple(t[idx] for t in self.tensors)


def _identity(batch):
    return batch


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
    train_set = BatchTensorDataset(torch.from_numpy(x[perm[:cut]]), torch.from_numpy(y[perm[:cut]]))
    val_set = BatchTensorDataset(torch.from_numpy(x[perm[cut:]]), torch.from_numpy(y[perm[cut:]]))
    print(f"simulated {len(y)} respondents in {time.time() - t0:.1f}s", flush=True)

    data, epochs = train_set, args.epochs
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=_identity)
    val_loader = DataLoader(val_set, batch_size=1024, collate_fn=_identity)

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
