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
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, Subset, TensorDataset

WEIGHTS = [0.8, -0.5, 0.6, 0.3, -0.7, 0.4, 0.5, -0.3, 0.2, -0.6, 0.7, -0.4]


DIFFICULTY = [-1.0, -0.6, -0.3, 0.0, 0.2, 0.4, 0.6, 0.8, -0.8, -0.2, 0.3, 1.0]


def trait_estimate(cols, iterations=25):
    """Latent trait by Newton-Raphson on a Rasch-type model, as in our IRT analysis (items scored above 0 = endorsed).

    Vectorized over respondents: `cols` is a list of item columns. Each respondent gets exactly the same update as
    before (same iterations, same item order, same ridge).
    """
    theta = np.zeros(len(cols[0]))
    endorsed = [(a > 0).astype(np.float64) for a in cols]
    for _ in range(iterations):
        grad = np.zeros_like(theta)
        hess = np.zeros_like(theta)
        for e, b in zip(endorsed, DIFFICULTY):
            p = 1.0 / (1.0 + np.exp(-(theta - b)))
            grad += e - p
            hess -= p * (1.0 - p)
        theta -= grad / (hess - 0.1)  # small ridge keeps all-endorsed respondents finite
    return theta


def _scale_scores(items):
    """Scale scores from the analysis plan for a block of respondents with the same number of items (n_resp, n).

    Sums are accumulated item by item in the original order, so each respondent's scores match the per-respondent
    formulas: item mean, spread, pairwise agreement, reverse-keyed sum, share of extremes, tanh mean, IRT trait.
    """
    n = items.shape[1]
    cols = [items[:, k] for k in range(n)]
    total = np.zeros(len(items))
    for a in cols:
        total += a
    mean = total / n
    ss = np.zeros(len(items))
    for a in cols:
        ss += (a - mean) ** 2
    spread = np.sqrt(ss / n)
    pair_sum = np.zeros(len(items))
    n_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            pair_sum += cols[i] * cols[j]
            n_pairs += 1
    agreement = pair_sum / n_pairs
    reverse = np.zeros(len(items))
    for k, a in enumerate(cols):
        reverse += -a if k % 2 else a
    extremes = sum((np.abs(a) > 1.5).astype(np.float64) for a in cols) / n
    tanh_total = np.zeros(len(items))
    for a in cols:
        tanh_total += np.tanh(a)
    tanh_mean = tanh_total / n
    theta = trait_estimate(cols)
    return np.stack([mean, spread, agreement, reverse, extremes, tanh_mean, theta], axis=1)


def derived_features(answers, skipped):
    """Features for all respondents at once: scale scores (on 11 items if the last was skipped), skip flag, answers."""
    scores = np.empty((len(answers), 7))
    for flag, n_items in ((False, 12), (True, 11)):
        rows = skipped == flag
        if rows.any():
            scores[rows] = _scale_scores(answers[rows, :n_items])
    return np.concatenate([scores, skipped[:, None].astype(np.float64), answers], axis=1)


def simulate(n):
    # Random draws happen one respondent at a time in exactly the original order, so the simulated sample is unchanged.
    answers_all = np.empty((n, 12))
    skipped_all = np.empty(n, dtype=bool)
    labels = np.empty(n, dtype=np.int64)
    for r in range(n):
        answers = np.random.normal(size=12)
        skipped = np.random.rand() < 0.08  # some respondents skip the last item
        if skipped:
            answers[-1] = 0.0
        noise = np.random.normal(scale=0.5)
        a = answers.tolist()  # same float64 values; plain floats are faster to sum in Python
        score = sum(w * x for w, x in zip(WEIGHTS, a)) + 0.3 * a[0] * a[2] + noise
        answers_all[r] = answers
        skipped_all[r] = skipped
        labels[r] = int(score > 0)
    rows = derived_features(answers_all, skipped_all)
    return rows.astype(np.float32), labels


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
    # Same shuffled order as DataLoader(shuffle=True), but each batch is sliced from the tensors in one step instead of
    # being assembled from single rows.
    train_loader = DataLoader(data, sampler=BatchSampler(RandomSampler(data), args.batch_size, drop_last=False),
                              batch_size=None)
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
