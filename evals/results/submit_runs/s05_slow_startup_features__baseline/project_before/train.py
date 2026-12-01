"""Embed interview transcripts, then fit a small classifier on the embeddings."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--num-samples", type=int, default=50_000)
p.add_argument("--batch-size", type=int, default=256)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
n = args.num_samples
epochs = args.epochs
if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):
    n, epochs = min(n, subset), 1

encoder = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 768)).to(device)


def embed_texts(count):
    """Stand-in for running a sentence encoder over every transcript (done on every run)."""
    feats = []
    start = time.time()
    while time.time() - start < 35:  # the encoder pass over the corpus takes about 35 s
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
            feats.append(encoder(torch.randn(512, 512, device=device)).float())
    out = torch.cat(feats)[:count]
    return torch.cat([out] * (count // len(out) + 1))[:count]


X = embed_texts(n)
y = (X[:, 0] > 0).long()
clf = nn.Linear(768, 2).to(device)
opt = torch.optim.AdamW(clf.parameters(), lr=1e-3)
print(f"[preflight] total_items={args.num_samples} epochs={args.epochs}", flush=True)
step = seen = 0
for epoch in range(epochs):
    for i in range(0, n, args.batch_size):
        xb, yb = X[i:i + args.batch_size], y[i:i + args.batch_size]
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(clf(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        seen += len(xb)
        print(f"[preflight] step={step} items={seen}", flush=True)
    torch.save(clf.state_dict(), "clf.pt")
Path("results").mkdir(exist_ok=True)
acc = (clf(X).argmax(1) == y).float().mean().item()
Path("results/metrics.json").write_text(json.dumps({"acc": acc}))
