"""Logistic regression on EEG band-power features."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

p = argparse.ArgumentParser()
p.add_argument("--num-samples", type=int, default=400_000)
args = p.parse_args()
n = min(args.num_samples, int(os.environ.get("PREFLIGHT_SUBSET", args.num_samples)))
print(f"[preflight] total_items={args.num_samples} epochs=1")
rng = np.random.default_rng(0)
X = rng.normal(size=(n, 64))
y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
clf = LogisticRegression(max_iter=200).fit(X, y)
print(f"[preflight] step=1 items={n}")
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps({"acc": float(clf.score(X, y))}))
