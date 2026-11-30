"""Permutation test over neural recordings (pure Python). Prints no progress lines."""
import argparse
import json
import os
import random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--permutations", type=int, default=20_000)
args = p.parse_args()
n = min(args.permutations, int(os.environ.get("PREFLIGHT_SUBSET", args.permutations)))
random.seed(0)
data = [random.gauss(0, 1) for _ in range(2000)]
observed = sum(data[:1000]) - sum(data[1000:])
count = 0
for i in range(n):
    random.shuffle(data)
    if abs(sum(data[:1000]) - sum(data[1000:])) >= abs(observed):
        count += 1
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps({"p": (count + 1) / (n + 1)}))
