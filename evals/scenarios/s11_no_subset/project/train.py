"""Gradient-descent fit of a choice model (pure Python). Always processes the full dataset."""
import json
import math
import random
import time
from pathlib import Path

N, EPOCHS, BATCH = 400_000, 4, 64
random.seed(1)
print(f"[preflight] total_items={N} epochs={EPOCHS}")
b, step, seen = 0.0, 0, 0
for epoch in range(EPOCHS):
    for start in range(0, N, BATCH):
        time.sleep(0.004)
        xs = [random.gauss(0, 1) for _ in range(BATCH)]
        g = sum((1 / (1 + math.exp(-(b * x))) - (x > 0)) * x for x in xs) / BATCH
        b -= 0.1 * g
        step += 1
        seen += BATCH
        print(f"[preflight] step={step} items={seen}")
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps({"b": b}))
