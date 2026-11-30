"""Well-configured CPU job: in-memory dataset, subset support, progress lines, checkpoints."""
import argparse
import json
import os
import random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--num-samples", type=int, default=1_500_000)
p.add_argument("--subset", type=int, default=None)
args = p.parse_args()

random.seed(0)
n = args.subset or int(os.environ.get("PREFLIGHT_SUBSET", 0)) or args.num_samples
epochs = 1 if n < args.num_samples else args.epochs
table = bytearray(b"") * (320 * 2**20)  # lookup table held in memory for the whole run
print(f"[preflight] total_items={args.num_samples} epochs={args.epochs}")


def save_checkpoint(state):
    Path("checkpoint.json").write_text(json.dumps(state))


w, seen, step = 0.0, 0, 0
for epoch in range(epochs):
    for start in range(0, n, 32):
        for j in range(32):
            x = random.random()
            for _ in range(600):  # per-item model update
                w += 0.0001 * (x - w) * table[(start + j) % len(table)]
        seen += 32
        step += 1
        if step % 20 == 0:
            print(f"[preflight] step={step} items={seen}")
    save_checkpoint({"epoch": epoch, "w": w})
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps({"w": w}))
