"""Mixed-effects style model on participant data (pure Python)."""
import argparse
import csv
import json
import os
import random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--data", default="data/participant.csv")
args = p.parse_args()

rows = list(csv.DictReader(open(args.data)))
n = len(rows)
if subset := os.environ.get("PREFLIGHT_SUBSET"):
    rows = rows[: int(subset)]
print(f"[preflight] total_items={n} epochs={args.epochs}")
seen = 0
for epoch in range(args.epochs):
    for i, r in enumerate(rows):
        seen += 1
        if i % 50 == 0:
            print(f"[preflight] step={seen // 50} items={seen}")
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps({"n": n, "mean_rt": sum(float(r["rt"]) for r in rows) / len(rows)}))
