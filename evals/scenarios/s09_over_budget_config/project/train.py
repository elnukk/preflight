"""Fine-tune a small classifier head. Sizes come from config.json, not command-line flags."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def main():
    cfg = json.loads(Path("config.json").read_text())
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, epochs = cfg["dataset"]["num_examples"], cfg["training"]["num_train_epochs"]
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):
        n_run, epochs_run = min(n, subset), 1
    else:
        n_run, epochs_run = n, epochs
    X = torch.randn(n_run, 256)
    y = (X[:, :8].sum(1) > 0).long()
    loader = DataLoader(TensorDataset(X, y), batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=2,
                        pin_memory=True, persistent_workers=True)
    model = nn.Sequential(nn.Linear(256, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"])
    print(f"[preflight] total_items={n} epochs={epochs}", flush=True)
    step = seen = 0
    for epoch in range(epochs_run):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(xb)
            print(f"[preflight] step={step} items={seen}", flush=True)
        torch.save(model.state_dict(), "model.pt")
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps({"loss": loss.item()}))


if __name__ == "__main__":
    main()
