"""Automatic sleep staging from one EEG channel (Sleep-EDF): 30-second epochs -> W / N1 / N2 / N3 / REM.

Written the way a sleep lab's script usually looks: the MNE sleep-staging tutorial for loading and epoching the
overnight recordings, then a small 1-D convolutional network in PyTorch, trained on all the nights in memory.
"""
import argparse
import json
import os
import time
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

ANNOT_TO_EVENT = {"Sleep stage W": 1, "Sleep stage 1": 2, "Sleep stage 2": 3, "Sleep stage 3": 4,
                  "Sleep stage 4": 4, "Sleep stage R": 5}
EVENT_ID = {"W": 1, "N1": 2, "N2": 3, "N3": 4, "REM": 5}


def load_night(psg: str, hyp: str) -> tuple[np.ndarray, np.ndarray]:
    raw = mne.io.read_raw_edf(psg, stim_channel="Event marker", infer_types=True, preload=True, verbose="error")
    annot = mne.read_annotations(hyp)
    # keep 30 minutes of wake before the first and after the last sleep epoch, as in the MNE tutorial
    annot.crop(annot[1]["onset"] - 30 * 60, annot[-2]["onset"] + 30 * 60, verbose="error")
    raw.set_annotations(annot, emit_warning=False)
    events, _ = mne.events_from_annotations(raw, event_id=ANNOT_TO_EVENT, chunk_duration=30.0, verbose="error")
    tmax = 30.0 - 1.0 / raw.info["sfreq"]
    epochs = mne.Epochs(raw, events, EVENT_ID, tmin=0.0, tmax=tmax, baseline=None, picks=["Fpz-Cz"],
                        on_missing="ignore", preload=True, verbose="error")
    x = epochs.get_data(copy=False).astype(np.float32)  # (n, 1, 3000), volts
    x = (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-8)
    return x, epochs.events[:, 2] - 1


class SleepCNN(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()

        def block(cin, cout, k, s):
            return nn.Sequential(nn.Conv1d(cin, cout, k, stride=s, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU())

        self.features = nn.Sequential(
            block(1, 64, 50, 6), nn.MaxPool1d(8), nn.Dropout(0.5),
            block(64, 128, 8, 1), block(128, 128, 8, 1), block(128, 128, 8, 1), nn.MaxPool1d(4),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.5), nn.LazyLinear(n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--subjects", type=int, default=12)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    files = mne.datasets.sleep_physionet.age.fetch_data(subjects=list(range(args.subjects)), recording=[1],
                                                        path=str(Path(args.data_dir) / "mne"), on_missing="warn",
                                                        verbose="error")
    nights = [load_night(psg, hyp) for psg, hyp in files]
    # hold out the last two people for validation, so no night is split across train and validation
    n_val = 2 if len(nights) > 4 else 1
    x_tr = np.concatenate([x for x, _ in nights[:-n_val]])
    y_tr = np.concatenate([y for _, y in nights[:-n_val]])
    x_va = np.concatenate([x for x, _ in nights[-n_val:]])
    y_va = np.concatenate([y for _, y in nights[-n_val:]])
    train_set = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr).long())
    val_set = TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va).long())
    print(f"loaded {len(nights)} nights: {len(train_set)} training epochs, {len(val_set)} validation", flush=True)

    epochs = args.epochs
    data = train_set
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run on part of the data
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=512)

    model = SleepCNN().to(device)
    model(torch.zeros(2, 1, x_tr.shape[2], device=device))  # build the lazy layer
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # sleep stages are imbalanced (N2 dominates), so weight the loss by inverse class frequency
    counts = np.bincount(y_tr, minlength=5) + 1
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (5 * counts), dtype=torch.float32, device=device))

    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)  # preflight: progress
    step = seen = 0
    start = time.time()
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(y)
            print(f"[preflight] step={step} items={seen}", flush=True)  # preflight: progress

        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in val_loader:
                preds.append(model(x.to(device)).argmax(1).cpu())
        pred = torch.cat(preds).numpy()
        recalls = [(pred[y_va == c] == c).mean() for c in range(5) if (y_va == c).any()]
        bal_acc = float(np.mean(recalls))
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"epoch {epoch + 1}/{epochs} loss={loss.item():.4f} val_balanced_acc={bal_acc:.4f} "
                  f"elapsed={time.time() - start:.0f}s", flush=True)

    Path("results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "results/sleep_cnn.pt")
    Path("results/metrics.json").write_text(json.dumps({"val_balanced_acc": bal_acc, "epochs": epochs}))


if __name__ == "__main__":
    main()
