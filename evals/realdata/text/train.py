"""Fine-tune a pretrained language model to code short texts: emotions (GoEmotions) or tweet sentiment (TweetEval).

Written the way a psychology or computational social science lab's script usually looks: the Hugging Face
fine-tuning tutorial with a plain PyTorch loop, and macro-F1 on the validation set at the end.

  goemotions       58k Reddit comments, 27 emotions + neutral, multi-label (Demszky et al. 2020)   psychology
  tweet_sentiment  50k tweets, negative / neutral / positive (Rosenthal et al. 2017, TweetEval)     social science
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

DATASETS = {
    "goemotions": ("google-research-datasets/go_emotions", "simplified", 28, True),
    "tweet_sentiment": ("cardiffnlp/tweet_eval", "sentiment", 3, False),
}


def macro_f1(pred: np.ndarray, gold: np.ndarray) -> float:
    f1s = []
    for c in range(pred.shape[1]):
        tp = (pred[:, c] & gold[:, c]).sum()
        denom = pred[:, c].sum() + gold[:, c].sum()
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--dataset", default="goemotions", choices=sorted(DATASETS))
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hub_name, config, n_labels, multi = DATASETS[args.dataset]

    ds = load_dataset(hub_name, config)
    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(batch):
        enc = tok(batch["text"], truncation=True, max_length=args.max_length)
        if multi:
            enc["labels"] = [np.isin(np.arange(n_labels), labs).astype(np.float32) for labs in batch["labels"]]
        else:
            enc["labels"] = batch["label"]
        return enc

    ds = ds.map(encode, batched=True, remove_columns=ds["train"].column_names)
    ds.set_format("torch")
    collate = DataCollatorWithPadding(tok)
    train_set, val_set = ds["train"], ds["validation"]

    epochs = args.epochs
    data = train_set
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run on part of the data
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=128, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=n_labels,
        problem_type="multi_label_classification" if multi else "single_label_classification").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)  # preflight: progress
    step = seen = 0
    start = time.time()
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if multi:
                batch["labels"] = batch["labels"].float()  # BCE loss needs float targets
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(batch["labels"])
            print(f"[preflight] step={step} items={seen}", flush=True)  # preflight: progress
        print(f"epoch {epoch + 1}/{epochs} loss={loss.item():.4f} elapsed={time.time() - start:.0f}s", flush=True)

    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in val_loader:
            gold = batch.pop("labels").numpy()
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits.cpu()
            if multi:
                preds.append((torch.sigmoid(logits) > 0.5).numpy())
                golds.append(gold.astype(bool))
            else:
                preds.append(np.eye(n_labels, dtype=bool)[logits.argmax(1).numpy()])
                golds.append(np.eye(n_labels, dtype=bool)[gold])
    f1 = macro_f1(np.concatenate(preds), np.concatenate(golds))
    print(f"validation macro_f1={f1:.4f}", flush=True)

    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps({"val_macro_f1": f1, "epochs": epochs}))


if __name__ == "__main__":
    main()
