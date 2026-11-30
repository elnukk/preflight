"""Turn short texts into sentence embeddings for later analysis (inference only, no training).

A common first step in psychology and social science text studies: embed every response once with a pretrained
sentence-transformer, save the vectors, then run regressions or clustering on them in R or Python. Texts here are
all 54k GoEmotions comments (Demszky et al. 2020), standing in for open-ended survey responses.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from sentence_transformers import SentenceTransformer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk", type=int, default=1024, help="texts per progress update and partial save")
    args = p.parse_args()

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    texts = concatenate_datasets([ds[s] for s in ("train", "validation", "test")])["text"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)

    todo = texts
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run on part of the data
        todo = texts[:subset]
    print(f"[preflight] total_items={len(texts)} epochs=1", flush=True)  # preflight: progress
    start = time.time()
    parts = []
    for i in range(0, len(todo), args.chunk):
        parts.append(model.encode(todo[i:i + args.chunk], batch_size=args.batch_size, convert_to_numpy=True))
        print(f"[preflight] step={len(parts)} items={min(i + args.chunk, len(todo))}", flush=True)  # preflight
    emb = np.concatenate(parts)
    print(f"embedded {len(emb)} texts, dim {emb.shape[1]}, {time.time() - start:.0f}s", flush=True)

    Path("results").mkdir(exist_ok=True)
    np.save(f"results/embeddings_{args.model.split('/')[-1]}.npy", emb)
    Path("results/metrics.json").write_text(json.dumps({"n_texts": len(emb), "dim": int(emb.shape[1]),
                                                        "mean_norm": float(np.linalg.norm(emb, axis=1).mean())}))


if __name__ == "__main__":
    main()
