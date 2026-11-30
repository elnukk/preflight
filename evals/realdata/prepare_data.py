"""Download the public datasets and pretrained models the real-data jobs use, once, into one folder.

    python evals/realdata/prepare_data.py --data-dir /data                  # what the Modal run does
    python evals/realdata/prepare_data.py --data-dir ./data --small         # quick local test (smaller files)

Datasets (all public; licenses allow research use):
  PathMNIST, BloodMNIST, DermaMNIST, OrganAMNIST   MedMNIST v2 (Yang et al. 2023), CC BY 4.0; 64x64 px (28 with --small)
  EuroSAT RGB                                      Helber et al. 2019, MIT; 27k Sentinel-2 patches
  Sleep-EDF Expanded, sleep cassette               Kemp et al. 2000, PhysioNet, ODC-By; first night of 12 people (2)
  GoEmotions                                       Demszky et al. 2020, Apache-2.0
  TweetEval sentiment                              Rosenthal et al. 2017 / Barbieri et al. 2020
Models: ResNet-18/50 (ImageNet), DistilBERT, RoBERTa-base, all-MiniLM-L6-v2, all-mpnet-base-v2.

Jobs read only from this folder and never touch the network, like a job on a cluster node.
"""
import argparse
import os
from pathlib import Path

MEDMNIST = ["pathmnist", "bloodmnist", "dermamnist", "organamnist"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    ap.add_argument("--small", action="store_true", help="small versions and small models only, for a laptop test")
    ap.add_argument("--only", default="", help="images, sleep, text or embed")
    args = ap.parse_args()
    root = Path(args.data_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(root / "torch"))
    os.environ.setdefault("HF_HOME", str(root / "hf"))
    want = lambda part: not args.only or args.only == part  # noqa: E731

    if want("images"):
        import medmnist
        import torchvision

        size = 28 if args.small else 64
        for name in MEDMNIST:
            cls = getattr(medmnist, medmnist.INFO[name]["python_class"])
            for split in ("train", "val"):
                cls(split=split, size=size, root=str(root), download=True)
        torchvision.datasets.EuroSAT(str(root), download=True)
        torchvision.models.resnet18(weights="IMAGENET1K_V1")
        if not args.small:
            torchvision.models.resnet50(weights="IMAGENET1K_V2")
        print(f"images: {', '.join(MEDMNIST)} ({size}px) and EuroSAT ready", flush=True)

    if want("sleep"):
        import mne

        n = 2 if args.small else 12
        files = mne.datasets.sleep_physionet.age.fetch_data(subjects=list(range(n)), recording=[1],
                                                            path=str(root / "mne"), on_missing="warn")
        print(f"sleep: {len(files)} nights ready", flush=True)

    if want("text") or want("embed"):
        from datasets import load_dataset

        load_dataset("google-research-datasets/go_emotions", "simplified")
        load_dataset("cardiffnlp/tweet_eval", "sentiment")
        print("text: GoEmotions and TweetEval ready", flush=True)

    if want("text"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        for name in ["distilbert-base-uncased"] + ([] if args.small else ["roberta-base"]):
            AutoTokenizer.from_pretrained(name)
            AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
        print("text: language models ready", flush=True)

    if want("embed"):
        from sentence_transformers import SentenceTransformer

        for name in ["sentence-transformers/all-MiniLM-L6-v2"] + ([] if args.small else
                                                                  ["sentence-transformers/all-mpnet-base-v2"]):
            SentenceTransformer(name)
        print("embed: sentence-transformer models ready", flush=True)


if __name__ == "__main__":
    main()
