"""Fine-tune an ImageNet CNN to classify lab images: pathology, blood cells, skin lesions, abdominal CT, satellite.

Written the way an imaging lab's script usually looks: the MedMNIST getting-started recipe, torchvision models and
transforms, a validation pass after every epoch, and the final model and metrics saved at the end.

  pathmnist    colon tissue patches from H&E slides, 9 classes (Kather et al. 2019)        pathology
  bloodmnist   peripheral blood cell microscopy, 8 classes (Acevedo et al. 2020)           hematology
  dermamnist   dermatoscope images of skin lesions, 7 classes (HAM10000)                   dermatology
  organamnist  abdominal CT slices, 11 organs (LiTS)                                       radiology
  eurosat      Sentinel-2 satellite patches, 10 land-use classes (Helber et al. 2019)      earth science
"""
import argparse
import json
import os
import time
from pathlib import Path

import medmnist
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset

N_CLASSES = {"pathmnist": 9, "bloodmnist": 8, "dermamnist": 7, "organamnist": 11, "eurosat": 10}
WEIGHTS = {"resnet18": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}


class WithTransform(Dataset):
    def __init__(self, base, idx, tf):
        self.base, self.idx, self.tf = base, idx, tf

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.base[self.idx[i]]
        return self.tf(img), y


def load(name, root, size, train_tf, val_tf):
    if name == "eurosat":
        full = torchvision.datasets.EuroSAT(root)  # 27,000 JPEGs, 64x64; no official split
        perm = torch.randperm(len(full), generator=torch.Generator().manual_seed(0)).tolist()
        cut = int(0.8 * len(full))
        return WithTransform(full, perm[:cut], train_tf), WithTransform(full, perm[cut:], val_tf)
    cls = getattr(medmnist, medmnist.INFO[name]["python_class"])
    return (cls(split="train", size=size, root=root, transform=train_tf, as_rgb=True),
            cls(split="val", size=size, root=root, transform=val_tf, as_rgb=True))


def label(y):
    return torch.as_tensor(y).view(-1).long()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--dataset", default="pathmnist", choices=sorted(N_CLASSES))
    p.add_argument("--model", default="resnet18", choices=sorted(WEIGHTS))
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.environ.setdefault("TORCH_HOME", str(Path(args.data_dir) / "torch"))
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor(), norm])
    val_tf = T.Compose([T.ToTensor(), norm])
    train_set, val_set = load(args.dataset, args.data_dir, args.size, train_tf, val_tf)

    epochs = args.epochs
    data = train_set
    if subset := int(os.environ.get("PREFLIGHT_SUBSET", 0)):  # preflight: short test run on part of the data
        data, epochs = Subset(train_set, range(min(subset, len(train_set)))), 1
    train_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=256, num_workers=args.num_workers)

    model = getattr(torchvision.models, args.model)(weights=WEIGHTS[args.model])
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES[args.dataset])
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"[preflight] total_items={len(train_set)} epochs={args.epochs}", flush=True)  # preflight: progress
    step = seen = 0
    start = time.time()
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), label(y).to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            seen += len(y)
            print(f"[preflight] step={step} items={seen}", flush=True)  # preflight: progress

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == label(y)).sum().item()
                total += len(pred)
        val_acc = correct / total
        print(f"epoch {epoch + 1}/{epochs} loss={loss.item():.4f} val_acc={val_acc:.4f} "
              f"elapsed={time.time() - start:.0f}s", flush=True)

    Path("results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"results/{args.model}_{args.dataset}.pt")
    Path("results/metrics.json").write_text(json.dumps({"val_acc": val_acc, "epochs": epochs}))


if __name__ == "__main__":
    main()
