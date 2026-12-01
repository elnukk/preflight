import importlib.util
import os

import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace(".", "_"), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old, new = load("train.py"), load("train.candidate.py")
d = np.load(os.path.join(os.environ.get("DATA_DIR", "data"), "bloodmnist.npz"))
for split in ["train_images", "val_images"]:
    imgs = d[split]
    batch = new.stain_normalize(imgs)
    idx = range(0, len(imgs), 7)  # every 7th image against the original loop
    eq = all(np.array_equal(old.stain_normalize(imgs[i]), batch[i]) for i in idx)
    print(split, "bitwise equal on", len(idx), "images:", eq)
