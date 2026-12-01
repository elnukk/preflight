"""Compare the new train.py against the original on synthetic BloodMNIST-shaped data."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

here = Path(__file__).parent
proj = here.parent
(here / "data").mkdir(exist_ok=True)
rng = np.random.default_rng(1)
mk = lambda n: (rng.integers(0, 256, (n, 28, 28, 3), dtype=np.uint8), rng.integers(0, 8, (n, 1)))
tr, trl = mk(11959); va, val = mk(1712)
np.savez(here / "data/bloodmnist.npz", train_images=tr, train_labels=trl, val_images=va, val_labels=val)


def stain_normalize_orig(img):
    x = img.astype(np.float32) / 255.0
    od = -np.log(np.clip(x, 1e-3, 1.0))
    out = np.empty_like(od)
    for c in range(3):
        for r in range(od.shape[0]):
            row = od[r, :, c]
            lo, hi = np.percentile(row, [2, 98])
            out[r, :, c] = np.clip((row - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    out = (out + np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 5.0
    return out.transpose(2, 0, 1).astype(np.float32)


sys.path.insert(0, str(proj))
from train import stain_normalize_batch

t = time.time(); a = np.stack([stain_normalize_orig(i) for i in tr]); t1 = time.time() - t
t = time.time(); b = stain_normalize_batch(tr); t2 = time.time() - t
print("preprocessing bitwise equal:", np.array_equal(a, b), "max diff:", np.abs(a - b).max())
print(f"old {t1 / len(tr) * 1e3:.2f} ms/img, new {t2 / len(tr) * 1e3:.4f} ms/img")

# End-to-end: original train.py (reconstructed from the per-image Dataset) vs new, on CPU.
orig_src = (proj / "train.py").read_text()
results = {}
for name in ["new", "orig"]:
    wd = here / name
    wd.mkdir(exist_ok=True)
    if name == "orig":
        src = Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else None
        if src is None:
            continue
        (wd / "train.py").write_text(src)
        script = wd / "train.py"
    else:
        script = proj / "train.py"
    t = time.time()
    subprocess.run([sys.executable, str(script), "--data-dir", str(here / "data")], cwd=wd, check=True,
                   stdout=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    results[name] = (json.loads((wd / "results/metrics.json").read_text()), time.time() - t)
    print(name, results[name])
