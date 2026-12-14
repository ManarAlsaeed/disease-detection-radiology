"""Input check: "does this image look like the chest X-rays the model was trained on?"

Method (feature distance, no extra labels needed)
  1. Take the 1280-number feature vector that EfficientNet-B0 computes just before its last layer.
  2. On the TRAIN set, fit one mean per class and one shared covariance (with shrinkage).
  3. The score of an image is its smallest Mahalanobis distance to the four class means.
  4. The warning threshold is a percentile of the scores of the VALIDATION images, for example the 99.5th:
     about 0.5% of normal validation X-rays would be flagged by construction.
  5. Images that are flagged get a warning in predict(); the application then holds them for confirmation.

Run from the repository root (with the .venv active):
    python model/experiments/ood.py
    python model/experiments/ood.py --eval-dir lamp=phone_test/not_xray --eval-dir phone=phone_test/photos
    python model/experiments/ood.py --cifar 200          # optional: 200 CIFAR-10 pictures as non-X-rays

--eval-dir LABEL=FOLDER can be repeated. Put photos of objects (lamp, desk, face, book, ...) in one
folder and phone photos of real X-rays in another, so the script reports:
  - how many non-X-rays are caught (want: high), and
  - how many real X-rays (also phone photos of them) are wrongly flagged (want: low).

Outputs
  model/ood_stats.npz            class means, precision matrix, threshold (used by predict.py)
  analysis/ood/ood_scores.csv    one row per image
  analysis/ood/ood_summary.csv   flagged share per group
  analysis/ood/ood_scores.png    histogram of the scores

Limits: a distance in feature space is a heuristic, not a proof. Close-up photos of a screen can look
unlike the training images and be flagged even if they are real X-rays; this is measured with the phone
photos. The check must be reported together with these numbers.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # avoids "OpenBLAS memory allocation failed" on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data import CLASSES, get_transforms
from train import build_model

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT = REPO_ROOT / "model" / "checkpoints" / "efficientnet_b0_8ep_best.pt"
OUT_STATS = REPO_ROOT / "model" / "ood_stats.npz"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class PathDataset(Dataset):
    """Same preprocessing as predict(): RGB -> grayscale -> RGB -> resize, normalize."""

    def __init__(self, items):
        self.items = items                      # list of paths or PIL images
        self.tf = get_transforms(train=False)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        try:
            it = self.items[i]
            img = it if isinstance(it, Image.Image) else Image.open(it)
            img = img.convert("RGB").convert("L").convert("RGB")
            return self.tf(img), 1
        except Exception:
            return torch.zeros(3, 224, 224), 0


@torch.no_grad()
def extract(model, items, batch_size=32, desc="features"):
    loader = DataLoader(PathDataset(items), batch_size=batch_size, shuffle=False, num_workers=0)
    feats, ok = [], []
    for x, good in tqdm(loader, desc=desc, leave=False):
        f = model.avgpool(model.features(x.to(DEVICE))).flatten(1)
        feats.append(f.float().cpu().numpy())
        ok.append(good.numpy())
    feats, ok = np.concatenate(feats), np.concatenate(ok).astype(bool)
    return feats, ok


def ledoit_wolf_precision(centered, chunk=1000):
    """Ledoit-Wolf shrunk covariance (target: mean variance times identity) and its inverse.
    Same formula as sklearn's LedoitWolf, but computed in small chunks in float64, so it needs
    little memory (sklearn tried to allocate several large arrays and failed on a laptop)."""
    n, p = centered.shape
    S = np.zeros((p, p), dtype=np.float64)
    sum4 = 0.0
    for i in range(0, n, chunk):
        c = centered[i:i + chunk].astype(np.float64)
        S += c.T @ c
        sum4 += float(((c ** 2).sum(axis=1) ** 2).sum())
    S /= n
    mu = np.trace(S) / p
    d2 = float(((S - mu * np.eye(p)) ** 2).sum())
    b2 = min((sum4 - n * float((S ** 2).sum())) / n ** 2, d2)
    shrinkage = max(b2 / d2, 1e-3)
    cov = (1.0 - shrinkage) * S + shrinkage * mu * np.eye(p)
    return np.linalg.inv(cov), shrinkage


def mahalanobis_min(feats, means, prec):
    scores = []
    for m in means:
        d = (feats - m).astype(np.float64)
        scores.append(((d @ prec) * d).sum(axis=1))
    return np.min(np.stack(scores, axis=1), axis=1)


def list_images(folder):
    p = Path(folder)
    if not p.exists():
        raise SystemExit(f"Folder not found: {folder}")
    return sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in EXT)


def load_model():
    m = build_model("efficientnet_b0")
    m.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))
    return m.to(DEVICE).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--percentile", type=float, default=99.5, help="threshold = this percentile of the validation scores")
    ap.add_argument("--eval-dir", action="append", default=[], metavar="LABEL=FOLDER")
    ap.add_argument("--cifar", type=int, default=0, help="also test N CIFAR-10 pictures as non-X-rays (downloads 170 MB once)")
    ap.add_argument("--max-train", type=int, default=0, help="use only N train images to fit (0 = all; for a quick test)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--refit", action="store_true", help="ignore the saved feature cache and extract all features again")
    args = ap.parse_args()

    # check the extra folders BEFORE the slow part, so a typo does not cost several minutes
    extra = []
    for spec in args.eval_dir:
        label, _, folder = spec.partition("=")
        if not folder:
            raise SystemExit(f"--eval-dir needs LABEL=FOLDER, got {spec!r}")
        imgs = list_images(folder)
        if not imgs:
            raise SystemExit(f"No images (jpg, png, ...) found in {folder}")
        extra.append((label, imgs))

    model = load_model()
    tr = pd.read_csv("data/splits/train.csv")
    va = pd.read_csv("data/splits/val.csv")
    te = pd.read_csv("data/splits/test.csv")
    if args.max_train:
        tr = tr.sample(min(args.max_train, len(tr)), random_state=0)

    # 1) features of train / validation / test (cached: the next run takes seconds)
    cache = REPO_ROOT / "data" / "ood_features.npz"
    if cache.exists() and not args.refit and not args.max_train:
        z = np.load(cache)
        ftr, ytr, fva, ok_va, fte, ok_te = z["ftr"], z["ytr"], z["fva"], z["ok_va"], z["fte"], z["ok_te"]
        print(f"Loaded cached features from {cache} (use --refit to compute them again)")
    else:
        ftr, ok = extract(model, tr["path"].tolist(), args.batch_size, "train features")
        tr = tr[ok]; ftr = ftr[ok]
        ytr = tr["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        fva, ok_va = extract(model, va["path"].tolist(), args.batch_size, "validation features")
        fte, ok_te = extract(model, te["path"].tolist(), args.batch_size, "test features")
        if not args.max_train:
            np.savez(cache, ftr=ftr, ytr=ytr, fva=fva, ok_va=ok_va, fte=fte, ok_te=ok_te)
    means = np.stack([ftr[ytr == i].mean(axis=0) for i in range(len(CLASSES))])
    centered = ftr - means[ytr]
    prec, shrink = ledoit_wolf_precision(centered)
    print(f"Fitted on {len(ftr)} train images, feature size {ftr.shape[1]}, shrinkage {shrink:.3f}")

    # 2) threshold on validation
    s_val = mahalanobis_min(fva[ok_va], means, prec)
    thr = float(np.percentile(s_val, args.percentile))
    print(f"Threshold = {args.percentile}th percentile of {len(s_val)} validation scores = {thr:.1f}")

    groups = {"validation (in-distribution)": s_val}
    groups["test (in-distribution)"] = mahalanobis_min(fte[ok_te], means, prec)

    paths = {"validation (in-distribution)": [p for p, g in zip(va["path"], ok_va) if g],
             "test (in-distribution)": [p for p, g in zip(te["path"], ok_te) if g]}

    # 3) extra groups
    for label, imgs in extra:
        f, ok = extract(model, imgs, args.batch_size, label)
        groups[label] = mahalanobis_min(f[ok], means, prec)
        paths[label] = [p for p, g in zip(imgs, ok) if g]
    if args.cifar:
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(root="data/cifar", train=False, download=True)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(ds), args.cifar, replace=False)
        imgs = [ds[int(i)][0] for i in idx]
        f, ok = extract(model, imgs, args.batch_size, "cifar")
        groups["CIFAR-10 pictures"] = mahalanobis_min(f[ok], means, prec)
        paths["CIFAR-10 pictures"] = [f"cifar10_{int(i)}" for i in idx]

    # 4) report
    rows, lines = [], []
    for g, s in groups.items():
        rows.append({"group": g, "n": len(s), "flagged": int((s > thr).sum()),
                     "flagged_share": round(float((s > thr).mean()), 4),
                     "median_score": round(float(np.median(s)), 1)})
    summary = pd.DataFrame(rows)
    out = REPO_ROOT / "analysis" / "ood"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "ood_summary.csv", index=False)
    pd.DataFrame([{"group": g, "path": p, "score": float(sc), "flagged": bool(sc > thr)}
                  for g in groups for p, sc in zip(paths.get(g, [""] * len(groups[g])), groups[g])]
                 ).to_csv(out / "ood_scores.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nShare of images flagged as 'may not be a chest X-ray' (threshold {:.1f}):\n".format(thr))
    print(summary.to_string(index=False))
    others = [g for g in groups if "in-distribution" not in g]
    for g in others:
        y = np.r_[np.zeros(len(s_val)), np.ones(len(groups[g]))]
        auc = roc_auc_score(y, np.r_[s_val, groups[g]])
        print(f"AUROC validation X-rays vs {g}: {auc:.3f}")

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    allv = np.concatenate(list(groups.values()))
    bins = np.logspace(np.log10(max(allv.min(), 1e-3)), np.log10(allv.max() * 1.05), 60)
    for g, s in groups.items():
        ax.hist(s, bins=bins, alpha=0.55, label=f"{g} (n={len(s)})", density=True)
    ax.axvline(thr, color="black", ls="--", lw=1.2, label=f"threshold ({args.percentile}th pct. of validation)")
    ax.set_xscale("log"); ax.set_xlabel("Distance score (log scale)"); ax.set_ylabel("Density")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out / "ood_scores.png")

    np.savez(OUT_STATS, means=means.astype(np.float32), precision=prec.astype(np.float32),
             threshold=np.float32(thr), percentile=np.float32(args.percentile))
    print(f"\nSaved {OUT_STATS}, {out / 'ood_scores.csv'}, {out / 'ood_summary.csv'}, {out / 'ood_scores.png'}")
    print("Remember: report the flagged share of REAL X-rays (validation and phone photos) next to the share of non-X-rays caught.")


if __name__ == "__main__":
    main()