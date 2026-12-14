"""Temperature scaling of the final model on VALIDATION probabilities.

Run from the repository root (after predict_val.py, which creates the *_val_probs.csv files):
    python model/experiments/calibrate.py --model efficientnet_b0

What it does
  1. Reads data/predictions/<model>_val_probs.csv and <model>_test_probs.csv.
  2. Recovers logits from the saved probabilities (log p is the logit up to a constant,
     and softmax does not change when a constant is added, so this is exact).
  3. Fits one temperature T on the validation set by minimizing the log loss.
  4. Reports log loss, Brier score and expected calibration error (ECE, 15 bins)
     before and after, on validation (fit) and on test (not used for fitting).
  5. Saves a reliability diagram, model/calibration.json with T, and calibrated copies of the
     probability files (<model>_val_probs_cal.csv, <model>_test_probs_cal.csv) for the thresholds.

Why validation: T is a tuning parameter, so it must not be fitted on the test set.
Important: after T is applied in predict(), all probabilities change, so the urgency
score and the 0.18 thresholds change too. Freeze T first, then re-tune the thresholds.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
PCOLS = [f"p_{c}" for c in CLASSES]


def load(path):
    df = pd.read_csv(path)
    missing = [c for c in PCOLS + ["label"] if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}; found {list(df.columns)}")
    p = df[PCOLS].to_numpy(dtype=np.float64)
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise SystemExit(f"{path}: labels not in {CLASSES}")
    return np.log(np.clip(p, 1e-12, 1.0)), y.astype(int)


def softmax(z, T):
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(p, y):
    onehot = np.eye(p.shape[1])[y]
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def ece(p, y, bins=15):
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability(ax, p, y, title, bins=10):
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.plot(xs, ys, "o-", color="#4C78A8")
    ax.set_xlim(0.2, 1.02); ax.set_ylim(0.2, 1.02)
    ax.set_xlabel("Mean confidence in bin"); ax.set_ylabel("Accuracy in bin")
    ax.set_title(f"{title}\nECE = {ece(p, y):.4f}", fontsize=10)
    ax.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--pred-dir", default="data/predictions")
    ap.add_argument("--out-dir", default="analysis/calibration")
    args = ap.parse_args()

    pdir = Path(args.pred_dir)
    zv, yv = load(pdir / f"{args.model}_val_probs.csv")
    zt, yt = load(pdir / f"{args.model}_test_probs.csv")

    res = minimize_scalar(lambda T: nll(softmax(zv, T), yv), bounds=(0.05, 10.0), method="bounded")
    T = float(res.x)

    rows = []
    for name, z, y in [("validation (fit)", zv, yv), ("test (not used)", zt, yt)]:
        for tag, TT in [("before", 1.0), ("after", T)]:
            p = softmax(z, TT)
            rows.append({"set": name, "calibration": tag, "log_loss": round(nll(p, y), 4),
                         "brier": round(brier(p, y), 4), "ECE": round(ece(p, y), 4),
                         "accuracy": round(float((p.argmax(1) == y).mean()), 4),
                         "mean_confidence": round(float(p.max(1).mean()), 4)})
    table = pd.DataFrame(rows)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{args.model}_calibration.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), dpi=200)
    reliability(ax[0], softmax(zt, 1.0), yt, "Test set, before (T = 1)")
    reliability(ax[1], softmax(zt, T), yt, f"Test set, after (T = {T:.2f})")
    fig.tight_layout(); fig.savefig(out / f"{args.model}_reliability.png")

    # calibrated copies of the probability files, for the threshold tuning and the simulation
    for split in ["val", "test"]:
        src = pdir / f"{args.model}_{split}_probs.csv"
        df = pd.read_csv(src)
        z = np.log(np.clip(df[PCOLS].to_numpy(dtype=np.float64), 1e-12, 1.0))
        df[PCOLS] = softmax(z, T)
        df["pred"] = [CLASSES[i] for i in df[PCOLS].to_numpy().argmax(1)]
        df.to_csv(pdir / f"{args.model}_{split}_probs_cal.csv", index=False)

    Path("model").mkdir(exist_ok=True)
    json.dump({"model": args.model, "temperature": round(T, 4), "fitted_on": "validation"},
              open("model/calibration.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print(f"\nFitted temperature T = {T:.3f}  (T > 1 means the model was overconfident)\n")
    print(table.to_string(index=False))
    print(f"\nSaved {out / (args.model + '_calibration.csv')}, the reliability diagram and model/calibration.json")
    print(f"Also saved calibrated copies: {pdir}/{args.model}_val_probs_cal.csv and _test_probs_cal.csv")
    print("Accuracy must be identical before and after (T does not change the predicted class).")


if __name__ == "__main__":
    main()