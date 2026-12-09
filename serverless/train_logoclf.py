"""Trains the logo-vs-text classifier on logo_data/logo and logo_data/text (crops), writes logo_clf.json. Run at image build time:
  python train_logoclf.py [data_dir]      (never fails the build: the worker falls back to CLIP's zero-shot guess)"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

import template_logoclf as LC


def main(data="logo_data"):
    L = sorted(glob.glob(os.path.join(data, "logo", "*.jpg")))
    T = sorted(glob.glob(os.path.join(data, "text", "*.jpg")))
    print("[train] logos", len(L), "texts", len(T), flush=True)
    files = L + T
    y = np.array([1] * len(L) + [0] * len(T), np.float32)
    X = []
    for i in range(0, len(files), 128):
        X.append(LC.features([Image.open(f).convert("RGB") for f in files[i:i + 128]]))
    X = np.concatenate(X)
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mean) / std
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y))
    cut = int(0.85 * len(y))
    tr, va = idx[:cut], idx[cut:]

    def fit(Xt, yt, steps=600, lr=0.05, l2=1e-3):
        w = np.zeros(Xt.shape[1], np.float32)
        b = 0.0
        m, v, mb, vb = np.zeros_like(w), np.zeros_like(w), 0.0, 0.0
        for t in range(1, steps + 1):
            p = 1 / (1 + np.exp(-(Xt @ w + b)))
            g = Xt.T @ (p - yt) / len(yt) + l2 * w
            gb = float((p - yt).mean())
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        return w, b

    w, b = fit(Xs[tr], y[tr])
    pv = 1 / (1 + np.exp(-(Xs[va] @ w + b)))
    acc = float(((pv > 0.5) == (y[va] > 0.5)).mean())
    print("[train] held-out accuracy %.3f" % acc, flush=True)
    w, b = fit(Xs, y)                       # final model on everything
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo_clf.json")
    with open(out, "w") as f:
        json.dump({"coef": w.tolist(), "bias": float(b), "mean": mean.tolist(), "std": std.tolist(), "metrics": "held-out accuracy %.3f on %d crops" % (acc, len(y))}, f)
    print("[train] wrote", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logo_data")
