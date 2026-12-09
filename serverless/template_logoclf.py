"""Logo versus plain text, LEARNED from examples instead of hand-written rules.

A crop of the template is described by (1) the CLIP picture embedding of the crop and (2) a few pixel measurements (how much of the crop
is ink, how many main colours the ink has, how big the biggest solid shape is: a logo with a drawing or a tile has colours and solid
shapes, plain lettering does not). A small logistic classifier, trained on thousands of real logos and rendered headlines
(train_logoclf.py), turns that into P(logo). The weights are one small json file; without it the caller keeps CLIP's zero-shot guess.
"""
import json
import os
from collections import Counter

import numpy as np

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo_clf.json")
_w = {}
STATUS = ["no weights file"]


def pixel_feats(img):
    """4 numbers describing how 'drawn' a crop is."""
    import cv2
    im = img.convert("RGB")
    s = 160.0 / max(im.size)
    if s < 1:
        im = im.resize((max(8, int(im.width * s)), max(8, int(im.height * s))))
    c = np.asarray(im).astype(np.float32)
    h, w = c.shape[:2]
    border = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]]).reshape(-1, 3)
    bg = np.median(border, axis=0)
    ink = np.linalg.norm(c - bg, axis=2) > 40
    fill = float(ink.mean())
    if ink.any():
        q = (c[ink] // 48).astype(int)
        cnt = Counter(map(tuple, q))
        tot = max(1, len(q))
        main = sum(1 for v in cnt.values() if v / tot >= 0.08)
        n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        big = float(st[1:, 4].max()) / (h * w) if n > 1 else 0.0
    else:
        main, big = 0, 0.0
    return [fill, float(main) / 6.0, big, float(np.log(max(0.1, w / float(h))))]


def embed(crops):
    import torch
    import template_clip as CL
    m = CL._load()
    out = []
    for i in range(0, len(crops), 64):
        inp = m["proc"](images=crops[i:i + 64], return_tensors="pt").to(m["dev"])
        with torch.no_grad():
            e = m["model"].get_image_features(**inp)
            e = e / e.norm(dim=-1, keepdim=True)
        out.append(e.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def features(crops):
    e = embed(crops)
    p = np.array([pixel_feats(c) for c in crops], np.float32)
    return np.concatenate([e, p], axis=1)


def load():
    if "w" in _w:
        return _w["w"]
    try:
        with open(WEIGHTS) as f:
            d = json.load(f)
        _w["w"] = {k: (np.array(v, np.float32) if isinstance(v, list) else v) for k, v in d.items()}
        STATUS[0] = "ok (%s)" % _w["w"].get("metrics", "")
    except Exception as e:
        _w["w"] = None
        STATUS[0] = "no weights: " + repr(e)[:80]
    return _w["w"]


def probs(crops):
    """P(logo) for each PIL crop, or None when no trained classifier is present."""
    w = load()
    if w is None or not crops:
        return None
    x = (features(crops) - w["mean"]) / w["std"]
    z = x @ w["coef"] + float(w["bias"])
    return [float(v) for v in 1.0 / (1.0 + np.exp(-z))]
