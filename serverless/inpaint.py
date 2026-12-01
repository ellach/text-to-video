"""Clean an ad template: erase text, logos, people and products, keeping every other pixel exactly as it was.
Algorithms: EasyOCR boxes (text), Grounding DINO + SAM masks (people, products, logos), LaMa inpainting (fills the holes)."""
import os
import numpy as np
from PIL import Image

_lama = {}


def _get_lama():
    if "m" not in _lama:
        vol = "/runpod-volume"
        if os.path.isdir(vol):
            os.environ.setdefault("TORCH_HOME", os.path.join(vol, "torch"))
        from simple_lama_inpainting import SimpleLama
        _lama["m"] = SimpleLama()
    return _lama["m"]


def find_masks(img, foreground):
    """Text boxes (OCR, any language) and the foreground: whatever stands out from the backdrop (people, products, a coin...).
    No list of object names: the foreground model decides what is an object and what is the backdrop."""
    import template_models as TM
    words = TM.ocr(img)
    fg = foreground(img)
    masks = [fg] if fg is not None and fg.any() else []
    # logos and brand marks are flat graphics, so the foreground model often misses them: ask the detector for them by name
    for d in TM.detect(img, "a logo. a watermark. a brand mark.", 0.25, 0.2):
        x0, y0, x1, y1 = [int(v) for v in d["box"]]
        if (x1 - x0) * (y1 - y0) < 0.25 * img.width * img.height:
            m = np.zeros((img.height, img.width), bool)
            m[max(0, y0):y1, max(0, x0):x1] = True
            masks.append(m)
    return words, masks


def build_mask(img, words, masks, grow=0.012):
    import cv2
    W, H = img.size
    m = np.zeros((H, W), np.uint8)
    for w in words:
        x0, y0, x1, y1 = [int(v) for v in w["box"]]
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 255
    k = max(3, int(grow * max(W, H)) | 1)
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    for mk in masks:
        # grow every object by a share of its own size, so halos and soft edges around big objects are erased too
        kk = max(k, int(0.06 * float(mk.sum()) ** 0.5) | 1)
        m = np.maximum(m, cv2.dilate(mk.astype(np.uint8) * 255, np.ones((kk, kk), np.uint8)))
    return _add_shadows(img, m)


def _add_shadows(img, m):
    """Objects leave soft shadows on the backdrop that no object detector marks. Next to the erased area, anything clearly darker
    than the backdrop around it (and connected to the erased area) is a shadow: erase it too."""
    import cv2
    W, H = img.size
    if not m.any():
        return m
    lum = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lum = cv2.GaussianBlur(lum, (0, 0), 2.0)
    r = max(9, int(0.07 * max(W, H)) | 1)
    near = cv2.dilate(m, np.ones((r, r), np.uint8)) > 0
    far = cv2.dilate(m, np.ones((r * 2 + 1, r * 2 + 1), np.uint8)) > 0
    ring = far & ~near
    if ring.sum() < 100:
        return m
    ref = float(np.median(lum[ring]))
    cand = (near & (m == 0) & (lum < ref - 10)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab = cv2.connectedComponents(np.maximum(cand, (m > 0).astype(np.uint8)))
    touching = set(np.unique(lab[m > 0])) - {0}
    shadow = np.isin(lab, list(touching)) & (m == 0)
    shadow = cv2.dilate(shadow.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    return np.maximum(m, shadow)


def smooth_backdrop(img, mask, margin=0.05):
    """A smooth colour field for the erased area, made ONLY from clean pixels far from anything erased (the pixels next to an
    object carry its shadow and edge colours, so they are not used). Works at a small size, from fine to coarse: where there are
    no clean pixels close by, it looks further away."""
    import cv2
    W, H = img.size
    sw = 128
    sh = max(8, int(round(H * sw / W)))
    small = cv2.resize(np.asarray(img, np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    k = max(3, int(margin * sw) | 1)
    bad = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    w = (~bad).astype(np.float32)
    if w.sum() < 20:                      # almost everything is erased: use whatever is not erased
        w = (~m).astype(np.float32)
    field = np.zeros_like(small)
    have = np.zeros((sh, sw), bool)
    for sigma in (2, 4, 8, 16, 32, 64):
        num = cv2.GaussianBlur(small * w[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(w, (0, 0), sigma)
        ok = (den > 0.05) & ~have
        field[ok] = num[ok] / den[ok][:, None]
        have |= ok
    if not have.all():
        field[~have] = small[w > 0].mean(0) if (w > 0).any() else 128
    field = cv2.GaussianBlur(field, (0, 0), 2)
    return cv2.resize(field, (W, H), interpolation=cv2.INTER_CUBIC)


def _blend(orig, field, mask):
    """The smooth backdrop goes into the erased area with a soft edge, with the picture's own grain added so it does not look flat."""
    import cv2
    o = np.asarray(orig, np.float32)
    keep = mask == 0
    gray = cv2.cvtColor(np.asarray(orig), cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    sigma = float(hf[keep].std()) if keep.sum() > 100 else 0.0
    f = field + np.random.default_rng(0).normal(0, min(sigma, 5.0), field.shape[:2])[..., None]
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 4.0)[..., None]
    return Image.fromarray(np.clip(o * (1 - soft) + f * soft, 0, 255).astype(np.uint8))


def clean(img, foreground, max_side=1536, passes=2):
    """Returns (clean_picture, mask_picture, info). Text, logos and objects are erased and replaced by a smooth backdrop;
    a second pass looks again at the cleaned picture for anything left over."""
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    cur, total, info = img, None, {"text_boxes": 0, "objects": []}
    for _ in range(passes):
        words, masks = find_masks(cur, foreground)
        if not words and not masks:
            break
        mask = build_mask(cur, words, masks)
        total = mask if total is None else np.maximum(total, mask)
        cur = _blend(cur, smooth_backdrop(cur, mask), mask)
        info["text_boxes"] += len(words)
        info["objects"] += [int(m.sum()) for m in masks]
    if total is None:
        total = np.zeros((img.height, img.width), np.uint8)
    return cur, Image.fromarray(total), info
