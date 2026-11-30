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
    return words, ([fg] if fg is not None and fg.any() else [])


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
        kk = max(k, int(0.10 * float(mk.sum()) ** 0.5) | 1)
        m = np.maximum(m, cv2.dilate(mk.astype(np.uint8) * 255, np.ones((kk, kk), np.uint8)))
    return m


def clean(img, foreground, max_side=1536, passes=2):
    """Returns (clean_picture, mask_picture, info). A second pass looks again at the cleaned picture for anything left over."""
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    cur, total, info = img, None, {"text_boxes": 0, "objects": []}
    for _ in range(passes):
        words, masks = find_masks(cur, foreground)
        if not words and not masks:
            break
        mask = build_mask(cur, words, masks)
        total = mask if total is None else np.maximum(total, mask)
        cur = _get_lama()(cur, Image.fromarray(mask)).convert("RGB").crop((0, 0, img.width, img.height))
        info["text_boxes"] += len(words)
        info["objects"] += [int(m.sum()) for m in masks]
    if total is None:
        total = np.zeros((img.height, img.width), np.uint8)
    return cur, Image.fromarray(total), info
