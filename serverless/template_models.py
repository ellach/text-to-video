"""The algorithms only. Each function runs one model on a picture and returns that model's raw output.
No rules, no roles, no filtering, no layouts: what to do with the results is up to the caller.

  ocr(img)                  EasyOCR text DETECTOR (any script) + Tesseract READER (Hebrew + English; add languages in OCR_LANGS)
  detect(img, prompt)       Grounding DINO: boxes for whatever the text prompt names ("a person. a logo. confetti.")
  segment(img, boxes)       SAM: an exact mask for each box
  segment_all(img)          SAM automatic mode: every mask SAM can find
  cutout(img)               BiRefNet: the subject without its background (see handler.py, task "cutout")

Models: EasyOCR (Apache-2.0), Tesseract (Apache-2.0), IDEA-Research/grounding-dino-base (Apache-2.0),
        facebook/sam-vit-base (Apache-2.0).  Surya OCR is NOT used: GPL code and non-commercial weights.
"""
import os
import base64
import io

import numpy as np

OCR_LANGS = os.environ.get("OCR_LANGS", "heb+eng")                      # Tesseract language codes
DINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam-vit-base"
_models = {}


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _easyocr():
    if "ocr" not in _models:
        import easyocr
        # no Hebrew recogniser exists in EasyOCR, but its detector (CRAFT) finds text in any script
        _models["ocr"] = easyocr.Reader(["en"], gpu=_device() == "cuda", verbose=False)
    return _models["ocr"]


def _dino():
    if "dino" not in _models:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        _models["dino"] = (AutoProcessor.from_pretrained(DINO_ID), AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(_device()).eval())
    return _models["dino"]


def _sam():
    if "sam" not in _models:
        from transformers import SamModel, SamProcessor
        _models["sam"] = (SamProcessor.from_pretrained(SAM_ID), SamModel.from_pretrained(SAM_ID).to(_device()).eval())
    return _models["sam"]


def mask_png(mask):
    """A boolean HxW mask as a PNG data URL (white = inside)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray((mask.astype(np.uint8)) * 255, "L").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_memo = {}


def _memoized(fn):
    """The same picture is often asked the same question several times in one job (erasing runs it again for every step): answer from memory."""
    import copy
    import hashlib
    import time

    def wrapper(img, *a, **k):
        try:
            im = img.convert("RGB")
            key = (fn.__name__, im.size, hashlib.md5(im.tobytes()).hexdigest(), a, tuple(sorted(k.items())))
        except Exception:
            return fn(img, *a, **k)
        if key in _memo:
            return copy.deepcopy(_memo[key])
        t0 = time.time()
        res = fn(img, *a, **k)
        print(f"[time] {fn.__name__} {time.time() - t0:.1f}s", flush=True)
        if len(_memo) > 24:
            _memo.pop(next(iter(_memo)))
        _memo[key] = copy.deepcopy(res)
        return res
    wrapper.__name__ = fn.__name__
    return wrapper


@_memoized
def ocr(img):
    """[{box:[x0,y0,x1,y1], text}] in pixels. Boxes come from the detector, text from Tesseract run on each box."""
    from PIL import Image
    read = os.environ.get("READ_TEXT") == "1"      # off by default: boxes work for every script, reading needs a language list
    if read:
        import pytesseract
    rgb = np.asarray(img.convert("RGB"))
    H, W = rgb.shape[:2]
    horizontal, free = _easyocr().detect(rgb, text_threshold=0.5, low_text=0.3, link_threshold=0.4, canvas_size=1280)   # same settings as the layout analysis, so every text it sees gets erased
    boxes = [[x0, y0, x1, y1] for x0, x1, y0, y1 in (horizontal[0] if horizontal else [])]
    for poly in (free[0] if free else []):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    out = []
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
        if x1 <= x0 or y1 <= y0:
            continue
        text = pytesseract.image_to_string(Image.fromarray(rgb[y0:y1, x0:x1]), lang=OCR_LANGS, config="--psm 7").strip() if read else ""
        out.append({"box": [x0, y0, x1, y1], "text": text})
    return out


@_memoized
def detect(img, prompt, threshold=0.25, text_threshold=0.2):
    """[{box:[x0,y0,x1,y1], label, score}] for the things the prompt names. Prompt: phrases ending with a dot."""
    import torch
    proc, model = _dino()
    img = img.convert("RGB")
    inputs = proc(images=img, text=prompt, return_tensors="pt").to(_device())
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=threshold, text_threshold=text_threshold, target_sizes=[img.size[::-1]])[0]
    labels = res.get("text_labels") or res.get("labels") or []
    return [{"box": [float(v) for v in b], "label": str(l), "score": float(s)}
            for b, s, l in zip(res["boxes"].cpu().numpy().tolist(), res["scores"].cpu().numpy().tolist(), labels)]


def segment(img, boxes):
    """One boolean mask (HxW) per box, from SAM."""
    import torch
    proc, model = _sam()
    img = img.convert("RGB")
    masks = []
    for b in boxes:
        inputs = proc(img, input_boxes=[[[float(v) for v in b]]], return_tensors="pt").to(_device())
        with torch.no_grad():
            res = model(**inputs, multimask_output=False)
        m = proc.image_processor.post_process_masks(res.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        masks.append(m[0, 0].numpy().astype(bool))
    return masks


def segment_all(img):
    """Every mask SAM's automatic mode finds: [bool HxW, ...]."""
    from transformers import pipeline
    proc, model = _sam()
    gen = pipeline("mask-generation", model=model, image_processor=proc.image_processor, device=0 if _device() == "cuda" else -1)
    return [np.asarray(m).astype(bool) for m in gen(img.convert("RGB"), points_per_batch=64)["masks"]]


def run(img, steps, prompt="a person. a logo. a product.", boxes=None, with_masks=False):
    """Run the chosen models and return their raw results as JSON-ready data. steps: any of "ocr", "detect", "segment", "segment_all"."""
    out = {"width": img.width, "height": img.height}
    if "ocr" in steps:
        out["ocr"] = ocr(img)
    if "detect" in steps:
        out["detections"] = detect(img, prompt)
    if "segment" in steps:
        bx = boxes or [d["box"] for d in out.get("detections", [])]
        ms = segment(img, bx)
        out["masks"] = [{"box": b, "area": int(m.sum()), **({"png": mask_png(m)} if with_masks else {})} for b, m in zip(bx, ms)]
    if "segment_all" in steps:
        ms = segment_all(img)
        out["all_masks"] = [{"area": int(m.sum()), "box": [int(np.where(m.any(0))[0].min()), int(np.where(m.any(1))[0].min()), int(np.where(m.any(0))[0].max()) + 1, int(np.where(m.any(1))[0].max()) + 1], **({"png": mask_png(m)} if with_masks else {})} for m in ms if m.any()]
    return out
