"""A small vision-language model (Qwen2-VL, Apache-2.0) that says what each found item IS FOR in an ad template.
It replaces guessing from pixel colours and shapes: the detectors find boxes, this model names their role.

  roles(img, items)  ->  {id: "headline"|"subtitle"|"body"|"button"|"label"|"logo"|"legal"|"other"}  (items: [{"id", "box", "kind"}])

Any failure (model not downloadable, out of memory, odd answer) returns None / skips the item, and the caller falls back to its rules.
Switch off with USE_VLM=0; change the model with VLM_ID.
"""
import os

import numpy as np

VLM_ID = os.environ.get("VLM_ID", "Qwen/Qwen2-VL-2B-Instruct")
_m = {}
TEXT_ROLES = ("headline", "subtitle", "body", "button", "label", "logo", "legal", "other")


def enabled():
    return os.environ.get("USE_VLM", "1") != "0"


def _load():
    if "model" not in _m:
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _m["proc"] = AutoProcessor.from_pretrained(VLM_ID)
        _m["model"] = Qwen2VLForConditionalGeneration.from_pretrained(VLM_ID, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        _m["dev"] = dev
    return _m


def _ask(img, box, question, max_new=6):
    """Show the model the item inside a red box, with some of its surroundings, and return its short answer."""
    from PIL import Image, ImageDraw
    import torch
    m = _load()
    W, H = img.size
    x0, y0, x1, y1 = [float(v) for v in box]
    pad = max(40, 0.6 * max(x1 - x0, y1 - y0))
    cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = img.crop((int(cx0), int(cy0), int(cx1), int(cy1))).convert("RGB")
    d = ImageDraw.Draw(crop)
    d.rectangle([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0], outline=(255, 0, 0), width=3)
    k = 448 / max(crop.size)
    if k != 1:
        crop = crop.resize((max(28, int(crop.width * k)), max(28, int(crop.height * k))), Image.LANCZOS)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = m["proc"].apply_chat_template(msgs, add_generation_prompt=True)
    inp = m["proc"](text=[text], images=[crop], return_tensors="pt").to(m["dev"])
    with torch.no_grad():
        out = m["model"].generate(**inp, max_new_tokens=max_new, do_sample=False)
    ans = m["proc"].batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return ans.strip().lower()


def _word(ans, options):
    for o in options:
        if o in ans:
            return o
    return None


def roles(img, items):
    """items: [{"id", "box": [x0,y0,x1,y1] in pixels, "kind": "text" | "logo"}]. Returns {id: role}; items it could not judge are left out."""
    if not enabled() or not items:
        return None
    out = {}
    try:
        for it in items:
            if it["kind"] == "logo":
                a = _ask(img, it["box"], "The red box marks one item in an advertisement. Is it a brand logo or emblem (not a photo, a shadow, a glow or text)? Answer yes or no.", 3)
                out[it["id"]] = "logo" if a.startswith("yes") else "other"
            else:
                a = _ask(img, it["box"], "The red box marks one item in an advertisement. What is it? Answer with exactly one word from: headline, subtitle, body, button, label, logo, legal, other. "
                         "button = a pill or rectangle people tap, label = a small coloured tag, logo = a brand name or emblem, legal = tiny fine print.")
                w = _word(a, TEXT_ROLES)
                if w:
                    out[it["id"]] = w
    except Exception as e:                       # no model, no memory, anything: the rules decide instead
        print("[vlm] failed:", repr(e)[:300], flush=True)
        return out or None
    return out


def photo_roles(img, items):
    """items: [{"id", "box"}] (people and products found in a template). Returns {id: "photo" | "art"}: a real photograph the advertiser
    would replace with their own, or artwork that belongs to the template's design (coins, stickers, icons, illustrations, 3D renders).
    Items it could not judge are left out (the caller then falls back to its own rule)."""
    if not enabled() or not items:
        return None
    out = {}
    try:
        for it in items[:8]:
            a = _ask(img, it["box"], "The red box marks one picture in an advertisement template. Is it a real photograph (of a person, a product, food, a place) "
                     "that the advertiser would replace with their own photo, or is it decorative artwork that belongs to the design (a coin, sticker, icon, "
                     "illustration, 3D render, pattern)? Answer with one word: photo or art.", 4)
            w = _word(a, ("photo", "art"))
            if w:
                out[it["id"]] = w
    except Exception as e:
        print("[vlm] photo roles failed:", repr(e)[:300], flush=True)
        return out or None
    return out
