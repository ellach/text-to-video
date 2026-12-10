"""Template analysis for the Ad maker (task "analyze").

Input : an ad picture the user uploaded as a template.
Output: the ad's LAYERS, in the same JSON the browser already builds ads from:
          background (colour + vertical gradient), text blocks (words' position, colour, size, alignment, role),
          the main photo (cut-out or framed), small photos, logos, flat shapes (like a white backing shape) and
          small decorations (confetti, stars...) cropped out as transparent pictures.

Models (all open, run here on the GPU):
  OCR            EasyOCR (English + Hebrew)       words and where they are
  Detection      Grounding DINO (HF transformers) person / product / logo boxes from a text prompt
  Segmentation   SAM (HF transformers)            exact shape of each box + automatic masks for shapes & decorations
Colours, gradients, text colour, alignment and roles are computed from pixels with numpy / OpenCV.
"""
import os
import base64
import io

import numpy as np

DINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam-vit-base"
MAX_SIDE = 1280
_models = {}


class AnalyzeError(Exception):
    pass


# ------------------------------------------------------------------ model loading
import cv2
import numpy as np

LOCKUPS = []    # boxes of lockups (several logos in one row): the whole lockup is one place the page can spare
SCORES = []     # what the logo-vs-text classifier said about every line and block (sent back for the debug recording)

def repeat_score(rgb, box, scales=(0.45,0.6,0.75,0.9,1.0,1.15,1.35,1.6,2.0)):
    """How well a crop of the template appears again elsewhere in the same template (a logo is printed twice: corner and box, card and coin)."""
    H0, W0 = rgb.shape[:2]
    k = 640.0 / max(H0, W0)
    g = cv2.cvtColor(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    x0, y0, x1, y1 = [int(v * k) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if (x1 - x0) < 14 or (y1 - y0) < 14 or float(g[y0:y1, x0:x1].std()) < 18:
        return 0.0
    tp = g[y0:y1, x0:x1]
    best = 0.0
    for s in scales:
        t = cv2.resize(tp, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if t.shape[0] < 12 or t.shape[1] < 12 or t.shape[0] >= H or t.shape[1] >= W:
            continue
        r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        # not the crop itself: blank everything that overlaps the original place
        px, py = int(0.15 * (x1 - x0)) + 4, int(0.15 * (y1 - y0)) + 4
        r[max(0, y0 - t.shape[0] - py + 1):y1 + py, max(0, x0 - t.shape[1] - px + 1):x1 + px] = -1
        best = max(best, float(r.max()))
    return best


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_ocr():
    if "ocr" not in _models:
        import easyocr
        # EasyOCR has no Hebrew model, but its text DETECTOR works on any script; the words are read with Tesseract below.
        _models["ocr"] = easyocr.Reader(["en"], gpu=_dev() == "cuda", verbose=False)
    return _models["ocr"]


def get_dino():
    if "dino" not in _models:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        proc = AutoProcessor.from_pretrained(DINO_ID)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(_dev()).eval()
        _models["dino"] = (proc, model)
    return _models["dino"]


def get_sam():
    if "sam" not in _models:
        from transformers import SamModel, SamProcessor
        proc = SamProcessor.from_pretrained(SAM_ID)
        model = SamModel.from_pretrained(SAM_ID).to(_dev()).eval()
        _models["sam"] = (proc, model)
    return _models["sam"]


# ------------------------------------------------------------------ small helpers
def hexc(rgb):
    r, g, b = [int(max(0, min(255, round(float(v))))) for v in rgb]
    return "#%02x%02x%02x" % (r, g, b)


def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def inside_frac(a, b):
    """Fraction of box a that lies inside box b."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    area = max(1e-9, (ax1 - ax0) * (ay1 - ay0))
    return iw * ih / area


def png_b64(rgba):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def crop_png(rgb, mask, box, flat=False, max_side=384, color=None):
    """Transparent PNG of `box` (x0,y0,x1,y1 in pixels): the pixels under `mask`, or a flat fill with their median colour."""
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    m = mask[y0:y1, x0:x1]
    if not m.any():
        return None
    px = rgb[y0:y1, x0:x1].copy()
    if flat:
        px[:] = (np.asarray(color) if color is not None else np.median(rgb[mask], axis=0)).astype(np.uint8)
    a = (m.astype(np.uint8) * 255)
    a = cv2.GaussianBlur(a, (3, 3), 0)
    rgba = np.dstack([px, a])
    s = max(rgba.shape[:2])
    if s > max_side:
        k = max_side / s
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * k)), max(1, int(rgba.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return png_b64(rgba)


# ------------------------------------------------------------------ 1. text
def read_line_text(rgb, box):
    """The words inside a box. Reading is OFF by default: the ad only needs WHERE text is (the detector works for every script),
    never what it says, so no language is excluded. Set READ_TEXT=1 to read it with Tesseract (OCR_LANGS, default Hebrew + English)."""
    if os.environ.get("READ_TEXT") != "1":
        return ""
    try:
        import pytesseract
        from PIL import Image
        x0, y0, x1, y1 = [int(v) for v in box]
        H, W = rgb.shape[:2]
        pad = 4
        crop = Image.fromarray(rgb[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)])
        return pytesseract.image_to_string(crop, lang=os.environ.get("OCR_LANGS", "heb+eng"), config="--psm 7").strip()
    except Exception as e:
        print("tesseract unavailable:", repr(e)[:120], flush=True)
        return ""


def read_text(rgb):
    """Text regions (EasyOCR detector, any language) -> lines (words on one row) -> blocks (lines of one paragraph). Boxes in pixels."""
    H, W = rgb.shape[:2]
    horizontal, free = get_ocr().detect(rgb, text_threshold=0.5, low_text=0.3, link_threshold=0.4, canvas_size=1280)
    boxes = []
    for x0, x1, y0, y1 in (horizontal[0] if horizontal else []):
        boxes.append([max(0, x0), max(0, y0), min(W, x1), min(H, y1)])
    for poly in (free[0] if free else []):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        boxes.append([max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))])
    boxes = [b for b in boxes if b[2] - b[0] >= 6 and b[3] - b[1] >= 8 and (b[3] - b[1]) <= 1.3 * (b[2] - b[0])]   # tall narrow boxes are sideways text on packaging
    # words on the same row -> one line
    boxes.sort(key=lambda b: b[0])
    rows = []
    for b in boxes:
        h = b[3] - b[1]
        for r in rows:
            rh = r[3] - r[1]
            vov = min(b[3], r[3]) - max(b[1], r[1])
            gap = max(0, b[0] - r[2], r[0] - b[2])
            if vov > 0.6 * min(h, rh) and 0.6 <= h / rh <= 1.6 and gap < 1.0 * max(h, rh):
                r[0], r[1], r[2], r[3] = min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])
                break
        else:
            rows.append(list(b))
    lines = [{"text": read_line_text(rgb, r), "box": r, "plate": bool(find_plate(rgb, r))} for r in rows]   # a line on a solid label never joins the lines around it
    lines.sort(key=lambda l: (l["box"][1], l["box"][0]))
    # A line that LOOKS like a logo (a brand lockup, a stylized name) never joins the lines around it: otherwise a whole headline area,
    # logos included, becomes one text block and the logo is lost in it.
    for ln in lines:
        ln["logoish"] = False
    if len(lines) >= 2:
        try:
            import template_clip as CL
            from PIL import Image as _Im
            pr = CL.logo_probs(_Im.fromarray(rgb), [l["box"] for l in lines])
            if pr:
                for ln, p_ in zip(lines, pr):
                    ln["logoish"] = p_ > 0.6
                    SCORES.append({"what": "line", "box": [round(float(v)) for v in ln["box"]], "p": round(float(p_), 2)})
        except Exception as e:
            print("[analyze] line logo check skipped:", repr(e)[:150], flush=True)
    # The detector can also return ONE box over a whole lockup (a logo, an "x", another logo) next to the boxes of its parts. That box is not a
    # line of text: when it holds two or more parts that look like logos, it is dropped and the parts stay (otherwise the lockup joins the
    # headlines below it into one big text block and the logos are lost in it).
    def _frac_in(a, b):
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return iw * ih / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    _union = [ln for ln in lines if not ln["logoish"] and sum(1 for o in lines if o is not ln and o["logoish"] and _frac_in(o["box"], ln["box"]) > 0.6) >= 2]
    if _union:
        print("[analyze] dropped", len(_union), "lockup box(es) that only hold logos", flush=True)
        for u in _union:
            LOCKUPS.append([round(u["box"][0] / rgb.shape[1], 4), round(u["box"][1] / rgb.shape[0], 4), round((u["box"][2] - u["box"][0]) / rgb.shape[1], 4), round((u["box"][3] - u["box"][1]) / rgb.shape[0], 4)])
        lines = [ln for ln in lines if not any(ln is u for u in _union)]
    blocks = []
    for ln in lines:
        x0, y0, x1, y1 = ln["box"]
        h = y1 - y0
        placed = False
        for b in blocks:
            bx0, by0, bx1, by1 = b["box"]
            lh = b["lh"]
            gap = y0 - by1
            same_size = 0.62 <= h / lh <= 1.6
            overlap = min(x1, bx1) - max(x0, bx0)
            aligned = overlap > 0.3 * min(x1 - x0, bx1 - bx0)
            if same_size and aligned and -0.2 * lh <= gap <= 0.9 * lh and ln["plate"] == b["lines"][0]["plate"] and not ln["logoish"] and not b["lines"][0]["logoish"]:
                b["lines"].append(ln)
                b["box"] = [min(bx0, x0), min(by0, y0), max(bx1, x1), max(by1, y1)]
                b["lh"] = float(np.mean([l["box"][3] - l["box"][1] for l in b["lines"]]))
                placed = True
                break
        if not placed:
            blocks.append({"lines": [ln], "box": list(ln["box"]), "lh": float(h)})
    return blocks


def text_style(rgb, block):
    """Colour, ink share (boldness) and alignment of a text block, from its pixels."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in block["box"]]
    pad = max(3, int(0.15 * block["lh"]))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    region = rgb[Y0:Y1, X0:X1].reshape(-1, 3).astype(np.float32)
    ring = np.ones((Y1 - Y0, X1 - X0), bool)
    ring[(y0 - Y0):(y1 - Y0), (x0 - X0):(x1 - X0)] = False
    bg = np.median(rgb[Y0:Y1, X0:X1][ring].reshape(-1, 3), axis=0) if ring.sum() > 20 else np.median(region, axis=0)
    inner = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    dist = np.linalg.norm(inner - bg, axis=1)
    ink = dist > 70
    ratio = float(ink.mean()) if len(ink) else 0.0
    if ink.sum() > 10:
        far = dist[ink]
        pick = inner[ink][far >= np.percentile(far, 55)]          # the pixels furthest from the backdrop: the real ink, not anti-aliased edges
        color = np.median(pick, axis=0)
        if float(np.abs(color - bg).sum()) < 150:                  # too close to the backdrop to read: use white or dark
            color = np.array([255, 255, 255]) if bg.mean() < 140 else np.array([17, 24, 39])
    else:
        color = np.array([255, 255, 255]) if bg.mean() < 128 else np.array([17, 24, 39])
    lines = block["lines"]
    if len(lines) > 1:
        L = [l["box"][0] for l in lines]
        R = [l["box"][2] for l in lines]
        C = [(l["box"][0] + l["box"][2]) / 2 for l in lines]
        spread = lambda v: max(v) - min(v)
        s = min(("left", spread(L)), ("right", spread(R)), ("center", spread(C)), key=lambda t: t[1])
        align = s[0]
    else:
        cx = (x0 + x1) / 2 / W
        align = "left" if x0 / W < 0.08 else "right" if x1 / W > 0.92 else "center" if 0.4 < cx < 0.6 else ("left" if cx < 0.5 else "right")
    # the look of the letters: a colour gradient across the words, a glow or a drop shadow around them
    gradient, fx = None, None
    try:
        import cv2
        box_rgb = rgb[y0:y1, x0:x1]
        bg_img = np.linalg.norm(box_rgb.astype(np.float32) - bg, axis=2)
        ink_m = (bg_img > 70).astype(np.uint8)
        if ink_m.sum() > 60:
            cols = np.where(ink_m.any(axis=0))[0]
            xa, xb = int(cols.min()), int(cols.max()) + 1
            parts = []
            for k in range(4):
                a_, b_ = xa + (xb - xa) * k // 4, xa + (xb - xa) * (k + 1) // 4
                m_ = ink_m[:, a_:b_].astype(bool)
                if m_.sum() > 15:
                    px_ = box_rgb[:, a_:b_][m_].astype(np.float32)
                    d_ = np.linalg.norm(px_ - bg, axis=1)
                    parts.append(np.median(px_[d_ >= np.percentile(d_, 55)], axis=0))
            chroma_ = lambda c: c - c.mean()                           # white to dark is a different thing printed beside the text, not a colour gradient
            if len(parts) >= 3 and max(float(np.abs(chroma_(parts[i]) - chroma_(parts[j])).sum()) for i in range(len(parts)) for j in range(i)) > 55:
                gradient = [hexc(parts[0]), hexc(parts[len(parts) // 2]), hexc(parts[-1])]
        # halo: colours in a thin band around the letters compared with the backdrop further away
        reg = rgb[Y0:Y1, X0:X1]
        full = (np.linalg.norm(reg.astype(np.float32) - bg, axis=2) > 70).astype(np.uint8)
        d_near = cv2.dilate(full, np.ones((9, 9), np.uint8)) - cv2.dilate(full, np.ones((3, 3), np.uint8))
        d_far = 1 - cv2.dilate(full, np.ones((31, 31), np.uint8))
        if d_near.sum() > 80 and d_far.sum() > 80:
            near_c = np.median(reg[d_near.astype(bool)], axis=0)
            far_c = np.median(reg[d_far.astype(bool)], axis=0)
            lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            if float(np.abs(near_c - far_c).sum()) > 24:
                if lum(near_c) > lum(far_c) + 12 and lum(near_c) > 80:
                    fx = {"id": "glow", "color": hexc(near_c)}
                elif lum(near_c) < lum(far_c) - 12:
                    fx = {"id": "drop", "color": hexc(near_c * 0.4)}
    except Exception as e:
        print("text look failed:", repr(e)[:120], flush=True)
    return {"color": hexc(color), "ink": ratio, "align": align, "gradient": gradient, "fx": fx}


# ------------------------------------------------------------------ 2. detection + exact shapes
def detect(img):
    import torch
    proc, model = get_dino()
    prompt = "a person. a logo. a product. a bottle. a jar. a box."
    inputs = proc(images=img, text=prompt, return_tensors="pt").to(_dev())
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=0.2, text_threshold=0.2, target_sizes=[img.size[::-1]])[0]
    labels = res.get("text_labels") or res.get("labels") or []
    found = []
    for box, score, lab in zip(res["boxes"].cpu().numpy().tolist(), res["scores"].cpu().numpy().tolist(), labels):
        lab = str(lab).lower()
        kind = "person" if "person" in lab else "logo" if "logo" in lab else "product" if lab.strip() else None
        need = {"person": 0.35, "product": 0.3, "logo": 0.2}.get(kind)
        if kind and float(score) >= need:
            found.append({"kind": kind, "box": box, "score": float(score)})
    # same class, overlapping: keep the best
    found.sort(key=lambda d: -d["score"])
    keep = []
    for d in found:
        if all(not (k["kind"] == d["kind"] and iou(k["box"], d["box"]) > 0.5) for k in keep):
            keep.append(d)
    return keep


def detect_decor(img):
    """Ask Grounding DINO directly for confetti, sparkles and glowing lights (the model decides what counts)."""
    import torch
    proc, model = get_dino()
    inputs = proc(images=img, text="confetti. sparkles. glowing lights.", return_tensors="pt").to(_dev())
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=0.25, text_threshold=0.2, target_sizes=[img.size[::-1]])[0]
    boxes = res["boxes"].cpu().numpy().tolist()
    scores = res["scores"].cpu().numpy().tolist()
    keep = []
    for b, sc in sorted(zip(boxes, scores), key=lambda t: -t[1]):
        if all(iou(b, k) < 0.5 for k in keep):
            keep.append(b)
    return keep[:60]


def sam_masks_for_boxes(img_np, boxes):
    """Exact mask (bool HxW) for each box, from SAM."""
    import torch
    from PIL import Image
    proc, model = get_sam()
    H, W = img_np.shape[:2]
    out = []
    for b in boxes:
        inputs = proc(Image.fromarray(img_np), input_boxes=[[list(map(float, b))]], return_tensors="pt").to(_dev())
        with torch.no_grad():
            res = model(**inputs, multimask_output=False)
        m = proc.image_processor.post_process_masks(res.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        out.append(m[0, 0].numpy().astype(bool))
    return out


def auto_masks(img):
    """Automatic masks over the whole picture (everything SAM can find)."""
    from transformers import pipeline
    proc, model = get_sam()
    gen = pipeline("mask-generation", model=model, image_processor=proc.image_processor, device=0 if _dev() == "cuda" else -1)
    out = gen(img, points_per_batch=64, pred_iou_thresh=0.86, stability_score_thresh=0.9, crops_nms_thresh=0.7, points_per_crop=24)
    return [np.asarray(m).astype(bool) for m in out["masks"]]


# ------------------------------------------------------------------ 3. put it together
def debug_picture(rgb, layers, raw=(), raw_logos=()):
    """The template with a coloured box and a name on everything that was found (for checking the analysis)."""
    import cv2
    img = rgb.copy()
    H, W = img.shape[:2]
    col = {"text": (255, 40, 40), "person": (40, 80, 255), "product": (255, 150, 0), "logo": (220, 0, 220), "shape": (0, 220, 220), "decoration": (255, 230, 0)}
    for b in raw:                                           # every text box the detector found, before any rule: thin grey
        x0, y0, x1, y1 = [int(v) for v in b["box"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), (190, 190, 190), 1)
    for b in raw_logos:                                     # every logo the finder returned: thin magenta
        x0, y0, x1, y1 = [int(v) for v in b["box"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 0, 255), 1)
    for l in layers:
        if l["type"] == "text" and l.get("plate"):          # a solid label behind text: green
            q = l["plate"]
            cv2.rectangle(img, (int(q["x"] * W), int(q["y"] * H)), (int((q["x"] + q["w"]) * W), int((q["y"] + q["h"]) * H)), (0, 200, 0), 3)
        kind = l.get("kind") if l["type"] == "decor" else l["type"]
        name = (f"text {l.get('slot')}" if l.get("slot") is not None else l.get("role")) if l["type"] == "text" else (l.get("frame") and f"person ({l['frame']})") if l["type"] == "person" else kind
        c = col.get(kind, (255, 255, 255))
        x0, y0, x1, y1 = int(l["x"] * W), int(l["y"] * H), int((l["x"] + l["w"]) * W), int((l["y"] + l["h"]) * H)
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 3 if kind != "decoration" else 1)
        if kind != "decoration":
            cv2.putText(img, str(name), (x0 + 4, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def find_plate(rgb, box, limit=True):
    """A solid coloured box behind a piece of text (a black label, a button, a banner): its colour, extent and corner roundness,
    or None. Found from pixels: the ring just around the text is one flat colour that differs from the area further out."""
    import cv2
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    lh = max(4, y1 - y0)
    p1, p2, p3 = max(3, int(lh * 0.2)), max(6, int(lh * 0.5)), max(10, int(lh * 1.0))
    def band(a, b):
        m = np.zeros((H, W), bool)
        m[max(0, y0 - b):min(H, y1 + b), max(0, x0 - b):min(W, x1 + b)] = True
        m[max(0, y0 - a):min(H, y1 + a), max(0, x0 - a):min(W, x1 + a)] = False
        return m
    outer = rgb[band(p2, p3)]
    inside = rgb[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
    if len(inside) < 50 or len(outer) < 50:
        return None
    # the colour that fills most of the text box (the letters are thin) vs the colour around it
    q = (inside // 24).astype(int)
    keys, counts = np.unique(q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2], return_counts=True)
    ci = np.median(inside[(q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]) == keys[np.argmax(counts)]], axis=0)
    co = np.median(outer, axis=0)
    flat = float((np.abs(inside.astype(int) - ci).sum(axis=1) < 60).mean())
    if flat < 0.4 or float(np.abs(ci - co).sum()) < 90:
        return None
    near = (np.abs(rgb.astype(int) - ci).sum(axis=2) < 60)
    near[y0:y1, x0:x1] = True
    n, lab = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
    comp = lab == lab[(y0 + y1) // 2, (x0 + x1) // 2]
    ys, xs = np.where(comp)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = bx1 - bx0, by1 - by0
    if w * h > 0.45 * W * H or w * h < (x1 - x0) * (y1 - y0) or (limit and (w > 3.6 * (x1 - x0) + 20 or h > 3.0 * lh + 20)):   # a label hugs its text; a big shape is not a label
        return None
    # tilt: the angle of the box's long side (a tilted sticker/label keeps its tilt)
    nat = np.zeros((H, W), np.uint8)
    nat[by0:by1, bx0:bx1] = (np.abs(rgb[by0:by1, bx0:bx1].astype(int) - ci).sum(axis=2) < 60) & comp[by0:by1, bx0:bx1]
    nat = cv2.morphologyEx(nat, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(nat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    if rw < rh:
        ang += 90
    ang = ((ang + 90) % 180) - 90                       # -90..90, 0 = level
    if abs(ang) < 1.5 or abs(ang) > 25:
        ang = 0.0
    tilted_box = (rcx, rcy, max(rw, rh), min(rw, rh)) if ang else None
    sub = comp[by0:by1, bx0:bx1]
    m = max(2, int(min(w, h) / 2))
    miss = [float((~sub[:m, :m]).sum()), float((~sub[:m, -m:]).sum()), float((~sub[-m:, :m]).sum()), float((~sub[-m:, -m:]).sum())]
    r = float(np.sqrt(np.mean(miss) / (1 - np.pi / 4)))            # the empty corner area of a rounded rectangle is (1 - pi/4) * r^2
    if tilted_box:                                       # a tilted box is described by its own (unrotated) size around its centre
        cx_, cy_, tw, th = tilted_box
        bx0, by0, w, h = cx_ - tw / 2, cy_ - th / 2, tw, th
    # the exact outline of the plate (an arrow, a tag, a ribbon, a burst... not only a rounded box) as a flat-colour picture
    sil = None
    try:
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)                      # a tag/arrow is convex: a sticker lying over a corner must not bite out of its shape
        if cv2.contourArea(hull) < 1.3 * max(1.0, cv2.contourArea(cnt)):
            cnt = hull
        sm = np.zeros((H, W), np.uint8)
        cv2.drawContours(sm, [cnt], -1, 255, thickness=-1)
        sy, sx = np.where(sm > 0)
        ax0, ay0, ax1, ay1 = int(sx.min()), int(sy.min()), int(sx.max()) + 1, int(sy.max()) + 1
        a = cv2.GaussianBlur(sm[ay0:ay1, ax0:ax1], (0, 0), 1.0)
        rgba = np.dstack([np.full((ay1 - ay0, ax1 - ax0, 3), ci.astype(np.uint8)), a])
        ok_, buf_ = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        if ok_ and (ax1 - ax0) * (ay1 - ay0) > 100:
            sil = {"x": round(ax0 / W, 4), "y": round(ay0 / H, 4), "w": round((ax1 - ax0) / W, 4), "h": round((ay1 - ay0) / H, 4), "src": "data:image/png;base64," + base64.b64encode(buf_.tobytes()).decode()}
    except Exception as e:
        print("plate outline skipped:", repr(e)[:200], flush=True)
    return {"x": round(bx0 / W, 4), "y": round(by0 / H, 4), "w": round(w / W, 4), "h": round(h / H, 4), "color": hexc(ci),
            "radius": round(min(0.25, 0.6 * r / max(1, min(w, h))), 3), "rotation": round(float(ang), 1), "sil": sil}


def text_thumb(rgb, box, max_w=240):
    """A small JPEG of a text block's original words (a hint for the user: which slot is this)."""
    import cv2
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = max(4, int((y1 - y0) * 0.2))
    crop = rgb[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    if crop.size == 0:
        return None
    k = min(1.0, max_w / crop.shape[1])
    if k < 1:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def plate_icon(rgb, plate, box):
    """Small drawn marks on a label/button besides its words (arrows, a chevron, an icon): their pixels as a transparent picture, or None."""
    import cv2
    H, W = rgb.shape[:2]
    px0, py0 = int(plate["x"] * W), int(plate["y"] * H)
    px1, py1 = px0 + int(plate["w"] * W), py0 + int(plate["h"] * H)
    mx, my = int((px1 - px0) * 0.03), int((py1 - py0) * 0.12)
    px0, px1, py0, py1 = max(0, px0 + mx), min(W, px1 - mx), max(0, py0 + my), min(H, py1 - my)
    if px1 - px0 < 8 or py1 - py0 < 8:
        return None
    base = np.array([int(plate["color"][i:i + 2], 16) for i in (1, 3, 5)], float)
    diff = np.abs(rgb.astype(int) - base).sum(axis=2) > 120
    m = np.zeros((H, W), bool)
    m[py0:py1, px0:px1] = diff[py0:py1, px0:px1]
    bx0, by0, bx1, by1 = [int(v) for v in box]
    pad = max(4, int((by1 - by0) * 0.15))
    m[max(0, by0 - pad):by1 + pad, max(0, bx0 - pad):bx1 + pad] = False          # the words themselves are not an icon
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 25:
            keep |= lab == i
    ys, xs = np.where(keep)
    if len(xs) < 40 or (xs.max() - xs.min()) > 0.5 * (px1 - px0):
        # The text finder often takes the arrows into the words' box. Then look INSIDE the box: marks at its two ends that are set
        # apart from the words by a gap as wide as the letters are high (a letter gap is much smaller) are icons.
        d = np.zeros((H, W), bool)
        d[max(py0, by0 - pad):min(py1, by1 + pad), max(px0, bx0 - pad):min(px1, bx1 + pad)] = diff[max(py0, by0 - pad):min(py1, by1 + pad), max(px0, bx0 - pad):min(px1, bx1 + pad)]
        cols = np.where(d.any(axis=0))[0]
        if len(cols) < 10:
            return None
        th = max(8, by1 - by0)
        groups, st0 = [], cols[0]
        for a, c in zip(cols[:-1], cols[1:]):
            if c - a > 0.55 * th:
                groups.append((st0, a)); st0 = c
        groups.append((st0, cols[-1]))
        if len(groups) < 2:
            return None
        pick = [g for g in (groups[0], groups[-1]) if g[1] - g[0] + 1 <= 1.6 * th]
        if not pick or len(pick) == len(groups):
            return None
        k2 = np.zeros_like(d)
        for g in pick:
            k2[:, g[0]:g[1] + 1] = d[:, g[0]:g[1] + 1]
        ys, xs = np.where(k2)
        if len(xs) < 40:
            return None
        keep = k2
    b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    src = crop_png(rgb, keep, b)
    return {"x": round(b[0] / W, 4), "y": round(b[1] / H, 4), "w": round((b[2] - b[0]) / W, 4), "h": round((b[3] - b[1]) / H, 4), "src": src} if src else None


def analyze(img):
    SCORES.clear()
    LOCKUPS.clear()
    """Only what the models find, with no sorting rules: text boxes (OCR detector), the person, products and logos
    (Grounding DINO), the person's exact outline (SAM) and the background colours (pixels no box covers)."""
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    fx = lambda v: round(float(v) / W, 4)
    fy = lambda v: round(float(v) / H, 4)

    blocks = read_text(rgb)
    raw_blocks = list(blocks)
    objs = detect(img)
    people = sorted([o for o in objs if o["kind"] == "person"], key=lambda o: -((o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])))[:1]
    prods = [o for o in objs if o["kind"] == "product"]
    # something the person holds or wears (a bag, a hat) is part of the person's picture, not a separate product to replace
    prods = [o for o in prods if not any(inside_frac(o["box"], p["box"]) > 0.6 for p in people)]
    def on_prod(b):                                 # a mark printed on a product (the box): with the box kept as a layer it is a text place for the user
        return any(inside_frac(b["box"], o["box"]) > 0.5 and _area(o) >= 0.06 * W * H for o in prods)
    _area = lambda o: (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])
    # a small object (a coin, a sticker) cannot hold a text: what is printed on it belongs to the object, it is no place for the user's words
    blocks = [b for b in blocks if not any(inside_frac(b["box"], o["box"]) > 0.5 and _area(o) < 0.06 * W * H for o in prods)]
    logos = [o for o in objs if o["kind"] == "logo"]
    # the logo finder is asked the way the eraser asks it too (flat brand marks are often missed otherwise)
    import template_models as TM
    for d in TM.detect(img, "a logo. a watermark. a brand mark.", 0.25, 0.2):
        bw, bh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
        if bw * bh < 0.25 * W * H and all(iou(d["box"], l["box"]) <= 0.5 for l in logos):
            logos.append({"kind": "logo", "score": d["score"], "box": d["box"]})
    raw_logos = list(logos)
    # An image-text model (CLIP) tells a logo from plain text by how each crop LOOKS: a short stylized mark is a logo, a sentence, a price or a
    # button word is text. It overrides the word-reader's idea that everything made of letters is text.
    clip_p = {}
    clip_status = "not run"
    try:
        import template_clip as CL
        cand = [b for b in blocks if len(b["lines"]) <= 2 and (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) <= 0.1 * W * H]
        pr = CL.logo_probs(img, [b["box"] for b in cand])
        clip_status = ("ok; classifier: " + __import__("template_logoclf").STATUS[0]) if pr else ("failed: " + (CL.LAST_ERROR[0] or "no answer (off or no candidates)"))
        if pr:
            for b, p_ in zip(cand, pr):
                clip_p[id(b)] = p_
                SCORES.append({"what": "block", "box": [round(float(v)) for v in b["box"]], "p": round(float(p_), 2), "lines": len(b["lines"])})
                print("[clip] block", [int(v) for v in b["box"]], "logo=%.2f" % p_, flush=True)
            def _message(b_):
                # A message is text, a name is a logo: three words or more, or a number in it ("3 winners", "50% off"), is a headline however
                # fancy its lettering is. (A logo is a name: one or two words, no figures.)
                t_ = " ".join(str(l_.get("text") or "") for l_ in b_["lines"]).strip()
                return bool(t_) and (len(t_.split()) >= 3 or any(ch.isdigit() for ch in t_))
            def _repeats(b_):
                # a logo is printed more than once in a template (the corner and the box, the card and the coin); a headline is not
                try:
                    return repeat_score(np.asarray(img), b_["box"])
                except Exception:
                    return 0.0
            for b, p_ in zip(cand, pr):
                if not _message(b) and (p_ > 0.7 or (p_ >= 0.3 and _repeats(b) >= 0.75)):
                    blocks.remove(b)
                    logos.append({"kind": "logo", "score": 1.0, "box": list(b["box"]), "on_object": on_prod(b), "vlm": True, "clip": round(p_, 2)})
        lp = CL.logo_probs(img, [l["box"] for l in logos if not l.get("vlm")]) if logos else None
        if lp:
            plain = [l for l in logos if not l.get("vlm")]
            for l, p_ in zip(plain, lp):
                if p_ < 0.25 and any(inside_frac(b["box"], l["box"]) > 0.5 for b in blocks):      # the "logo" is really words: text
                    logos.remove(l)
    except Exception as e:
        clip_status = "skipped: " + repr(e)[:200]
        print("[analyze] clip skipped:", repr(e)[:200], flush=True)
    # The whole template is looked at once by a vision-language model: every element with its kind. It decides what is a logo (a drawing),
    # what is text (any words, even stylized), which pictures are photos to replace and which are the design's own artwork.
    scene = None
    try:
        import template_vlm as VLMS
        scene = VLMS.scene(img)
    except Exception as e:
        print("[analyze] scene skipped:", repr(e)[:200], flush=True)
    scene_verdict = {}
    if scene:
        ia = lambda a, b: max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1])) / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))   # share of a inside b
        def top(box, kinds, th):
            c = [(ia(box, e["box"]), e) for e in scene if e["type"] in kinds]
            c = [t for t in c if t[0] > th]
            return max(c, key=lambda t: t[0])[1] if c else None
        for b in list(blocks):                      # words the model sees as a drawing (an emblem): a logo place
            e = top(b["box"], ("logo", "text"), 0.5)
            bw_, bh_ = b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]
            if e and e["type"] == "logo" and len(b["lines"]) <= 2 and bw_ * bh_ <= 0.1 * W * H:
                blocks.remove(b)
                logos.append({"kind": "logo", "score": 1.0, "box": list(b["box"]), "on_object": on_prod(b), "vlm": True})
        for l in list(logos):                       # a "logo" box the model sees as words is no logo
            if l.get("vlm"):
                continue
            if top(l["box"], ("text",), 0.6) and not top(l["box"], ("logo",), 0.3):
                logos.remove(l)
        for e in scene:                             # an emblem the detector missed
            if e["type"] != "logo" or (e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1]) > 0.2 * W * H:
                continue
            if any(ia(e["box"], l["box"]) > 0.4 or ia(l["box"], e["box"]) > 0.4 for l in logos):
                continue
            if top(e["box"], ("photo", "art"), 0.7) or any(ia(e["box"], b["box"]) > 0.5 for b in blocks):
                continue
            logos.append({"kind": "logo", "score": 0.5, "box": list(e["box"]), "vlm": True})
        for key, o in [(("p", i), o) for i, o in enumerate(people)] + [(("q", i), o) for i, o in enumerate(prods)]:
            c = [(iou(o["box"], e["box"]), e) for e in scene if e["type"] in ("photo", "art")]
            c = [t for t in c if t[0] > 0.3]
            if c:
                scene_verdict[key] = max(c, key=lambda t: t[0])[1]["type"]
    # A text on a solid label/button is a message, and the label itself is not a logo (the logo finder often takes a black label for one).
    # A vision-language model names what every found item is FOR; the rules below are the fallback when it is not available.
    vlm_name = None
    rl = None
    try:
        import template_vlm as VLM
        items = [{"id": i, "box": b["box"], "kind": "text"} for i, b in enumerate(blocks)] + [{"id": 1000 + j, "box": l["box"], "kind": "logo"} for j, l in enumerate(logos)]
        rl = VLM.roles(img, items)
        if rl:
            vlm_name = VLM.VLM_ID
    except Exception as e:
        print("[analyze] vlm skipped:", repr(e)[:200], flush=True)
    blocks0, logos0 = list(blocks), list(logos)
    if rl:
        # A small model can be wrong: never let it remove text. A "logo" verdict counts only for a small, short item, and when it calls
        # many of the texts logos (or leaves nothing), its answers are not used at all.
        n_logo = sum(1 for i in range(len(blocks)) if rl.get(i) == "logo")
        if blocks and n_logo > max(1, 0.34 * len(blocks)):
            print("[analyze] vlm called", n_logo, "of", len(blocks), "texts logos: ignored", flush=True)
            rl = {k: v for k, v in rl.items() if k >= 1000}
        else:
            for i, b in enumerate(blocks):
                bw_, bh_ = b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]
                if rl.get(i) == "logo" and (bw_ * bh_ > 0.04 * W * H or len(b["lines"]) > 2):
                    rl[i] = "other"
    if rl:
        keep_logos = [l for j, l in enumerate(logos) if rl.get(1000 + j) != "other" or l.get("vlm")]      # a glow, a shadow or a photo part taken for a logo
        for i, b in list(enumerate(blocks)):
            role = rl.get(i)
            if not role:
                continue
            b["role_vlm"] = role
            if on_prod(b) and role == "logo" and len(b["lines"]) <= 2:           # a brand mark printed or embossed on an object: a logo place, an image
                blocks.remove(b)
                keep_logos.append({"kind": "logo", "score": 1.0, "box": list(b["box"]), "on_object": True})
            elif on_prod(b):
                b["noplate"] = True
                b["on_object"] = True
            elif role == "logo":                                                            # a brand name / tile: the logo place is its box
                pl = find_plate(rgb, b["box"])
                tb = [pl["x"] * W, pl["y"] * H, (pl["x"] + pl["w"]) * W, (pl["y"] + pl["h"]) * H] if pl else list(b["box"])
                blocks.remove(b)
                if all(iou(tb, l["box"]) <= 0.5 for l in keep_logos):
                    keep_logos.append({"kind": "logo", "score": 1.0, "box": tb, "tile": True})
            elif role not in ("button", "label"):
                b["noplate"] = True                                                         # plain text never gets a copied shape
        logos = keep_logos
        if not blocks:                                   # never leave the layout without a text place
            blocks, logos, rl = blocks0, logos0, None
            for b in blocks:
                b.pop("noplate", None)
    # A near-square coloured tile with a word on it is a logo (a brand tile), not a button or label (those are wide): its box is the tile.
    for b in list(blocks):
        if on_prod(b):
            b["noplate"] = True
            b["on_object"] = True
            continue
        pl = find_plate(rgb, b["box"])
        if not pl:
            continue
        pw, ph = pl["w"] * W, pl["h"] * H
        tw, th = b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]
        if pw < 1.8 * ph and ph < 1.8 * pw and pw * ph > 1.3 * tw * th and pw * ph < 0.12 * W * H:
            tb = [pl["x"] * W, pl["y"] * H, (pl["x"] + pl["w"]) * W, (pl["y"] + pl["h"]) * H]
            blocks.remove(b)
            if all(iou(tb, l["box"]) <= 0.5 for l in logos):
                logos.append({"kind": "logo", "score": 1.0, "box": tb, "tile": True})
    # Words are text: the text reader is the authority on what is written. A logo box that is largely covered by readable words is a
    # title or a slogan, not a mark (the user can still turn any text place into a logo in the place editor).
    def _word_cover(l):
        lx0, ly0, lx1, ly1 = l["box"]
        la = max(1.0, (lx1 - lx0) * (ly1 - ly0))
        tot = 0.0
        for b in blocks:
            if b.get("on_object"):
                continue
            bx0, by0, bx1, by1 = b["box"]
            tot += max(0.0, min(lx1, bx1) - max(lx0, bx0)) * max(0.0, min(ly1, by1) - max(ly0, by0))
        return tot / la
    logos = [l for l in logos if l.get("tile") or _word_cover(l) < 0.3]
    plated = [b for b in blocks if not b.get("noplate") and find_plate(rgb, b["box"])]
    def around(b):
        x0, y0, x1, y1 = b["box"]
        pw, ph = (x1 - x0) * 0.35, (y1 - y0) * 0.8
        return [x0 - pw, y0 - ph, x1 + pw, y1 + ph]
    def plate_box(b):
        pl = find_plate(rgb, b["box"])
        return [pl["x"] * W, pl["y"] * H, (pl["x"] + pl["w"]) * W, (pl["y"] + pl["h"]) * H] if pl else around(b)
    # a "logo" lying on a button/label is the button; a badge stuck on the corner of the label is a logo of its own
    logos = [l for l in logos if not any(inside_frac(l["box"], plate_box(b)) > 0.6 for b in plated)]
    blocks = [b for b in blocks if b in plated or b.get("on_object") or not any(inside_frac(b["box"], l["box"]) > 0.6 for l in logos)]   # words inside a logo are the logo
    # Text or logos that sit ON a product or the person are packaging and clothing prints, not part of the layout.
    things = people + prods
    # (a text on a solid label/button is a message even when it sits over the person or products)
    # (the person's exact outline decides, not its box: a headline above the shoulders sits inside the box but not on the person)
    pmask = None
    if people:
        try:
            pmask = sam_masks_for_boxes(rgb, [people[0]["box"]])[0]
        except Exception as e:
            print("person outline skipped:", repr(e)[:150], flush=True)
    def on_person(b):
        if pmask is not None:
            x0, y0, x1, y1 = [int(v) for v in b["box"]]
            seg = pmask[max(0, y0):y1, max(0, x0):x1]
            return seg.size > 0 and float(seg.mean()) > 0.5
        return any(inside_frac(b["box"], o["box"]) > 0.5 for o in people)
    blocks = [b for b in blocks if not on_person(b) or b in plated]
    logos = [l for l in logos if l.get("on_object") or not any(inside_frac(l["box"], o["box"]) > 0.5 for o in things)]
    # a "logo" that is really a piece of text (a big headline taken for a logo) is text
    logos = [l for l in logos if not any(inside_frac(l["box"], b["box"]) > 0.5 or iou(l["box"], b["box"]) > 0.4 for b in blocks)]
    # a short text in a top/bottom corner, outside any button, is the brand mark of the ad (an emblem with its word): a logo place, not a text
    for b in list(blocks):
        bx0, by0, bx1, by1 = b["box"]
        if b in plated or len(b["lines"]) > 2:
            continue
        cx, cy = (bx0 + bx1) / 2 / W, (by0 + by1) / 2 / H
        if (bx1 - bx0) < 0.34 * W and (by1 - by0) < 0.1 * H and (cy < 0.14 or cy > 0.9) and (cx < 0.3 or cx > 0.7):
            if (bx1 - bx0) > 1.8 * (by1 - by0):
                # an emblem with its word beside it: the emblem is the logo place; the word stays a text place of its own
                cut = bx0 + (bx1 - bx0) * 0.52 if cx < 0.5 else bx0 + (bx1 - bx0) * 0.48
                lg_box = [bx0, by0, cut, by1] if cx < 0.5 else [cut, by0, bx1, by1]
                tx_box = [cut, by0, bx1, by1] if cx < 0.5 else [bx0, by0, cut, by1]
                logos.append({"kind": "logo", "score": 1.0, "box": lg_box})
                b["box"] = tx_box
                b["lines"] = b["lines"][-1:] if len(b["lines"]) > 1 else b["lines"]
                b["lh"] = float(tx_box[3] - tx_box[1]) * 0.6
                b["keep"] = True
            else:
                logos.append({"kind": "logo", "score": 1.0, "box": [bx0, by0, bx1, by1]})
                blocks.remove(b)
    # a logo with a word next to it (an emblem + "Card", "x Partner") is one lockup: the word belongs to the logo, not to the texts
    for l in logos:
        for _ in range(2):
            lx0, ly0, lx1, ly1 = l["box"]
            lhh = ly1 - ly0
            for b in list(blocks):
                if b in plated or b.get("keep"):
                    continue
                if len(b["lines"]) > 2 or clip_p.get(id(b), 1.0) < 0.5:       # a paragraph, or words that look like plain text, are not part of the mark
                    continue
                bx0, by0, bx1, by1 = b["box"]
                vov = min(ly1, by1) - max(ly0, by0)
                gap = max(0, bx0 - lx1, lx0 - bx1)
                if vov > 0.6 * min(lhh, by1 - by0) and gap < 0.6 * lhh and (by1 - by0) <= 1.8 * lhh:
                    l["box"] = [min(lx0, bx0), min(ly0, by0), max(lx1, bx1), max(ly1, by1)]
                    blocks.remove(b)
                    lx0, ly0, lx1, ly1 = l["box"]
    blocks = [b for b in blocks if b["lh"] >= 0.02 * H]      # text smaller than this is fine print (packaging, labels), not a message
    layers = []
    covered = np.zeros((H, W), bool)
    for b in blocks:
        x0, y0, x1, y1 = [int(v) for v in b["box"]]
        covered[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = True
    for o in people + prods + logos:
        x0, y0, x1, y1 = [int(v) for v in o["box"]]
        covered[max(0, y0):y1, max(0, x0):x1] = True

    # background colours from the pixels no box covers: a vertical gradient
    import cv2
    free = ~cv2.dilate(covered.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    stops = []
    for i in range(6):
        y0, y1 = int(H * i / 6), int(H * (i + 1) / 6)
        px = rgb[y0:y1][free[y0:y1]]
        if len(px) > 200:
            stops.append([round((i + 0.5) / 6, 3), hexc(np.median(px, axis=0))])
    if not stops:
        stops = [[0.5, hexc(np.median(rgb.reshape(-1, 3), axis=0))]]
    background = hexc(np.median(rgb[free], axis=0)) if free.sum() > 200 else stops[0][1]

    def box_layer(kind, o, **extra):
        x0, y0, x1, y1 = o["box"]
        return {"type": kind, "x": fx(max(0, x0)), "y": fy(max(0, y0)), "w": fx(min(W, x1) - max(0, x0)), "h": fy(min(H, y1) - max(0, y0)), **extra}

    # confetti, sparkles, glowing lights: each piece the model finds is cut out and copied to the same place
    decor_boxes = detect_decor(img)
    for b, m in zip(decor_boxes, sam_masks_for_boxes(rgb, decor_boxes) if decor_boxes else []):
        ys, xs = np.where(m)
        if len(xs) < 20:
            continue
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        src = crop_png(rgb, m, box)
        if src:
            layers.append({"type": "decor", "kind": "decoration", "x": fx(box[0]), "y": fy(box[1]), "w": fx(box[2] - box[0]), "h": fy(box[3] - box[1]), "src": src})
    # a vision-language model says, for each picture found, whether it is a photo to replace or artwork of the template's own design
    photo_verdict = {}
    try:
        import template_vlm as VLM2
        pv_items = [{"id": ("p", i), "box": o["box"]} for i, o in enumerate(people)] + [{"id": ("q", i), "box": o["box"]} for i, o in enumerate(prods)]
        photo_verdict = dict(scene_verdict) if scene_verdict else (VLM2.photo_roles(img, pv_items) or {})
    except Exception as e:
        print("[analyze] photo roles skipped:", repr(e)[:150], flush=True)
    def art_of(key):
        v = photo_verdict.get(key)
        return {"art": v == "art"} if v else {}
    for pi, o in enumerate(people):
        m = sam_masks_for_boxes(rgb, [o["box"]])[0]
        ys, xs = np.where(m)
        if len(xs):
            fill = float(m.sum()) / max(1.0, (xs.max() + 1 - xs.min()) * (ys.max() + 1 - ys.min()))
            o = {**o, "box": [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]}
            layers.append(box_layer("person", o, frame="rounded" if fill > 0.88 else "cutout", **art_of(("p", pi))))
        else:
            layers.append(box_layer("person", o, frame="rounded", **art_of(("p", pi))))
    for qi, o in sorted(enumerate(prods), key=lambda t: (round(t[1]["box"][1] / H * 8), t[1]["box"][0])):
        fr = find_plate(rgb, o["box"], limit=False) if not people else None      # a big coloured shape (a card) that holds the product
        layers.append(box_layer("product", o, **art_of(("q", qi)), **({"frame_plate": fr} if fr and fr["w"] * fr["h"] > 0.5 * (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]) / (W * H) else {})))
    chosen = sorted(logos, key=lambda o: (bool(o.get("on_object")), -((o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))))[:6]     # marks of the template's own brand first, never cut off by marks printed on objects
    for o in sorted(chosen, key=lambda o: (o["box"][0] + o["box"][2])):          # every logo place of the template, left to right
        layers.append(box_layer("logo", o, align="center", plate=None if o.get("tile") else find_plate(rgb, o["box"], limit=False), clip=o.get("clip"), on_object=bool(o.get("on_object"))))

    # text: every text block the detector found is a slot of its own (no roles): its place, size, colour, alignment, the box behind it
    # if it has one, and a small crop of the original words so the user can see which slot he is filling. Reading order: top to bottom.
    styled = []
    for b in blocks:
        st = text_style(rgb, b)
        styled.append({"b": b, "st": st, "n": len(b["lines"]), "lh": b["lh"] / H, "cy": (b["box"][1] + b["box"][3]) / 2 / H, "cx": (b["box"][0] + b["box"][2]) / 2 / W})
    styled.sort(key=lambda s_: (round(s_["cy"] * 40), s_["cx"]))
    for i, s_ in enumerate(styled[:8]):
        x0, y0, x1, y1 = s_["b"]["box"]
        plate = None if s_["b"].get("noplate") else find_plate(rgb, s_["b"]["box"])
        weight = 800 if s_["lh"] > 0.07 else 700 if s_["st"]["ink"] > 0.2 else 500
        layers.append({"type": "text", "slot": i, "role": "slot", "x": fx(x0), "y": fy(y0), "w": fx(x1 - x0), "h": fy(y1 - y0),
                       "color": "#1f2937" if s_["b"].get("on_object") else s_["st"]["color"], "on_object": bool(s_["b"].get("on_object")), "align": s_["st"]["align"], "weight": weight,
                       "fontSize": round(s_["lh"] * 1.05, 4), "uppercase": False, "lines": s_["n"], "gradient": s_["st"].get("gradient"), "fx": s_["st"].get("fx"), "thumb": text_thumb(rgb, s_["b"]["box"]),
                       "plate": plate, "plate_icon": plate_icon(rgb, plate, s_["b"]["box"]) if plate else None, "rotation": (plate or {}).get("rotation", 0),
                       "clip": round(clip_p[id(s_["b"])], 2) if id(s_["b"]) in clip_p else None})

    # Is a mark printed on an object (a card, a coin, an app icon) the SAME brand as a free-standing logo of the template? The user's logo
    # replaces only a mark that is: a partner's or an app's mark on an object stays as it is.
    try:
        import template_clip as CL2
        lg_l = [l for l in layers if l["type"] == "logo"]
        free_l = [l for l in lg_l if not l.get("on_object")]
        on_l = [l for l in lg_l if l.get("on_object")]
        if free_l and on_l:
            bx = lambda l: [l["x"] * W, l["y"] * H, (l["x"] + l["w"]) * W, (l["y"] + l["h"]) * H]
            sm_ = CL2.image_sims(img, [bx(l) for l in on_l], [bx(l) for l in free_l])
            if sm_:
                for l, row in zip(on_l, sm_):
                    l["brand_sim"] = round(max(row), 2)
                    print("[clip] on-object logo", [round(l[k], 2) for k in ("x", "y", "w", "h")], "brand_sim=%.2f" % max(row), flush=True)
    except Exception as e:
        print("[analyze] brand similarity skipped:", repr(e)[:150], flush=True)

    ratio = W / H
    aspect = "landscape" if ratio > 1.3 else "story" if ratio < 0.62 else "portrait" if ratio < 0.9 else "square"
    return {"aspect": aspect, "ratio": round(ratio, 4), "background": background, "gradient": stops, "layers": layers,
            "debug": debug_picture(rgb, layers, raw_blocks, raw_logos),
            "found": {"text": len(blocks), "persons": len(people), "products": len(prods), "logos": len(logos), "decorations": len(decor_boxes), "icons": sum(1 for l in layers if l.get("plate_icon"))}, "model": vlm_name, "build": "aaa-fix26", "clip_status": clip_status, "scores": list(SCORES)[:60], "lockups": list(LOCKUPS)[:4]}
