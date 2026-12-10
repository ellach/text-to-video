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


def _strong(img, box):
    """Printed text or a coloured logo (strong contrast or colour) as opposed to a faint embossed pattern or a shadow."""
    import cv2
    a = np.asarray(img.convert("RGB"))
    x0, y0, x1, y1 = [int(v) for v in box]
    c = a[max(0, y0):y1, max(0, x0):x1]
    if c.size == 0:
        return False
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV).astype(np.float32)
    lum = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return bool(lum.std() > 28 or np.percentile(hsv[..., 1], 90) > 110 or (lum.max() - lum.min()) > 110)


def _ink(img, box, pad=6):
    """Only the pixels of a printed mark (text, logo tile) inside its box: those that differ strongly from the surface around the box.
    Everything else in the box (a pattern, the surface) is left alone."""
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    outer = a[Y0:Y1, X0:X1]
    ring = np.ones(outer.shape[:2], bool)
    ring[max(0, y0 - Y0):y1 - Y0, max(0, x0 - X0):x1 - X0] = False
    ref = np.median(outer[ring], axis=0) if ring.sum() > 20 else np.median(outer.reshape(-1, 3), axis=0)
    m = np.zeros((H, W), bool)
    m[max(0, y0):y1, max(0, x0):x1] = (np.abs(a[max(0, y0):y1, max(0, x0):x1] - ref).sum(axis=2) > 70)
    return m


def _sweep_ink(img, mask, protect=None):
    """A printed mark has soft edges, a tiny dot or a (R) next to it that the first mask misses; what stays is a pale ghost, and the fill
    takes its colour from the leftovers. Next to every erased group of marks, any pixel that lies on the line between the backdrop colour
    and that group's own ink colour (a fringe or a dot of the same print) belongs to the mark and is erased too.
    Never inside `protect` (places and objects that stay)."""
    import cv2
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    m = mask > 0
    if not m.any():
        return mask
    n, lab = cv2.connectedComponents(cv2.dilate(m.astype(np.uint8), np.ones((41, 41), np.uint8)), connectivity=8)
    out = m.copy()
    for gi in range(1, n):
        zone_m = (lab == gi) & m
        if zone_m.sum() < 80:
            continue
        zu = zone_m.astype(np.uint8)
        near = cv2.dilate(zu, np.ones((37, 37), np.uint8)) > 0
        ring = near & ~(cv2.dilate(zu, np.ones((21, 21), np.uint8)) > 0)
        if protect is not None:
            ring &= ~protect
        if ring.sum() < 200:
            continue
        bg = np.median(a[ring], axis=0)
        inside = zone_m & (np.abs(a - bg).sum(axis=2) > 120)
        if inside.sum() < 40:
            continue
        v = np.median(a[inside], axis=0) - bg
        span2 = float((v * v).sum())
        if span2 < 80.0 ** 2:
            continue
        p = a - bg
        t = (p * v).sum(axis=2) / span2
        perp = np.sqrt(np.maximum(((p - t[..., None] * v) ** 2).sum(axis=2), 0))
        cand = near & ~zone_m & (t > 0.3) & (perp < 0.2 * np.sqrt(span2))
        cand = (cv2.dilate(cand.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & near
        if protect is not None:
            cand &= ~protect
        out |= cand
    return out.astype(np.uint8) * 255


def _protected(fg, spare, place, W, H):
    """Foreground pieces that stay exactly as they are: those that lie (mostly) inside a place the user wants left alone (a partner's logo,
    an app icon). A piece that is mostly inside the place where the user's own logo goes is what is being replaced, so it is never protected."""
    import cv2
    sb = [(int(k[0] * W), int(k[1] * H), int((k[0] + k[2]) * W), int((k[1] + k[3]) * H)) for k in (spare or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    pb = [(int(k[0] * W), int(k[1] * H), int((k[0] + k[2]) * W), int((k[1] + k[3]) * H)) for k in (place or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    if not sb or fg is None or not fg.any():
        return []
    n, lab = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        comp = lab == i
        area = int(comp.sum())
        if not area:
            continue
        in_spare = sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in sb)
        in_place = sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in pb)
        if in_spare / area > 0.35 and in_place / area < 0.35:
            out.append(comp)
    return out


def find_masks(img, foreground, keep=None, spare=None, place=None, hold=None, texts=None):
    """Text boxes (OCR, any language) and the foreground: whatever stands out from the backdrop (people, products, a coin...).
    No list of object names: the foreground model decides what is an object and what is the backdrop."""
    import template_models as TM
    words = TM.ocr(img)
    fg = foreground(img)
    W, H = img.size
    if fg is not None and fg.any() and spare:
        fg = fg.copy()
        for comp in _protected(fg, spare, place, W, H):      # a partner's logo, an app icon: not erased, not cut out, it stays in the picture
            fg[comp] = False
    # places the template's own logos sit at, when the user has no logo of his own: nothing is erased there
    sb = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (spare or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    in_spare = lambda bx: any(b[0] <= (bx[0] + bx[2]) / 2 <= b[2] and b[1] <= (bx[1] + bx[3]) / 2 <= b[3] for b in sb)
    words = [w for w in words if not in_spare(w["box"])]
    # Only what the user's own content REPLACES is erased: the words inside the text places the page declared (with a little margin), and
    # the one logo place. Writing or marks anywhere else (a partner's big name that no logo box covers) stay as they are, never smeared.
    tb = [(k[0] * W - 0.012 * W, k[1] * H - 0.012 * H, (k[0] + k[2]) * W + 0.012 * W, (k[1] + k[3]) * H + 0.012 * H) for k in (texts or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    in_text = lambda bx: any(b[0] <= (bx[0] + bx[2]) / 2 <= b[2] and b[1] <= (bx[1] + bx[3]) / 2 <= b[3] for b in tb)
    pbx = [(k[0] * W - 0.01 * W, k[1] * H - 0.01 * H, (k[0] + k[2]) * W + 0.01 * W, (k[1] + k[3]) * H + 0.01 * H) for k in (place or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    in_place = lambda bx: any(b[0] <= (bx[0] + bx[2]) / 2 <= b[2] and b[1] <= (bx[1] + bx[3]) / 2 <= b[3] for b in pbx)
    if tb:
        words = [w for w in words if in_text(w["box"]) or in_place(w["box"])]
    # Places the page said STAY that the object step could not cut out (the foreground model did not see them): nothing in them is erased, whatever
    # is printed on them and whatever the foreground model says about them later.
    hb = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (hold or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    in_hold = lambda bx: any(b[0] <= (bx[0] + bx[2]) / 2 <= b[2] and b[1] <= (bx[1] + bx[3]) / 2 <= b[3] for b in hb)
    if hb:
        words = [w for w in words if not in_hold(w["box"])]
        if fg is not None and fg.any():
            import cv2
            n_h, lab_h = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
            fg = fg.copy()
            for i_h in range(1, n_h):
                comp_h = lab_h == i_h
                a_h = int(comp_h.sum())
                if a_h and sum(int(comp_h[max(0, int(b[1])):int(b[3]), max(0, int(b[0])):int(b[2])].sum()) for b in hb) / a_h > 0.35:
                    fg[comp_h] = False
    fine = []
    kb = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (keep or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    if kb:
        # Places the user gives no photo for stay as they are in the template: no object, no print on it is erased there.
        import cv2
        inside = lambda bx: any(b[0] <= (bx[0] + bx[2]) / 2 <= b[2] and b[1] <= (bx[1] + bx[3]) / 2 <= b[3] for b in kb)
        for w in words:
            if inside(w["box"]) and _strong(img, w["box"]):
                fine.append(_ink(img, w["box"]))
        words = [w for w in words if not inside(w["box"])]
        if fg is not None and fg.any():
            n, lab = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
            fg = fg.copy()
            for i in range(1, n):
                comp = lab == i
                area = int(comp.sum())
                inside = sum(int(comp[int(b[1]):int(b[3]), int(b[0]):int(b[2])].sum()) for b in kb)
                if area and inside / area > 0.35:
                    fg[comp] = False
    masks = [fg] if fg is not None and fg.any() else []
    # logos and brand marks are flat graphics, so the foreground model often misses them: ask the detector for them by name
    for d in TM.detect(img, "a logo. a watermark. a brand mark.", 0.25, 0.2):
        x0, y0, x1, y1 = [int(v) for v in d["box"]]
        if in_spare(d["box"]) or in_hold(d["box"]):
            continue
        if tb and pbx and not in_place(d["box"]):          # with the user's logo only the one logo place is replaced
            continue
        if any(b[0] <= (x0 + x1) / 2 <= b[2] and b[1] <= (y0 + y1) / 2 <= b[3] for b in kb):
            if _strong(img, d["box"]):
                fine.append(_ink(img, d["box"]))
            continue
        if (x1 - x0) * (y1 - y0) < 0.25 * img.width * img.height:
            m = np.zeros((img.height, img.width), bool)
            m[max(0, y0):y1, max(0, x0):x1] = True
            masks.append(m)
    # The place the page chose for the user's own logo is erased whatever the detectors saw there: what is replaced is always taken out.
    for k in (place or []):
        if isinstance(k, (list, tuple)) and len(k) == 4:
            x0, y0, x1, y1 = int(k[0] * W), int(k[1] * H), int((k[0] + k[2]) * W), int((k[1] + k[3]) * H)
            if x1 > x0 and y1 > y0 and (x1 - x0) * (y1 - y0) < 0.25 * W * H:
                m = np.zeros((H, W), bool)
                m[max(0, y0):y1, max(0, x0):x1] = True
                masks.append(m)
    # the printed ink inside every declared text place goes too, also where the word reader missed a word (a small last line)
    for k in (texts or []):
        if isinstance(k, (list, tuple)) and len(k) == 4:
            bx = (k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H)
            if (bx[2] - bx[0]) * (bx[3] - bx[1]) < 0.3 * W * H and not in_spare([bx[0], bx[1], bx[2], bx[3]]) and not in_hold([bx[0], bx[1], bx[2], bx[3]]):
                masks.append(_ink(img, bx))
    return words, masks, fine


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
    # a shadow is the backdrop's own colour, only darker: a different colour (a dark door, a plant) is part of the picture, not a shadow
    px = np.asarray(img, np.float32)
    chroma = px / (px.sum(axis=2, keepdims=True) + 1.0)
    ref_c = np.median(chroma[ring], axis=0)
    same = np.abs(chroma - ref_c).sum(axis=2) < 0.10
    cand = (near & (m == 0) & (lum < ref - 10) & same).astype(np.uint8)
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
    # Bright or very different objects that stay in the picture (a white button, a sticker) must not bleed into the fill:
    # leave out clean pixels far from the colour AROUND THE HOLE (not the typical colour of the whole picture: a cream sky and an orange
    # ground are both backdrop, and a hole in the cream must be filled with cream).
    def build(wt, region):
        fld = np.zeros_like(small)
        hv = np.zeros((sh, sw), bool)
        for sigma in (2, 4, 8, 16, 32, 64):
            num = cv2.GaussianBlur(small * wt[..., None], (0, 0), sigma)
            den = cv2.GaussianBlur(wt, (0, 0), sigma)
            ok = (den > 0.05) & ~hv
            fld[ok] = num[ok] / den[ok][:, None]
            hv |= ok
        if not hv[region].all():
            fld[~hv] = small[wt > 0].mean(0) if (wt > 0).any() else 128
        return fld
    n_c, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    field = small.copy()                      # outside the holes the picture itself (zeros there would darken the edges when the field is smoothed)
    done = np.zeros((sh, sw), bool)
    if 1 < n_c <= 30:
        kz = max(5, int(0.12 * sw) | 1)
        for ci in range(1, n_c):
            mc_ = lab == ci
            zone = (cv2.dilate(mc_.astype(np.uint8), np.ones((kz, kz), np.uint8)) > 0) & ~bad
            if zone.sum() < 10:
                continue
            typ_c = np.median(small[zone], axis=0)
            wc = w * (np.abs(small - typ_c).max(axis=2) <= 70)
            if wc.sum() < 20:
                continue
            fc = build(wc, mc_)
            field[mc_] = fc[mc_]
            done |= mc_
    rest = m & ~done
    if rest.any() or not done.any():
        typ = np.median(small[w > 0], axis=0) if (w > 0).any() else None
        w2 = w
        if typ is not None:
            w2c = w * (np.abs(small - typ).max(axis=2) <= 70)
            if w2c.sum() > 0.3 * w.sum():
                w2 = w2c
        fr = build(w2, rest if rest.any() else m)
        field[rest] = fr[rest]
        if not done.any():
            field = fr
    field = cv2.GaussianBlur(field, (0, 0), 2)
    return cv2.resize(field, (W, H), interpolation=cv2.INTER_CUBIC)


def patch_fill(img, mask, tile_frac=0.14, margin=0.02):
    """Fill the erased area with real pieces of the template itself: for every tile of the erased area, find the clean piece of the
    picture (no object, no text) whose surroundings look most like the surroundings of the hole, and copy it in (colour-matched).
    This keeps the template's own look, confetti and bokeh included. A tile with no clean piece to copy is first tried smaller,
    then gets the smooth backdrop, so an object is never left in the picture."""
    import cv2
    a = np.asarray(img, np.float32).copy()
    H, W = a.shape[:2]
    field = smooth_backdrop(img, mask)
    a[mask > 0] = field[mask > 0]                      # the safe default everywhere in the erased area
    T0 = max(48, int(tile_frac * max(W, H)))
    km = max(3, int(margin * max(W, H)) | 1)
    clean = cv2.dilate((mask > 0).astype(np.uint8), np.ones((km, km), np.uint8)) == 0      # pieces we may copy from
    orig = np.asarray(img, np.float32)
    if clean.sum() < 48 * 48:
        return a
    integ = cv2.integral(clean.astype(np.uint8))

    def all_clean(y, x, h, w):
        return integ[y + h, x + w] - integ[y, x + w] - integ[y + h, x] + integ[y, x] == h * w

    known = (mask == 0)

    def fill(y0, x0, y1, x1, T):
        hole = ~known[y0:y1, x0:x1]
        if not hole.any():
            return
        h, w = y1 - y0, x1 - x0
        r = max(8, T // 5)
        ey0, ex0, ey1, ex1 = max(0, y0 - r), max(0, x0 - r), min(H, y1 + r), min(W, x1 + r)
        ctx_known = known[ey0:ey1, ex0:ex1].copy()
        ctx_known[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0] = False
        best, best_c = None, 1e18
        if ctx_known.sum() >= 50:
            ctx = a[ey0:ey1, ex0:ex1]
            stride = max(6, T // 6)
            for sy in range(0, H - (ey1 - ey0) + 1, stride):
                for sx in range(0, W - (ex1 - ex0) + 1, stride):
                    if not all_clean(sy + (y0 - ey0), sx + (x0 - ex0), h, w):
                        continue
                    cand = a[sy:sy + (ey1 - ey0), sx:sx + (ex1 - ex0)]
                    c = np.abs(cand[ctx_known] - ctx[ctx_known]).mean()
                    if c < best_c:
                        best, best_c = (sy, sx), c
        if best is None:
            if T > 48 and min(h, w) > 48:                       # try again with four smaller tiles
                my, mx = (y0 + y1) // 2, (x0 + x1) // 2
                for (a0, b0, a1, b1) in ((y0, x0, my, mx), (y0, mx, my, x1), (my, x0, y1, mx), (my, mx, y1, x1)):
                    fill(a0, b0, a1, b1, T // 2)
            return                                                # else: the smooth backdrop stays
        sy, sx = best
        src = a[sy:sy + (ey1 - ey0), sx:sx + (ex1 - ex0)]
        ctx = a[ey0:ey1, ex0:ex1]
        shift = (ctx[ctx_known] - src[ctx_known]).mean(0)         # match the colour at the seam
        tile = src[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0] + np.clip(shift, -25, 25)
        sub = a[y0:y1, x0:x1]
        sub[hole] = tile[hole]
        known[y0:y1, x0:x1] |= hole

    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return a
    for ty in range(int(ys.min()) // T0 * T0, int(ys.max()) + 1, T0):
        for tx in range(int(xs.min()) // T0 * T0, int(xs.max()) + 1, T0):
            fill(max(0, ty), max(0, tx), min(H, ty + T0), min(W, tx + T0), T0)
    return a


def _blend(orig, field, mask, grain=True):
    """The smooth backdrop goes into the erased area with a soft edge, with the picture's own grain added so it does not look flat."""
    import cv2
    o = np.asarray(orig, np.float32)
    keep = mask == 0
    gray = cv2.cvtColor(np.asarray(orig), cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    sigma = float(hf[keep].std()) if keep.sum() > 100 else 0.0
    field = np.asarray(field, np.float32)
    f = field + (np.random.default_rng(0).normal(0, min(sigma, 5.0), field.shape[:2])[..., None] if grain else 0)
    # The soft edge lies OUTSIDE the erased area: inside it the fill is used completely. (A soft edge centred on the mask's own edge lets 10-30% of
    # the old object's rim show through just inside the mask: a faint outline, a ghost of the old logo.)
    r = 10
    wide = cv2.dilate((mask > 0).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(np.float32)
    soft = cv2.GaussianBlur(wide, (0, 0), 8.0)[..., None]
    soft = np.maximum(soft, (mask > 0).astype(np.float32)[..., None])
    return Image.fromarray(np.clip(o * (1 - soft) + f * soft, 0, 255).astype(np.uint8))


_sdxl = {}
SDXL_ID = os.environ.get("INPAINT_MODEL", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
PROMPT = "soft out-of-focus background in the same colours as the surroundings, a few small faint bokeh lights and tiny confetti, subtle, seamless"
NEGATIVE = "people, person, face, hands, products, bottles, jars, boxes, objects, balloons, large bright circles, big white blobs, pink, flares, text, letters, numbers, logo, watermark, frame, border, rectangles, patches, many dots"


def _get_sdxl():
    if "p" not in _sdxl:
        import torch
        from diffusers import AutoPipelineForInpainting
        try:
            pipe = AutoPipelineForInpainting.from_pretrained(SDXL_ID, torch_dtype=torch.float16, variant="fp16")
        except Exception:
            pipe = AutoPipelineForInpainting.from_pretrained(SDXL_ID, torch_dtype=torch.float16)
        pipe.enable_model_cpu_offload()
        _sdxl["p"] = pipe
    return _sdxl["p"]


def sdxl_fill(img, mask):
    """SDXL inpainting: paints new background (bokeh, confetti) inside the mask. The caller pastes the original back outside it."""
    W, H = img.size
    k = 1024 / max(W, H)
    w, h = max(64, int(round(W * k / 8)) * 8), max(64, int(round(H * k / 8)) * 8)
    pipe = _get_sdxl()
    out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=img.resize((w, h), Image.LANCZOS),
               mask_image=Image.fromarray(mask).resize((w, h), Image.NEAREST), width=w, height=h,
               strength=0.65, guidance_scale=6.0, num_inference_steps=30).images[0]
    return out.resize((W, H), Image.LANCZOS)


def lama_fill(img, mask):
    return _get_lama()(img, Image.fromarray(mask)).convert("RGB").crop((0, 0, img.width, img.height))


LAST_DEBUG = []     # what was decided for every foreground piece of the last template (sent back for the debug recording)


def _extract_objects(img, foreground, keep, replace=None, spare=None, stamp=None, brand=None, place=None, texts=None):
    """The objects of the template that stay (the box): each one cut out of the ORIGINAL picture with its alpha, the printed text and
    logos on it removed (its embossed details stay). They are given back as layers; the background itself has them erased."""
    import cv2
    import template_models as TM
    W, H = img.size
    kb = [(int(k[0] * W), int(k[1] * H), int((k[0] + k[2]) * W), int((k[1] + k[3]) * H)) for k in (keep or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    LAST_DEBUG.clear()
    fg = foreground(img)
    if (not kb and replace is None) or fg is None or not fg.any():
        return []
    rb = [(int(k[0] * W), int(k[1] * H), int((k[0] + k[2]) * W), int((k[1] + k[3]) * H)) for k in (replace or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    pb = [(int(k[0] * W), int(k[1] * H), int((k[0] + k[2]) * W), int((k[1] + k[3]) * H)) for k in (place or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    tb2 = [(int(k[0] * W - 0.012 * W), int(k[1] * H - 0.012 * H), int((k[0] + k[2]) * W + 0.012 * W), int((k[1] + k[3]) * H + 0.012 * H)) for k in (texts or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    text_px = None
    if replace is not None:
        text_px = np.zeros((H, W), bool)
        for w_ in TM.ocr(img):
            tx0, ty0, tx1, ty1 = [int(v) for v in w_["box"]]
            text_px[max(0, ty0):ty1, max(0, tx0):tx1] = True
    if spare:
        fg = fg.copy()
        for comp_ in _protected(fg, spare, place, W, H):
            fg[comp_] = False
    n, lab = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        comp = lab == i
        area = int(comp.sum())
        if area >= 0.0004 * W * H:
            ys_d, xs_d = np.where(comp)
            _d = {"box": [round(float(xs_d.min()) / W, 3), round(float(ys_d.min()) / H, 3), round(float(xs_d.max() + 1 - xs_d.min()) / W, 3), round(float(ys_d.max() + 1 - ys_d.min()) / H, 3)],
                  "area": round(area / float(W * H), 4)}
            if text_px is not None:
                _d["text"] = round(float((comp & text_px).sum()) / area, 2)
            _d["in_keep"] = round(sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in kb) / area, 2)
            _d["in_replace"] = round(sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in rb) / area, 2)
            LAST_DEBUG.append(_d)
        if replace is not None:
            # everything in the picture stays except the photo places the user fills with his own photo (a flying coin, a small prop: all stay)
            if area < 0.0015 * W * H:
                continue
            # a piece mostly inside a place the page said STAYS (the template's own products, coins...) is an object whatever is printed on it
            kin = sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in kb)
            if kin / area <= 0.5 and text_px is not None and float((comp & text_px).sum()) / area > 0.4:        # letters of a headline are text, not an object
                # ...but only when they are one flat colour: a product with a big printed label is also mostly "text", and it must come back as a layer
                # (a piece that is erased from the backdrop and not given back is simply lost)
                # Writing that lies inside a text place the page fills with the user's words is the OLD writing: it never comes back as an object.
                if tb2 and sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in tb2) / area > 0.5:
                    continue
                if float(np.asarray(img)[comp].reshape(-1, 3).std(axis=0).mean()) < 32.0:
                    continue
            # a piece that lies in the place of the user's logo is the template's own logo: it goes, it does not come back as an object
            if pb and sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in pb) / area > 0.5 and kin / area <= 0.5:
                continue
            gone = sum(int(comp[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in rb)
            if gone / area <= 0.35:
                comps.append(comp)
            elif rb:
                # A piece that is mostly the photo the user replaces (the woman) can be joined to things that stay (products on the shelf next to her
                # feet). Without her place the rest is cut into its own pieces: those come back as objects, they are not lost with her.
                rest = comp.copy()
                for b in rb:
                    rest[max(0, b[1]):b[3], max(0, b[0]):b[2]] = False
                # Only what lies in a place the page said STAYS is kept: the rest is an edge of the replaced picture (a strip of hair, a sliver of
                # the coin she holds) and would show as a ghost next to the user's photo.
                if not kb:
                    rest[:] = False        # nothing is meant to stay: what sticks out of the replaced boxes is the rest of those same things
                else:
                    near = np.zeros((H, W), bool)
                    mg = max(6, int(0.012 * W))
                    for b in kb:
                        near[max(0, b[1] - mg):b[3] + mg, max(0, b[0] - mg):b[2] + mg] = True
                    rest &= near
                rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                n2, lab2 = cv2.connectedComponents(rest, connectivity=8)
                for j in range(1, n2):
                    sub = lab2 == j
                    sa = int(sub.sum())
                    if sa < 0.0015 * W * H:
                        continue
                    kin2 = sum(int(sub[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum()) for b in kb)
                    if kin2 / sa <= 0.5 and text_px is not None and float((sub & text_px).sum()) / sa > 0.4:
                        continue
                    comps.append(sub)
            continue
        if area < 0.01 * W * H:
            continue
        inside = sum(int(comp[b[1]:b[3], b[0]:b[2]].sum()) for b in kb)
        if inside / area > 0.35:
            comps.append(comp)
    if not comps:
        return []
    def _host_area(cx, cy):          # the smallest kept place (a coin, a card) the mark lies in
        a = [(b[2] - b[0]) * (b[3] - b[1]) for b in kb if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        return min(a) if a else float(W * H)
    _host_small = lambda cx, cy: _host_area(cx, cy) < 0.06 * W * H
    dino_marks = [d["box"] for d in TM.detect(img, "a logo. a watermark. a brand mark.", 0.25, 0.2)]
    marks = [w["box"] for w in TM.ocr(img)] + dino_marks
    small_marks = []
    # Small kept things (coins, stickers): look inside each one at a bigger scale for an emblem. Only a mark well inside the thing counts
    # (its middle, a fifth to a half of its size): a box that follows the rim or covers all of it is the thing itself, not a print.
    try:
        for kb_ in kb:
            if (kb_[2] - kb_[0]) * (kb_[3] - kb_[1]) >= 0.06 * W * H:
                continue
            cx0, cy0, cx1, cy1 = max(0, kb_[0]), max(0, kb_[1]), min(W, kb_[2]), min(H, kb_[3])
            if cx1 - cx0 < 24 or cy1 - cy0 < 24:
                continue
            crop_ = img.crop((cx0, cy0, cx1, cy1))
            sc = 448.0 / max(crop_.size)
            crop_ = crop_.resize((max(8, int(crop_.width * sc)), max(8, int(crop_.height * sc))))
            cw_, ch_ = crop_.size
            for d_ in TM.detect(crop_, "an emblem. a monogram. an engraved letter.", 0.2, 0.2):
                bx_ = d_["box"]
                fw, fh = (bx_[2] - bx_[0]) / cw_, (bx_[3] - bx_[1]) / ch_
                inner = bx_[0] > 0.12 * cw_ and bx_[1] > 0.12 * ch_ and bx_[2] < 0.88 * cw_ and bx_[3] < 0.88 * ch_
                if inner and 0.2 <= fw <= 0.6 and 0.2 <= fh <= 0.6:
                    small_marks.append([cx0 + bx_[0] / sc, cy0 + bx_[1] / sc, cx0 + bx_[2] / sc, cy0 + bx_[3] / sc])
    except Exception as e:
        print("closer look at small objects skipped:", repr(e)[:150], flush=True)
    marks = marks + small_marks
    # places the user wants left alone (the card's payment marks, say) are not taken out of the objects either
    sb_ = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (spare or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    if sb_:
        marks = [m for m in marks if not any(b[0] <= (m[0] + m[2]) / 2 <= b[2] and b[1] <= (m[1] + m[3]) / 2 <= b[3] for b in sb_)]
        small_marks = [m for m in small_marks if any(m is x for x in marks)]
    # on a big object (the card) only the marks the user's logo replaces are taken out; a chip, a payment mark or a signature stays
    bb_ = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (brand or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    if bb_:
        def _keep_mark(m):
            cx_, cy_ = (m[0] + m[2]) / 2, (m[1] + m[3]) / 2
            if any(m is x for x in small_marks) or _host_small(int(cx_), int(cy_)):
                return True
            return any(b[0] <= cx_ <= b[2] and b[1] <= cy_ <= b[3] for b in bb_)
        marks = [m for m in marks if _keep_mark(m)]
    st_ = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (stamp or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    tx_ = [(k[0] * W, k[1] * H, (k[0] + k[2]) * W, (k[1] + k[3]) * H) for k in (texts or []) if isinstance(k, (list, tuple)) and len(k) == 4]
    arr = np.asarray(img)
    out = []
    for comp in comps:
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros((H, W), np.uint8)
        cv2.drawContours(solid, cnts, -1, 255, thickness=-1)             # no holes inside the object
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))      # no notches along the edge
        solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        ys, xs = np.where(solid > 0)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        crop = img.crop((x0, y0, x1, y1))
        mc = solid[y0:y1, x0:x1]
        hole = np.zeros(mc.shape, bool)
        hole_w = np.zeros(mc.shape, bool)
        taken = []                                                    # logo marks taken out of this object: the user's logo goes there
        obj_area = float((mc > 0).sum())
        hsv_all = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        for b in marks:
            cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
            if (b[2] - b[0]) * (b[3] - b[1]) > 0.25 * obj_area:          # a mark as big as the object is not a print (shading, edges)
                continue
            if 0 <= cy < H and 0 <= cx < W and solid[cy, cx] > 0 and (any(b is m_ for m_ in small_marks) or (_host_small(cx, cy) and (b[2] - b[0]) * (b[3] - b[1]) < 0.7 * _host_area(cx, cy))):
                # a small object (a coin, a sticker): a mark on it is taken out whole, even when it is only embossed
                bx0, by0, bx1, by1 = [int(v) for v in b]
                whole = np.zeros((H, W), bool)
                whole[max(0, by0):by1, max(0, bx0):bx1] = True
                hole_w |= whole[y0:y1, x0:x1]
                taken.append([bx0, by0, bx1, by1])
            elif 0 <= cy < H and 0 <= cx < W and solid[cy, cx] > 0 and _strong(img, b):
                ink = _ink(img, b)
                # real print is coloured or dark; the faint grey shading of the surface is not
                col = (hsv_all[..., 1] > 70) | (arr.astype(np.int32).sum(axis=2) < 3 * 150)
                hole |= (ink & col)[y0:y1, x0:x1]
                if any(b is m_ for m_ in dino_marks):
                    taken.append([int(v) for v in b])
        for sb in st_:                                               # where the user's logo is printed on this object: the old print there goes
            scx, scy = int((sb[0] + sb[2]) / 2), int((sb[1] + sb[3]) / 2)
            if 0 <= scy < H and 0 <= scx < W and solid[scy, scx] > 0 and (sb[2] - sb[0]) * (sb[3] - sb[1]) < 0.45 * obj_area:
                whole = np.zeros((H, W), bool)
                whole[max(0, int(sb[1])):int(sb[3]), max(0, int(sb[0])):int(sb[2])] = True
                hole_w |= whole[y0:y1, x0:x1]
        # text places of the page that lie on this object (a line printed on the box, a word on a tile): the user's words go there, so the old print goes
        for tx in tx_:
            tcx, tcy = int((tx[0] + tx[2]) / 2), int((tx[1] + tx[3]) / 2)
            if 0 <= tcy < H and 0 <= tcx < W and solid[tcy, tcx] > 0 and (tx[2] - tx[0]) * (tx[3] - tx[1]) < 0.45 * obj_area:
                hole |= _ink(img, tx, pad=4)[y0:y1, x0:x1]
        k_h = max(13, int(0.045 * max(x1 - x0, y1 - y0)) | 1)
        hole = cv2.dilate(hole.astype(np.uint8) * 255, np.ones((k_h, k_h), np.uint8)) > 0     # wide: tiles have soft edges and glow
        hole |= cv2.dilate(hole_w.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0      # a mark taken out whole: only a little wider than the mark itself
        hole &= mc > 0
        if hole.any():
            pix = np.asarray(crop, np.uint8).copy()
            # big flat prints (the card's emblem and its tile) are filled with the object's own surface colour, made only from pixels of
            # the object itself next to the hole; small ones (a coin's emblem) are filled by LaMa, which keeps shading and edges
            n_, lab_ = cv2.connectedComponents(hole.astype(np.uint8))
            big = np.zeros(hole.shape, bool)
            for i_ in range(1, n_):
                if (lab_ == i_).sum() > 0.012 * W * H:
                    big |= lab_ == i_
            small_h = hole & ~big
            if small_h.any():
                try:
                    filled = np.asarray(lama_fill(crop, (small_h * 255).astype(np.uint8)), np.uint8)
                except Exception as e:                                      # no LaMa: the surface colour around
                    print("lama skipped for the object:", repr(e)[:200], flush=True)
                    filled = np.clip(np.asarray(smooth_backdrop(crop, (small_h * 255).astype(np.uint8)), np.float32), 0, 255).astype(np.uint8)
                pix[small_h] = filled[small_h]
            if big.any():
                src = pix.astype(np.float32)
                near = cv2.dilate(big.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
                valid = (mc > 0) & ~(cv2.dilate(hole.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
                ring = valid & near
                if ring.sum() > 50:
                    typ = np.median(src[ring], axis=0)
                    valid = valid & (np.abs(src - typ).max(axis=2) < 60)       # a coin or a chip next to the hole does not bleed in
                w0 = valid.astype(np.float32)
                field = np.zeros_like(src)
                have = np.zeros(hole.shape, bool)
                for sg in (6, 12, 24, 48, 96):
                    num = cv2.GaussianBlur(src * w0[..., None], (0, 0), sg)
                    den = cv2.GaussianBlur(w0, (0, 0), sg)
                    ok = (den > 0.02) & ~have
                    field[ok] = num[ok] / den[ok][:, None]
                    have |= ok
                if have[big].all():
                    pix[big] = np.clip(field[big], 0, 255).astype(np.uint8)
                else:
                    print("flat fill had no surface pixels; LaMa instead", flush=True)
                    try:
                        filled = np.asarray(lama_fill(crop, (big * 255).astype(np.uint8)), np.uint8)
                        pix[big] = filled[big]
                    except Exception as e:
                        print("lama skipped:", repr(e)[:200], flush=True)
        else:
            pix = np.asarray(crop, np.uint8).copy()
        alpha = cv2.GaussianBlur(mc, (0, 0), 1.6)
        out.append({"box": [x0, y0, x1, y1], "marks": taken, "solid": solid > 0, "image": Image.fromarray(np.dstack([pix, alpha]).astype(np.uint8), "RGBA")})
    return out


def clean(img, foreground, max_side=1536, passes=2, filler="sdxl", keep=None, spare=None, replace=None, stamp=None, brand=None, place=None, texts=None):
    """Returns (clean_picture, mask_picture, info). Text, logos and objects are erased and filled by an inpainting model;
    everything outside the erased area stays exactly as it was. A second pass looks again for anything left over."""
    import cv2
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    cur, total, info = img, None, {"text_boxes": 0, "objects": [], "filler": filler}
    # Places that stay (the user gives no photo for them) are cut out as layers first; then EVERYTHING is erased from the background.
    kept_objects = []
    if keep or replace is not None:
        try:
            kept_objects = _extract_objects(img, foreground, keep, replace, spare, stamp, brand, place, texts)
        except Exception as e:
            print("object extraction failed:", repr(e)[:300], flush=True)
    # places that stay but whose pieces could not be cut out as objects are held: nothing is erased inside them
    hold = []
    for k_ in (keep or []):
        if isinstance(k_, (list, tuple)) and len(k_) == 4:
            cx_, cy_ = int((k_[0] + k_[2] / 2) * img.width), int((k_[1] + k_[3] / 2) * img.height)
            if not any(0 <= cy_ < ko["solid"].shape[0] and 0 <= cx_ < ko["solid"].shape[1] and ko["solid"][cy_, cx_] for ko in kept_objects):
                hold.append(k_)
    info["held"] = len(hold)
    keep = None
    import time as _t
    _t0 = _t.time()
    for _pi in range(passes):
        _t1 = _t.time()
        words, masks, fine = find_masks(cur, foreground, None, spare, place, hold, texts)
        print(f"[time] clean pass {_pi + 1}: find_masks {_t.time() - _t1:.1f}s (total so far {_t.time() - _t0:.1f}s)", flush=True)
        # Objects that stay are given back as cut-out layers right on top of their place: the background under them is erased only
        # up to their own outline, not grown wide (a wide flat ring around them shows against the real backdrop).
        ksol = None
        for ko in kept_objects:
            ksol = ko["solid"].copy() if ksol is None else (ksol | ko["solid"])
        if ksol is not None:
            kdil = cv2.dilate(ksol.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            masks = [mk & ~kdil for mk in masks]
            masks = [mk for mk in masks if mk.any()]
        if not words and not masks and not fine and ksol is None:
            break
        mask = build_mask(cur, words, masks)
        try:   # fringes and dots of the same print that the first mask missed; never inside places or objects that stay
            _prot = np.zeros(mask.shape[:2], bool)
            if ksol is not None:
                _prot |= cv2.dilate(ksol.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            for _b in list(spare or []) + list(hold or []):
                if isinstance(_b, (list, tuple)) and len(_b) == 4:
                    _y0, _y1 = max(0, int(_b[1] * cur.height)), int((_b[1] + _b[3]) * cur.height)
                    _x0, _x1 = max(0, int(_b[0] * cur.width)), int((_b[0] + _b[2]) * cur.width)
                    # a place that stays is protected; a wide box that mostly holds erased marks (a lockup around old logos) is not
                    if _y1 > _y0 and _x1 > _x0 and (mask[_y0:_y1, _x0:_x1] > 0).mean() < 0.15:
                        _prot[_y0:_y1, _x0:_x1] = True
            mask = _sweep_ink(cur, mask, _prot)
        except Exception as e:
            print("ink sweep failed:", repr(e)[:200], flush=True)
        if ksol is not None:
            mask = np.maximum(mask, cv2.dilate(ksol.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)))
        for fm in fine:                              # marks printed on a surface that stays: only their own pixels (a few px wider), nothing around
            mask = np.maximum(mask, cv2.dilate(fm.astype(np.uint8) * 255, np.ones((17, 17), np.uint8)))
        total = mask if total is None else np.maximum(total, mask)
        filled = None
        # A flat backdrop (one colour or a soft gradient) is filled with just the smooth backdrop: a model would invent dark patches in it.
        import cv2
        clean_px = np.asarray(cur)
        far = ~cv2.dilate(mask.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
        small = cv2.resize(clean_px, (96, 96), interpolation=cv2.INTER_AREA)
        far_small = cv2.resize(far.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST).astype(bool)
        gx = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 6)
        resid = np.abs(small.astype(np.float32) - gx).mean(axis=2)[far_small] if far_small.sum() > 200 else None
        flat = resid is not None and float(np.percentile(resid, 90)) < 14.0
        info["flat_backdrop"] = bool(flat)
        if flat:
            # wider than the erased area, so the faint shadows and halos around the old objects go too
            k = 2 * max(5, int(0.02 * max(cur.size))) + 1
            mask = np.maximum(mask, cv2.dilate(mask, np.ones((k, k), np.uint8)))
            total = mask if total is None else np.maximum(total, mask)
            filled = smooth_backdrop(cur, mask)
        if filler == "sdxl" and filled is None:
            try:
                # start from the stain-free smooth backdrop, so the model only adds a little texture and cannot invent big things
                base = _blend(cur, smooth_backdrop(cur, mask), mask, grain=False)
                filled = sdxl_fill(base, mask)
                # the model may add a little texture, never big bright or dark patches: keep it close to the smooth backdrop
                sm = np.asarray(smooth_backdrop(cur, mask), np.float32)
                fl = np.asarray(filled, np.float32)
                filled = np.clip(sm + np.clip(fl - sm, -36, 36), 0, 255).astype(np.uint8)
                # where the picture around a hole is locally flat (a wall, a sky), the model only adds smudges: the smooth backdrop is better there
                import cv2
                mb = (mask > 0).astype(np.uint8)
                near = cv2.dilate(mb, np.ones((9, 9), np.uint8)).astype(bool)
                n_c, lab = cv2.connectedComponents(mb, connectivity=8)
                cp = np.asarray(cur, np.float32)
                kbx = [(k[0] * cur.width, k[1] * cur.height, (k[0] + k[2]) * cur.width, (k[1] + k[3]) * cur.height) for k in (keep or []) if isinstance(k, (list, tuple)) and len(k) == 4]
                for ci in range(1, n_c):
                    comp = lab == ci
                    ring = cv2.dilate(comp.astype(np.uint8), np.ones((45, 45), np.uint8)).astype(bool) & ~near
                    ys_, xs_ = np.where(comp)
                    if any(b[0] <= xs_.mean() <= b[2] and b[1] <= ys_.mean() <= b[3] for b in kbx):
                        filled[comp] = sm[comp].astype(np.uint8)           # a small hole on a surface that stays: the surface colour
                        continue
                    if ring.sum() > 200 and cp[ring].std(axis=0).mean() < 12:
                        filled[comp] = sm[comp].astype(np.uint8)
            except Exception as e:                      # fall back to LaMa instead of failing the ad
                print("sdxl inpaint failed, using LaMa:", repr(e)[:300], flush=True)
                info["filler"] = "lama (sdxl failed)"
        if filled is None:
            filled = lama_fill(cur, mask)
        cur = _blend(cur, filled, mask, grain=True)
        print(f"[time] clean pass {_pi + 1} done at {_t.time() - _t0:.1f}s, flat_backdrop={info.get('flat_backdrop')}, filler={info.get('filler')}", flush=True)
        info["text_boxes"] += len(words)
        info["objects"] += [int(m.sum()) for m in masks]
    if total is None:
        total = np.zeros((img.height, img.width), np.uint8)
    info["_objects"] = kept_objects
    return cur, Image.fromarray(total), info
