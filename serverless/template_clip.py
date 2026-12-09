"""A small image-text model (CLIP ViT-B/32, about 350 MB, runs in milliseconds) that says whether a cropped item looks like a brand LOGO
or like plain TEXT. This is exactly what it was trained for, and it is far better at it than a small chat model.

  logo_probs(img, boxes) -> [p_logo per box] (0..1), or None when it cannot run (the caller keeps its other judgement)
Switch off with USE_CLIP=0; change the model with CLIP_ID.
"""
import os

CLIP_ID = os.environ.get("CLIP_ID", "openai/clip-vit-base-patch32")
_m = {}
LAST_ERROR = [""]
LOGO = ["a brand logo", "a company logo with a symbol", "a logo of a brand name in a custom designed lettering", "an emblem or badge"]
TEXT = ["a line of plain text", "a paragraph of small text", "a headline in an ordinary font", "a short caption", "a price or a discount label", "a button with a word on it"]


def enabled():
    return os.environ.get("USE_CLIP", "1") != "0"


def _load():
    if "model" not in _m:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        # This torch version refuses pickled weights (pytorch_model.bin), so only safetensors files are loaded. The openai repo keeps its
        # safetensors file on a side branch (refs/pr/15); the laion copy has it on main.
        tries = [(CLIP_ID, "refs/pr/15"), (CLIP_ID, None), ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", None)]
        last = None
        for mid, rev in tries:
            try:
                kw = {"revision": rev} if rev else {}
                _m["model"] = CLIPModel.from_pretrained(mid, use_safetensors=True, **kw).to(dev).eval()
                try:
                    _m["proc"] = CLIPProcessor.from_pretrained(mid)
                except Exception:
                    _m["proc"] = CLIPProcessor.from_pretrained(mid, **kw)
                _m["dev"] = dev
                print("[clip] loaded", mid, rev or "main", flush=True)
                break
            except Exception as e:
                last = e
                _m.pop("model", None)
                print("[clip] could not load", mid, rev, repr(e)[:200], flush=True)
        if "model" not in _m:
            raise last
    return _m


def logo_probs(img, boxes):
    if not enabled() or not boxes:
        return None
    try:
        import torch
        m = _load()
        W, H = img.size
        crops = []
        for x0, y0, x1, y1 in boxes:
            px, py = 0.12 * (x1 - x0), 0.12 * (y1 - y0)
            crops.append(img.crop((int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(W, x1 + px)), int(min(H, y1 + py)))).convert("RGB"))
        try:      # the classifier trained on real logos and rendered headlines decides when it is present; CLIP's zero-shot guess is the fallback
            import template_logoclf as LC
            pc = LC.probs(crops)
            if pc is not None:
                for b_, p_ in zip(boxes, pc):
                    print("[logoclf] box", [int(v) for v in b_], "logo=%.2f" % p_, flush=True)
                return pc
        except Exception as e_:
            print("[logoclf] skipped:", repr(e_)[:160], flush=True)
        inp = m["proc"](text=LOGO + TEXT, images=crops, return_tensors="pt", padding=True).to(m["dev"])
        with torch.no_grad():
            p = m["model"](**inp).logits_per_image.softmax(dim=1).cpu().numpy()
        return [float(r[:len(LOGO)].sum()) for r in p]
    except Exception as e:
        LAST_ERROR[0] = repr(e)[:300]
        print("[clip] failed:", LAST_ERROR[0], flush=True)
        return None


def image_sims(img, boxes_a, boxes_b):
    """Cosine similarity of the CLIP picture embeddings of crops: [[sim(a_i, b_j)]], or None when it cannot run. The same brand mark
    printed twice (on a card and in a corner) looks alike; another brand's mark does not."""
    if not enabled() or not boxes_a or not boxes_b:
        return None
    try:
        import torch
        m = _load()
        W, H = img.size
        def crop(b):
            x0, y0, x1, y1 = b
            return img.crop((int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1)))).convert("RGB")
        ims = [crop(b) for b in list(boxes_a) + list(boxes_b)]
        inp = m["proc"](images=ims, return_tensors="pt").to(m["dev"])
        with torch.no_grad():
            e = m["model"].get_image_features(**inp)
            e = e / e.norm(dim=-1, keepdim=True)
        e = e.cpu().numpy()
        ea, eb = e[:len(boxes_a)], e[len(boxes_a):]
        return (ea @ eb.T).tolist()
    except Exception as ex:
        LAST_ERROR[0] = repr(ex)[:300]
        print("[clip] image_sims failed:", LAST_ERROR[0], flush=True)
        return None
