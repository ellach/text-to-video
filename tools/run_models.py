"""Send a picture to the worker's "models" task and print the raw results.
Usage:  RUNPOD_API_KEY=... RUNPOD_ENDPOINT_ID=q9dflqoto2606t python tools/run_models.py picture.png [ocr,detect,segment]
        (optional 3rd argument: the DINO prompt, e.g. "a person. a logo. confetti.")"""
import base64, json, os, sys, time, urllib.request

key, ep = os.environ["RUNPOD_API_KEY"], os.environ["RUNPOD_ENDPOINT_ID"]
steps = (sys.argv[2] if len(sys.argv) > 2 else "ocr,detect").split(",")
inp = {"task": "models", "steps": steps, "image_base64": base64.b64encode(open(sys.argv[1], "rb").read()).decode()}
if len(sys.argv) > 3:
    inp["prompt"] = sys.argv[3]

def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))

job = call(f"https://api.runpod.ai/v2/{ep}/run", {"input": inp})
while True:
    r = call(f"https://api.runpod.ai/v2/{ep}/status/{job['id']}")
    if r["status"] in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
        print(json.dumps(r.get("output") or r, indent=1, ensure_ascii=False)[:20000])
        break
    print(r["status"], flush=True)
    time.sleep(5)
