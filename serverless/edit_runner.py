"""Runs Qwen-Image-Edit-2511 in its own process, so it can use a newer diffusers (/opt/edit-libs) than the video worker.
Usage: python edit_runner.py job.json   (job.json: images{template,person,product}, steps[{prompt, with[]}], width, height, steps, seed, out)"""
import json
import sys

sys.path.insert(0, "/opt/edit-libs")
import torch
from diffusers import QwenImageEditPlusPipeline
from PIL import Image

MODEL = "Qwen/Qwen-Image-Edit-2511"

job = json.load(open(sys.argv[1]))
pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()          # the 20B model does not need to sit on the GPU all at once
sources = {k: Image.open(p).convert("RGB") for k, p in job["images"].items()}   # template, person, product
current = sources["template"]
for i, step in enumerate(job["steps"]):
    # each step is one small edit: the picture made so far ("prev") plus, if needed, one of the user's photos
    imgs = [current] + [sources[k] for k in step.get("with", [])]
    with torch.inference_mode():
        current = pipe(
            image=imgs, prompt=step["prompt"], negative_prompt=" ", true_cfg_scale=4.0, guidance_scale=1.0,
            num_inference_steps=int(job.get("steps_n", 30)), generator=torch.manual_seed(int(job.get("seed", 0)) + i),
            num_images_per_prompt=1, width=int(job["width"]), height=int(job["height"]),
        ).images[0]
    current.save(job["out"] + f".s{i + 1}.jpg", "JPEG", quality=85)          # kept so the steps can be looked at
    print("step", i + 1, "of", len(job["steps"]), "done", flush=True)
current.save(job["out"], "JPEG", quality=92)
print("done", current.size, flush=True)
