# RunPod GitHub build: use the default Dockerfile path
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-heb tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY serverless/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# The ad editor (Qwen-Image-Edit-2511) needs diffusers >= 0.36; it lives in its own folder so the video worker keeps diffusers 0.35.1.
RUN pip install --no-cache-dir --no-deps simple-lama-inpainting && pip install --no-cache-dir fire
COPY generate_wan.py generate_image.py add_logo.py ./
COPY logoblend ./logoblend
COPY serverless/handler.py serverless/template_analyze.py serverless/template_models.py serverless/template_vlm.py serverless/template_clip.py serverless/inpaint.py serverless/template_logoclf.py serverless/train_logoclf.py ./
# The logo-vs-text classifier is trained once, here, on real logos and rendered headlines (about 3,600 small crops). It never fails the build:
# without logo_clf.json the worker keeps CLIP's zero-shot guess.
COPY serverless/logo_data ./logo_data
RUN HF_HOME=/tmp/hf CUDA_VISIBLE_DEVICES= python train_logoclf.py logo_data || echo "logo classifier not trained"
RUN rm -rf logo_data /tmp/hf
# Weights are NOT in the image (tens of GB). Mount a network volume with the model, or the first job downloads it.
ENV MODEL_DIR=/runpod-volume/models/Wan2.2-TI2V-5B-Diffusers HF_HOME=/runpod-volume/hf
CMD ["python", "-u", "handler.py"]
