# img-similarity: web app with the models baked in. It runs offline on any machine with Docker.
#
#   docker build -t img-similarity .
#   docker run --rm -p 8000:8000 img-similarity          # then open http://localhost:8000
#
# Faster, smaller variant (CLIP ViT-B/32 instead of ViT-L/14; less accurate):
#   docker build --build-arg CLIP_MODEL=openai/clip-vit-base-patch32 -t img-similarity:fast .

FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

WORKDIR /app

# Python packages. PyTorch comes from its CPU-only index, because the default Linux wheel
# pulls ~3 GB of CUDA libraries. OpenCV is the headless build, which needs no GUI/GL system
# libraries; it is the same version as opencv-python in requirements.txt.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch==$(sed -n 's/^torch==\([^ ]*\).*/\1/p' requirements.txt)" \
 && grep -v '^opencv-python==' requirements.txt > /tmp/requirements-docker.txt \
 && pip install -r /tmp/requirements-docker.txt \
        "opencv-python-headless==$(sed -n 's/^opencv-python==\([^ ]*\).*/\1/p' requirements.txt)" \
 && rm /tmp/requirements-docker.txt

# Models, downloaded at build time into /models so the container never needs the network.
ARG CLIP_MODEL=openai/clip-vit-large-patch14
ARG MT_MODEL=Helsinki-NLP/opus-mt-vi-en
RUN python -c "\
from transformers import CLIPModel, CLIPProcessor, MarianMTModel, MarianTokenizer; \
CLIPModel.from_pretrained('${CLIP_MODEL}'); CLIPProcessor.from_pretrained('${CLIP_MODEL}'); \
MarianMTModel.from_pretrained('${MT_MODEL}'); MarianTokenizer.from_pretrained('${MT_MODEL}')" \
 && rm -rf /models/xet /root/.cache

# Application code (see .dockerignore for what is left out)
COPY *.py ./
COPY static/ static/
COPY sample*.png ./

RUN useradd --create-home --uid 10001 app
USER app

ENV HOST=0.0.0.0 \
    PORT=8000 \
    HF_HUB_OFFLINE=1 \
    IMGSIM_MODEL=${CLIP_MODEL} \
    IMGSIM_DEVICE=cpu

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/', timeout=4)"

CMD ["python", "app.py"]
