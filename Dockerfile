# img-similarity: web app and HTTP API with the models baked in. It runs offline on any machine with Docker.
#
# One image for both cases: it uses an NVIDIA GPU when the container gets one, else the CPU.
#   docker build -t img-similarity .
#   docker run --rm --gpus all -p 8000:8000 img-similarity    # NVIDIA GPU (needs NVIDIA Container Toolkit)
#   docker run --rm -p 8000:8000 img-similarity               # no GPU: falls back to the CPU
# The startup log says which one is used: "ready: ... on cuda (NVIDIA ...), float16" or "on cpu".
#
# Find objects (image + text in, positions out); full API reference at http://localhost:8000/docs:
#   curl -F file=@sample7.png -F "query=pill" http://localhost:8000/api/find
#
# Settings at run time (docker run -e NAME=value):
#   IMGSIM_CORS_ORIGINS  websites whose JavaScript may call the API, e.g. https://app.example.com
#                        (comma-separated, or *). Not needed for server-side callers.
#   IMGSIM_DEVICE        force cuda or cpu (default: cuda when available, else cpu)
#   IMGSIM_DTYPE         float16, bfloat16 or float32 (default: float16 on GPU, float32 on CPU)
#
# Apple GPUs cannot be used from Docker (macOS does not pass the GPU into Docker's Linux VM):
# on a Mac, run natively with ./run-mac.sh instead.
#
# Build arguments:
#   TORCH_INDEX  PyTorch wheel index. Default: CUDA 13.2 (host needs an NVIDIA driver that
#                supports CUDA 13.2). For a smaller CPU-only image (~2 GB less):
#                --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
#   CLIP_MODEL   default openai/clip-vit-large-patch14; openai/clip-vit-base-patch32 is
#                ~6x faster but less accurate.

FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/models

WORKDIR /app

# Python packages. PyTorch comes from TORCH_INDEX; its CUDA wheels bundle the CUDA runtime
# libraries, so the host only needs the NVIDIA driver. OpenCV is the headless build (no GUI/GL
# system libraries), the same version as opencv-python in requirements.txt.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132
COPY requirements.txt .
RUN pip install --index-url "${TORCH_INDEX}" --extra-index-url https://pypi.org/simple \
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

RUN useradd --create-home --uid 10001 app

# Application code, last: after a code change only these small layers are rebuilt, not PyTorch
# or the models. The sample images are for eval_queries.py (see .dockerignore for what is left out).
COPY sample*.png ./
COPY static/ static/
COPY *.py ./

USER app

# IMGSIM_DEVICE is left unset: the app picks cuda when a GPU is visible, else cpu.
# NVIDIA_* tell the NVIDIA container runtime to expose the GPU's compute libraries.
ENV HOST=0.0.0.0 \
    PORT=8000 \
    HF_HUB_OFFLINE=1 \
    IMGSIM_MODEL=${CLIP_MODEL} \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

EXPOSE 8000
# /api/health answers only once the models are loaded. "unhealthy" = not ready or stuck.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=8)"

CMD ["python", "app.py"]
