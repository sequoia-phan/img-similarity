#!/usr/bin/env bash
# Run img-similarity natively on macOS with the Apple GPU (Metal / MPS).
# Docker cannot use Apple GPUs, so this is the fast way to run it on a Mac.
#
#   ./run-mac.sh              # first run: sets up .venv and downloads models (~2 GB), then starts
#   PORT=8080 ./run-mac.sh    # other port
#   ./run-mac.sh --setup      # only set up, don't start
#
# Settings (environment variables) are the same as for app.py: IMGSIM_MODEL, IMGSIM_DTYPE,
# HOST, PORT. See README.md.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "This script is for macOS. On Linux/Windows use Docker (see README.md)." >&2
    exit 1
fi
if [[ "$(uname -m)" != "arm64" ]]; then
    echo "Note: no Apple Silicon GPU on this Mac (Intel); the app will run on the CPU." >&2
fi

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    for candidate in python3.15 python3; do
        if command -v "$candidate" >/dev/null; then PYTHON="$candidate"; break; fi
    done
fi
if [[ -z "$PYTHON" ]]; then
    echo "Python 3 not found. Install it, e.g. 'brew install python@3.15'." >&2
    exit 1
fi

# 1. virtual environment + packages (only when missing or requirements.txt changed)
if [[ ! -x .venv/bin/python ]]; then
    echo "Creating .venv with $("$PYTHON" --version)…"
    "$PYTHON" -m venv .venv
fi
STAMP=.venv/.requirements.sha
WANT="$(shasum requirements.txt | cut -d' ' -f1)"
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$WANT" ]]; then
    echo "Installing packages…"
    .venv/bin/python -m pip install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
    echo "$WANT" > "$STAMP"
fi

# 2. models (downloaded once into the Hugging Face cache; the app itself runs offline)
CLIP_MODEL="${IMGSIM_MODEL:-openai/clip-vit-large-patch14}"
HF_HUB_OFFLINE=1 .venv/bin/python - "$CLIP_MODEL" 2>/dev/null <<'EOF' || {
import sys
from transformers import CLIPModel, CLIPProcessor, MarianMTModel, MarianTokenizer
CLIPModel.from_pretrained(sys.argv[1]); CLIPProcessor.from_pretrained(sys.argv[1])
MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-vi-en"); MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-vi-en")
EOF
    echo "Downloading models (about 2 GB, once)…"
    HF_HUB_OFFLINE=0 .venv/bin/python - "$CLIP_MODEL" <<'EOF'
import sys
from transformers import CLIPModel, CLIPProcessor, MarianMTModel, MarianTokenizer
CLIPModel.from_pretrained(sys.argv[1]); CLIPProcessor.from_pretrained(sys.argv[1])
MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-vi-en"); MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-vi-en")
EOF
}

if [[ "${1:-}" == "--setup" ]]; then
    echo "Setup done. Start with ./run-mac.sh"
    exit 0
fi

# 3. start on the Apple GPU (the app picks mps automatically; float16 by default)
export IMGSIM_MODEL="$CLIP_MODEL"
echo "Starting on http://${HOST:-127.0.0.1}:${PORT:-8000} …"
exec .venv/bin/python app.py
