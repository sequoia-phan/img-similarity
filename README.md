# img-similarity

Cut a grid image (for example a 3×3 sheet of icons or stickers) into its separate objects,
group the objects that look alike, and select objects from a text request in English or
Vietnamese, such as "green capsules", "everything except stars" or "chọn tất cả ô có màn hình".

Everything runs locally: OpenCV for cutting, CLIP for recognising objects, and a small
translation model for Vietnamese. No data leaves the machine once the models are downloaded.

## What it does

1. **Cut**: finds the grid tiles (bordered or borderless) and cuts out every object in each tile.
   Tiles are numbered 1..N in reading order. The main object in a tile gets the tile's number
   (`5`), and extra objects get a letter (`5b`, `5c`).
2. **Group**: embeds each object with CLIP and groups objects that look alike
   (average-linkage clustering; adjustable threshold).
3. **Find**: matches a text request against the objects.
   - Nouns are recognised by CLIP.
   - Colours ("green", "xanh lá") are measured from the object's pixels.
   - Point counts ("four-pointed star", "ngôi sao 4 cánh") are counted on the object's outline.
   - Supported forms: alternatives ("star or plant"), exclusions ("except", "trừ", "không phải")
     and colour lists ("green and white capsule").
4. **Classify**: sorts the objects into labels you define, for example
   `pill, star, nature: plant or tree`. Objects that match no label are listed as unclassified.

## Run with Docker

The image contains the app and all models, so it runs offline on any machine with Docker
(Linux, macOS or Windows; amd64 or arm64). No Python setup is needed.

```bash
docker build -t img-similarity .                 # takes a few minutes, downloads about 2 GB
docker run --rm -p 8000:8000 img-similarity      # then open http://localhost:8000
```

- **Memory:** give Docker at least 4 GB. The default model alone takes about 1.7 GB.
  On Docker Desktop, change this under Settings → Resources.
- **Speed:** inside the container the model runs on the CPU. Docker can't use the Apple GPU,
  so analysing an image takes several seconds. Text requests stay fast.
- **Faster, smaller variant:** this uses CLIP ViT-B/32, which is less accurate
  (see [Settings](#settings)):

  ```bash
  docker build --build-arg CLIP_MODEL=openai/clip-vit-base-patch32 -t img-similarity:fast .
  ```
- **Other port:** `docker run --rm -p 9000:8000 img-similarity` serves on port 9000.
- **Tests inside the container:** `docker run --rm img-similarity python eval_queries.py`
- **Another machine:** share the image without a registry:

  ```bash
  docker save img-similarity | gzip > img-similarity.tar.gz    # copy this file over
  docker load < img-similarity.tar.gz                           # on the other machine
  ```

  An image built on a Mac with Apple Silicon is arm64. For a typical amd64 server, build with
  `docker buildx build --platform linux/amd64 -t img-similarity --load .`

## Requirements

- Python 3.15 (tested with 3.15.2; recent 3.x versions should also work)
- About 3 GB of disk space for the Python packages and models
- Optional: an Apple Silicon GPU (used automatically through `mps`) or an NVIDIA GPU (CUDA)

## Setup

```bash
# 1. Create a virtual environment and install the packages
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. Download the models once (about 2 GB). The app runs offline afterwards.
.venv/bin/python -c "
from transformers import CLIPModel, CLIPProcessor, MarianMTModel, MarianTokenizer
CLIPModel.from_pretrained('openai/clip-vit-large-patch14')
CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-vi-en')
MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-vi-en')
"
```

The models are stored in the Hugging Face cache (`~/.cache/huggingface`). The translation model
is optional: without it, Vietnamese requests use the built-in glossary of about 150 words only.

## Run the web app

```bash
.venv/bin/python app.py
```

Then open <http://127.0.0.1:8000>. Loading the models takes a few seconds. To use another port,
run `PORT=8080 .venv/bin/python app.py`.

### Using the page

1. **Add an image**: drop it on the box, click the box to choose a file, or paste it with ⌘V / Ctrl+V.
2. Click **Analyze**. The page shows:
   - the detection image, with numbered tiles and a box around each object;
   - the similarity groups;
   - the similarity matrix.
3. **Find objects**: type a request in the search box, or click an example. Matching objects
   are outlined in yellow and listed by number and position (row, column).
4. **Classify**: type labels in the labels box, separated by commas, `;` or new lines.
   A label can have its own request: `nature: plant or tree`.
5. **Group threshold**: the slider changes how alike objects must be to share a group.
   It regroups instantly, without re-analysing.
6. **EN / VI**: the switch at the top changes the page language. Requests in either language
   work in both modes. Vietnamese is recognised with or without accents.
7. **Remove image** (Xóa ảnh): clears the image and all results.

Hovering over an object anywhere on the page outlines it in blue on the detection image.

Example requests:

| English | Vietnamese |
|---|---|
| `select all the pills` | `tất cả viên thuốc` |
| `green capsules` | `viên thuốc màu xanh lá` |
| `the star or the plant` | `ngôi sao hoặc cái cây` |
| `everything except stars` | `tất cả trừ ngôi sao` |
| `four-pointed star` | `chọn tất cả các ô có ngôi sao 4 cánh` |
| `screen` | `chọn tất cả ô có màn hình` |

## Command-line tools

```bash
# Cut an image into tiles and objects (writes PNG cut-outs and debug.png)
.venv/bin/python segment.py sample1.png out/segments

# Full pipeline: cut + embed + group (writes objects/, debug.png, groups.png, groups.json, similarity.json)
.venv/bin/python pipeline.py sample1.png out/sample1 [threshold]

# Group objects already cut into a folder
.venv/bin/python similarity.py out/sample1/objects [threshold]

# Text requests, or classification into labels
.venv/bin/python query.py sample4.png "black star" "ngôi sao 4 cánh"
.venv/bin/python query.py sample1.png --labels "pill, star, nature: plant or tree"
```

## HTTP API

The page uses these endpoints, and other programs can call them too.

| Method and path | Input | Returns |
|---|---|---|
| `POST /api/analyze` | multipart: `file`, optional `threshold`, `query`, `lang` | objects, groups, similarity, `image_id` (and `query_result` when `query` is given) |
| `POST /api/query` | JSON `{"image_id", "text", "lang"}` | matching objects, with `match_numbers` |
| `POST /api/classify` | JSON `{"image_id", "labels", "lang"}` | label per object, with `class_numbers` and `unclassified_numbers` |
| `DELETE /api/image/{image_id}` | | `{"removed": true\|false}` |

`lang` is `auto`, `en` or `vi`. The server keeps the 16 most recent images in memory. After a
restart, analyse the image again to get a new `image_id`. Uploads are limited to 20 MB.

```bash
curl -F file=@sample1.png -F "query=green capsules" http://127.0.0.1:8000/api/analyze
```

## Settings

| Environment variable | Default | Purpose |
|---|---|---|
| `IMGSIM_MODEL` | `openai/clip-vit-large-patch14` | CLIP model. `openai/clip-vit-base-patch32` is about 6× faster but less accurate (download it first). |
| `IMGSIM_DEVICE` | auto (`mps`, `cuda`, else `cpu`) | Where the model runs |
| `PORT` | `8000` | Web server port |
| `HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Address the server listens on |
| `HF_HUB_OFFLINE` | `1` (set by `app.py`) | Set to `0` to let the app download missing models |

With the default model, analysing an image takes about 2.5 s on an Apple GPU. After that, each
text request takes about 15 ms.

## Tests

`eval_queries.py` runs 79 text requests against `sample1`, `sample4` … `sample7`. Each request
lists the objects it must select, and the extras it may select. It reports precision and recall
per image, and prints each failing case:

```bash
.venv/bin/python eval_queries.py      # add -v to list every case
```

Run it after changing any threshold in `query.py` or the segmentation in `segment.py`.
Currently 71 of 79 cases pass. The failures are recorded limits of the CLIP model, for example
"molecule" on sample1 and "ball" on sample7.

## Project layout

| File | Role |
|---|---|
| `app.py` | Web server (Starlette + uvicorn) and HTTP API |
| `Dockerfile` | Container image with the app and models |
| `static/index.html` | The web page (HTML, CSS and JS, English and Vietnamese) |
| `pipeline.py` | Cut → embed → group, used by the app and the CLI |
| `segment.py` | Grid detection and object cut-outs (OpenCV) |
| `similarity.py` | CLIP embeddings and similarity grouping |
| `query.py` | Request parsing and matching: colour, point count, rival names, classification |
| `lang_vi.py` | Vietnamese parsing, glossary and translation |
| `eval_queries.py` | Regression test set for text requests |
| `sample*.png` | Sample images used by the tests |

## Known limitations

- **Touching objects are cut as one.** For example, a star overlapping a faint heart becomes a
  single object.
- **Very faint line drawings can split into several pieces**, such as the DNA drawing in sample7.
- **CLIP is unreliable on some words and styles.** Examples are "molecule", "badge" and shiny balls
  that it reads as pills or badges. The test set lists the known cases.
