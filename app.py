"""Web UI for the pipeline.

Run:  .venv/bin/python app.py          then open http://127.0.0.1:8000
  GET  /             upload page (static/index.html)
  POST /api/analyze  multipart: file=<image>, threshold=<float, optional>, query=<text, optional>
                     -> pipeline JSON + image_id (+ query_result when query is given)
  POST /api/query    JSON {"image_id": ..., "text": ...} -> text-match result (CLIP text only, fast)
  DELETE /api/image/{image_id}  forget a cached image (the UI's "Remove image")
  POST /api/classify JSON {"image_id": ..., "labels": "pill, star\nnature: plant or tree"}
                     -> each object assigned to at most one label (see query.TextMatcher.classify)
  Results also give position numbers (tile 1..N in reading order; "5b" = 2nd object in tile 5):
  match_numbers in /api/query, class_numbers / unclassified_numbers in /api/classify.
  query / classify / analyze also take lang = "auto" | "en" | "vi" (the UI language, used as a
  hint: Vietnamese with diacritics is always detected; the hint catches unaccented Vietnamese).
"""
import asyncio
import hashlib
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached locally; skip network checks

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

import pipeline
from query import TextMatcher
from similarity import DEFAULT_THRESHOLD, Embedder

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024
MAX_QUERY_CHARS = 300
MAX_LABELS_CHARS = 2000
CACHE_SIZE = 16
state: dict = {}
features: "OrderedDict[str, dict]" = OrderedDict()  # image_id -> embeddings/profiles/names


@asynccontextmanager
async def lifespan(_app):
    print("loading CLIP…")
    embedder = await run_in_threadpool(Embedder)
    state["embedder"] = embedder
    state["matcher"] = await run_in_threadpool(TextMatcher, embedder)
    # Vietnamese translation model: load in the background so startup isn't blocked
    asyncio.get_running_loop().run_in_executor(None, state["matcher"].translator.load)
    print("ready")
    yield


def remember(image_id: str, feats: dict) -> None:
    features[image_id] = feats
    features.move_to_end(image_id)
    while len(features) > CACHE_SIZE:
        features.popitem(last=False)


def lang_of(value) -> str:
    return value if value in ("auto", "en", "vi") else "auto"


def run_query(image_id: str, text: str, lang: str = "auto") -> dict:
    f = features[image_id]
    r = state["matcher"].match(text, f["embeddings"], f["profiles"], f["names"], lang=lang)
    r["match_numbers"] = [f["numbers"][n] for n in r["matches"]]
    return r


def run_classify(image_id: str, labels: str, lang: str = "auto") -> dict:
    f = features[image_id]
    r = state["matcher"].classify(labels, f["embeddings"], f["profiles"], f["names"], lang=lang)
    r["class_numbers"] = {lab: [f["numbers"][n] for n in names] for lab, names in r["classes"].items()}
    r["unclassified_numbers"] = [f["numbers"][n] for n in r["unclassified"]]
    return r


async def json_body(request: Request) -> tuple[dict | None, JSONResponse | None]:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return None, JSONResponse({"error": "expected a JSON object"}, status_code=400)
    if str(body.get("image_id", "")) not in features:
        return None, JSONResponse({"error": "unknown or expired image_id; analyze the image again"},
                                  status_code=404)
    return body, None


async def index(_request: Request):
    return FileResponse(STATIC / "index.html")


async def analyze(request: Request):
    form = await request.form()
    upload = form.get("file")
    if upload is None or isinstance(upload, str):
        return JSONResponse({"error": "no file uploaded"}, status_code=400)
    data = await upload.read()
    if len(data) > MAX_BYTES:
        return JSONResponse({"error": "file too large (max 20 MB)"}, status_code=413)
    try:
        threshold = float(form.get("threshold") or DEFAULT_THRESHOLD)
    except ValueError:
        return JSONResponse({"error": "threshold must be a number"}, status_code=400)
    text = str(form.get("query") or "").strip()[:MAX_QUERY_CHARS]
    try:
        result, _, feats = await run_in_threadpool(pipeline.run, data, state["embedder"], threshold)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    image_id = hashlib.sha1(data).hexdigest()[:16]
    remember(image_id, feats)
    result["image_id"] = image_id
    if text:
        result["query_result"] = await run_in_threadpool(
            run_query, image_id, text, lang_of(form.get("lang")))
    return JSONResponse(result)


async def query(request: Request):
    body, err = await json_body(request)
    if err:
        return err
    text = str(body.get("text", "")).strip()[:MAX_QUERY_CHARS]
    if not text:
        return JSONResponse({"error": "empty query"}, status_code=400)
    return JSONResponse(await run_in_threadpool(
        run_query, str(body["image_id"]), text, lang_of(body.get("lang"))))


async def forget(request: Request):
    removed = features.pop(request.path_params["image_id"], None) is not None
    return JSONResponse({"removed": removed})


async def classify(request: Request):
    body, err = await json_body(request)
    if err:
        return err
    labels = str(body.get("labels", "")).strip()[:MAX_LABELS_CHARS]
    if not labels:
        return JSONResponse({"error": "no labels given"}, status_code=400)
    return JSONResponse(await run_in_threadpool(
        run_classify, str(body["image_id"]), labels, lang_of(body.get("lang"))))


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/analyze", analyze, methods=["POST"]),
        Route("/api/query", query, methods=["POST"]),
        Route("/api/classify", classify, methods=["POST"]),
        Route("/api/image/{image_id}", forget, methods=["DELETE"]),
    ],
    lifespan=lifespan,
)

if __name__ == "__main__":
    # HOST=0.0.0.0 to accept connections from other machines (set in the Docker image)
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
