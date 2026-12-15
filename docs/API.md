# img-similarity HTTP API

API version **1**. The same reference is served as a web page at **`/docs`** on a running
server, for example <http://127.0.0.1:8000/docs>.

The API cuts a grid image into objects, groups the objects that look alike, and selects
objects from text requests in English or Vietnamese.

- [Overview](#overview)
- [Quick start: find objects in one call](#quick-start-find-objects-in-one-call)
- [Step by step: analyze, then query](#step-by-step-analyze-then-query)
- [Endpoints](#endpoints): [health](#get-apihealth) · [find](#post-apifind) · [analyze](#post-apianalyze) ·
  [query](#post-apiquery) · [classify](#post-apiclassify) · [delete](#delete-apiimageimage_id)
- [Objects, numbers and positions](#objects-numbers-and-positions)
- [Text requests](#text-requests)
- [Errors](#errors)
- [JavaScript client](#javascript-client)
- [Integration notes](#integration-notes)

## Overview

| | |
|---|---|
| Base URL | `http://127.0.0.1:8000` locally. A Docker container serves `http://<host>:8000`. |
| Format | JSON responses. `find` and `analyze` take `multipart/form-data`; the other POSTs take JSON. |
| Authentication | None. Don't expose the port to the internet without a gateway in front (see [Integration notes](#integration-notes)). |
| Languages | Requests and labels in English or Vietnamese, with or without accents. |
| State | The server keeps the last **16** analysed images **in memory**, keyed by `image_id`. They are lost on restart. |

| Method | Path | Purpose | Typical time |
|---|---|---|---|
| `GET` | `/api/health` | Readiness, model, device | instant |
| `POST` | `/api/find` | Image + text request in, positions of the matching objects out | as `analyze`; ~20 ms when the same image is sent again |
| `POST` | `/api/analyze` | Upload an image: cut, embed, group (optionally run one request) | 2.5 s on a GPU; 5–60 s on a CPU |
| `POST` | `/api/query` | Select objects by a text request | ~15 ms |
| `POST` | `/api/classify` | Sort all objects into labels | ~15 ms per label |
| `DELETE` | `/api/image/{image_id}` | Forget an analysed image | instant |

## Quick start: find objects in one call

Give `POST /api/find` an image and a request in plain words, in English or Vietnamese. It returns the pixel positions of the objects that match. One call does everything: nothing to set up first, no `image_id` to keep.

```bash
# image + request in, positions out
curl -s http://127.0.0.1:8000/api/find \
  -F file=@sample7.png \
  -F "query=tất cả viên thuốc"

# another request for the same image: send the file again (fast, the server remembers it)
curl -s http://127.0.0.1:8000/api/find -F file=@sample7.png -F "query=plant"
```

```js
// Node.js 18+, save as find.mjs, then: node find.mjs sample7.png "tất cả viên thuốc"
import { openAsBlob } from "node:fs";

const [path, query] = process.argv.slice(2);
const form = new FormData();
form.append("file", await openAsBlob(path), "image.png");
form.append("query", query);

const res = await fetch("http://127.0.0.1:8000/api/find", { method: "POST", body: form });
const found = await res.json();
if (!res.ok) throw new Error(found.error);

if (found.count === 0) {
  console.log("nothing matched; closest:", found.closest.map((o) => o.number));
}
for (const o of found.objects) {
  console.log(`#${o.number}`, "box", o.box, "center", o.center);   // #3 box [503, 53, 145, 141] …
}
```

A complete web page for your users, which draws the boxes on their image:

```html
<!-- The user picks an image, types a request, and sees boxes around the matches. -->
<form id="finder">
  <input type="file" name="file" accept="image/*" required>
  <input type="text" name="query" placeholder="tất cả viên thuốc" required>
  <button>Find</button>
</form>
<p id="message"></p>
<canvas id="view" style="max-width:100%"></canvas>

<script type="module">
  const API = "http://127.0.0.1:8000";   // page on another origin? set IMGSIM_CORS_ORIGINS
  const form = document.getElementById("finder");
  const message = document.getElementById("message");

  form.onsubmit = async (e) => {
    e.preventDefault();
    const data = new FormData(form);     // the fields are already named "file" and "query"
    message.textContent = "Searching…";
    try {
      const res = await fetch(`${API}/api/find`, { method: "POST", body: data });
      const found = await res.json();
      if (!res.ok) throw new Error(found.error);

      // draw at the image's own size, so boxes need no scaling; CSS shrinks the canvas
      const bitmap = await createImageBitmap(data.get("file"));
      const canvas = document.getElementById("view");
      [canvas.width, canvas.height] = found.size;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      ctx.strokeStyle = "red";
      ctx.lineWidth = 4;
      for (const o of found.objects) ctx.strokeRect(...o.box);

      message.textContent = found.count
        ? `Found ${found.count}: #${found.objects.map((o) => o.number).join(", #")}`
        : "Nothing matched. Try other words.";
    } catch (err) {
      message.textContent = `Error: ${err.message}`;
    }
  };
</script>
```

**Which value to use:**

| You want to | Use, from each entry in `objects` |
|---|---|
| Tell the user how many match, and which | `answer.total` and `answer.numbers` (top level of the response) |
| Show where each object is | `box`: `[x, y, width, height]` |
| Select or click a whole grid cell | The middle of `tile_box`: `x + width / 2`, `y + height / 2` |
| Click or mark the object itself | `center` |
| Tell the user which one | `number` (`"3"`) or `position` (`"row 1, col 3"`) |

**Good to know:**

- **Pixels:** coordinates refer to the uploaded image, with `[0, 0]` at the top left. If you show the image at another size, multiply them by `shown width / size[0]`.
- **Clicking:** prefer the middle of `tile_box` when any point in the cell will do. If a faint decoy sits next to an object, `box` can include both, and `center` then falls slightly off the object.
- **Nothing found:** `count` is `0` and the status is still `200`. `closest` may hold up to 3 candidates to suggest; don't treat them as matches.
- **Errors:** `400` with `no file uploaded`, `empty query` or `could not decode image`, and `413` above 20 MB. The message is in `error`.
- **Timeout:** allow a few minutes if the server runs on a slow CPU. Only the first request for an image is slow.
- **What users can type:** objects, colours, "or", "except" and point counts, such as `green capsules` or `ngôi sao 4 cánh`. See [Text requests](#text-requests).

All fields are listed under [`POST /api/find`](#post-apifind).

**When to use the other endpoints:**

| You need | Call |
|---|---|
| Positions of the objects that match a request | `find` |
| All objects, groups of similar objects, or cut-out images | `analyze` |
| Every object sorted into your labels | `analyze`, then `classify` |
| More requests without uploading the image again | `analyze` or `find` once, then `query` with its `image_id` |

## Step by step: analyze, then query

Use this flow when you also need groups, labels or all objects. For positions only, the
[quick start](#quick-start-find-objects-in-one-call) is simpler.

1. `POST /api/analyze` with the image, once per image. Keep the returned `image_id`.
2. `POST /api/query` or `POST /api/classify` with that `image_id`, as often as needed. These only
   compare text against the stored results, so they're fast.
3. Optionally `DELETE /api/image/{image_id}` when done.

If step 2 returns **404**, the server has forgotten the image (restart, or more than 16 newer
images). Analyse it again. The `image_id` is derived from the file's bytes, so you get the same
id back.

```bash
# 1. analyse (images=false: skip base64 PNGs in the response)
curl -s -F file=@sample7.png -F images=false http://127.0.0.1:8000/api/analyze > analysis.json
ID=$(python3 -c "import json; print(json.load(open('analysis.json'))['image_id'])")

# 2. ask questions
curl -s -H 'Content-Type: application/json' \
     -d "{\"image_id\": \"$ID\", \"text\": \"tất cả viên thuốc\"}" \
     http://127.0.0.1:8000/api/query
```

```js
const BASE = "http://127.0.0.1:8000";

// 1. analyse: `file` is a File/Blob (from <input type="file">, or fs.openAsBlob in Node)
const form = new FormData();
form.append("file", file, "sample7.png");
form.append("images", "false");
const analysis = await (await fetch(`${BASE}/api/analyze`, { method: "POST", body: form })).json();

// 2. ask questions
const res = await fetch(`${BASE}/api/query`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ image_id: analysis.image_id, text: "tất cả viên thuốc" }),
});
const result = await res.json();
console.log(result.match_numbers);   // ["3"]
```

---

## Endpoints

### `GET /api/health`

Returns `200` when the server is ready. The server only accepts connections after the model has
loaded, so a refused connection means it's still starting (this can take up to a minute).

```bash
curl -s http://127.0.0.1:8000/api/health
```

```js
const health = await (await fetch(`${BASE}/api/health`)).json();
```

```json
{
  "status": "ready",
  "api_version": "1",
  "model": "openai/clip-vit-large-patch14",
  "device": "mps",
  "dtype": "float16",
  "vietnamese_translation": true,
  "cached_images": 0,
  "limits": {
    "max_upload_bytes": 20971520,
    "max_query_chars": 300,
    "max_labels_chars": 2000,
    "cached_images_max": 16
  }
}
```

| Field | Meaning |
|---|---|
| `device` | `cuda` (NVIDIA GPU), `mps` (Apple GPU) or `cpu` |
| `dtype` | Model precision: `float16` on GPUs, `float32` on the CPU |
| `vietnamese_translation` | `false` if the translation model is missing. Vietnamese then uses the built-in glossary only. |
| `limits` | Longer queries and labels are cut to these lengths. Larger uploads get `413`. |

### `POST /api/find`

Upload an image and a text request together; get back where the matching objects are. This is `analyze` and `query` in one call, with only the positions in the response.

**Request:** `multipart/form-data`

| Field | Required | Default | Description |
|---|---|---|---|
| `file` | yes |  | The image: PNG, JPEG, WebP, BMP… up to 20 MB |
| `query` | yes |  | What to find, in English or Vietnamese. Max 300 characters. |
| `lang` | no | `auto` | `auto`, `en` or `vi` |

```bash
curl -s http://127.0.0.1:8000/api/find \
  -F file=@sample7.png \
  -F "query=tất cả viên thuốc"
```

```js
const form = new FormData();
form.append("file", file, file.name ?? "image.png");
form.append("query", "tất cả viên thuốc");

const res = await fetch("http://127.0.0.1:8000/api/find", { method: "POST", body: form });
if (!res.ok) throw new Error((await res.json()).error);
const found = await res.json();
for (const o of found.objects) {
  const [x, y, width, height] = o.box;      // pixels in the uploaded image
  console.log(`#${o.number} (${o.position})`, { x, y, width, height }, "center", o.center);
}
```

**Response `200`** (real output):

```json
{
  "answer": {"total": 1, "numbers": ["3"]},
  "image_id": "ce9b9f37a3b59d3a",
  "query": "tất cả viên thuốc",
  "parsed": {"include": ["pill ← tất cả viên thuốc"], "exclude": [], "lang": "vi"},
  "size": [702, 704],
  "grid": [3, 3],
  "count": 1,
  "objects": [
    {
      "name": "obj_0_2_0",
      "number": "3",
      "position": "row 1, col 3",
      "tile": [0, 2],
      "box": [503, 53, 145, 141],
      "center": [575, 123],
      "tile_box": [472, 0, 230, 234]
    }
  ],
  "closest": []
}
```

| Field | Meaning |
|---|---|
| `answer` | The short answer: `total` is how many objects match, `numbers` are their position numbers. With no match: `{"total": 0, "numbers": []}` |
| `objects[]` | **The positions:** one entry per matching object, in reading order |
| `objects[].box` | Bounding box `[x, y, width, height]` in the uploaded image's pixels, from the top-left corner |
| `objects[].center` | Middle of `box`, `[x, y]`. To click a grid cell, the middle of `tile_box` is safer (see the [quick start](#quick-start-find-objects-in-one-call)) |
| `objects[].tile_box` | Box of the whole grid tile the object is in, same format as `box` |
| `objects[].number` | Position number: `"3"` = tile 3, `"5b"` = a second object in tile 5 |
| `objects[].position` | The tile as text, 1-based. `tile` is the same as `[row, col]`, 0-based. |
| `count` | Same as `answer.total`. `0` is a normal `200` answer: nothing fits the request. |
| `closest` | Only when nothing matched: up to 3 likely candidates in the same format, for a "did you mean" hint. They are **not** matches. |
| `size / grid` | Image `[width, height]` in pixels / tiles found as `[rows, columns]` |
| `parsed` | How the request was understood |
| `image_id` | Works in `query`, `classify` and `DELETE` |

The first request for an image takes as long as `analyze`. Sending the same file again with another `query` takes about 20 ms, as long as the image is among the last 16 the server has seen. There is no `image_id` to keep and no 404 to handle.

### `POST /api/analyze`

Upload an image. The server finds the grid tiles, cuts out every object, embeds each object
with CLIP and groups similar objects. It can also run one text request in the same call.

**Request:** `multipart/form-data`

| Field | Required | Default | Description |
|---|---|---|---|
| `file` | yes | | The image: PNG, JPEG, WebP, BMP… up to 20 MB |
| `query` | no | | A text request to run right away. The result comes back as `query_result`. |
| `lang` | no | `auto` | `auto`, `en` or `vi`. A hint for the query; see [Text requests](#text-requests). |
| `threshold` | no | `0.91` | Similarity (0–1) needed for two objects to share a group. Higher means stricter. |
| `images` | no | `true` | `false` leaves out the base64 PNGs (`debug`, `objects[].image`). Use it in programs: the response drops from about 1.5 MB to a few KB. |

```bash
curl -s http://127.0.0.1:8000/api/analyze \
  -F file=@sample7.png \
  -F images=false \
  -F "query=tất cả viên thuốc"
```

```js
const form = new FormData();
form.append("file", file, file.name ?? "image.png");
form.append("images", "false");
form.append("query", "tất cả viên thuốc");      // optional
const res = await fetch(`${BASE}/api/analyze`, { method: "POST", body: form });
if (!res.ok) throw new Error((await res.json()).error);
const analysis = await res.json();
```

Don't set a `Content-Type` header yourself with `FormData`. `fetch` adds it, together with the
multipart boundary.

**Response `200`** (shortened; real output from `sample7.png`):

```json
{
  "image_id": "ce9b9f37a3b59d3a",
  "size": [702, 704],
  "grid": [3, 3],
  "threshold": 0.91,
  "tiles": [
    {"number": 1, "row": 0, "col": 0, "box": [0, 0, 239, 234]},
    {"number": 2, "row": 0, "col": 1, "box": [239, 0, 233, 234]}
  ],
  "objects": [
    {"name": "obj_0_0_0", "number": "1", "tile": [0, 0], "box": [4, 41, 179, 137], "position": "row 1, col 1"},
    {"name": "obj_0_1_0", "number": "2", "tile": [0, 1], "box": [285, 17, 145, 212], "position": "row 1, col 2"},
    {"name": "obj_0_2_0", "number": "3", "tile": [0, 2], "box": [503, 53, 145, 141], "position": "row 1, col 3"}
  ],
  "similarity": [[1.0, 0.7833, 0.6929], [0.7833, 1.0, 0.7148], [0.6929, 0.7148, 1.0]],
  "groups": [["obj_1_1_0", "obj_1_1_1"], ["obj_0_0_0"], ["obj_0_1_0"]],
  "timing_ms": {"segment": 276, "embed": 3145},
  "query_result": { "...": "same as the /api/query response" }
}
```

| Field | Meaning |
|---|---|
| `image_id` | Use it in `query`, `classify` and `DELETE`. It's the first 16 hex digits of the file's SHA-1, so the same file always gets the same id. |
| `size` | Image `[width, height]` in pixels |
| `grid` | `[rows, columns]` of tiles found |
| `tiles[]` | Each tile: `number` (1..N in reading order), `row` and `col` (0-based), `box` |
| `objects[]` | Each object found; see [Objects, numbers and positions](#objects-numbers-and-positions) |
| `objects[].image` | Only with `images=true`: the cut-out as a PNG data URI (`data:image/png;base64,…`) on transparency |
| `debug` | Only with `images=true`: the image with tiles, numbers and boxes drawn, as a PNG data URI |
| `similarity` | N×N matrix of cosine similarities, in the same order as `objects` (1.0 = identical) |
| `groups` | Lists of object `name`s that look alike at `threshold`. Every object is in exactly one group; the largest groups come first. |
| `timing_ms` | Time spent cutting (`segment`) and running CLIP (`embed`) |
| `query_result` | Only when `query` was given: the same shape as the [`/api/query`](#post-apiquery) response |

### `POST /api/query`

Select objects with a text request. Only the text is run through the model, so it's fast.

**Request:** JSON

| Field | Required | Default | Description |
|---|---|---|---|
| `image_id` | yes | | From `/api/analyze` |
| `text` | yes | | The request, e.g. `"green capsules"`, `"everything except stars"`, `"chọn tất cả ô có màn hình"`. Max 300 characters. |
| `lang` | no | `auto` | `auto`, `en` or `vi` |

```bash
curl -s http://127.0.0.1:8000/api/query \
  -H 'Content-Type: application/json' \
  -d '{"image_id": "ce9b9f37a3b59d3a", "text": "tất cả viên thuốc", "lang": "auto"}'
```

```js
const res = await fetch(`${BASE}/api/query`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ image_id: imageId, text: "tất cả viên thuốc", lang: "auto" }),
});
const result = await res.json();
```

**Response `200`** (real output; `scores` and `terms` shortened):

```json
{
  "query": "tất cả viên thuốc",
  "parsed": {"include": ["pill ← tất cả viên thuốc"], "exclude": [], "lang": "vi"},
  "matches": ["obj_0_2_0"],
  "match_numbers": ["3"],
  "scores": {"obj_0_0_0": 0.022, "obj_0_2_0": 1.0, "obj_1_2_0": 0.53, "obj_2_2_0": 0.927},
  "excluded": [],
  "closest": [],
  "terms": [
    {
      "kind": "include",
      "term": {"noun": "pill", "colours": [], "source": "tất cả viên thuốc", "points": null},
      "label": "pill",
      "matched": ["obj_0_2_0"],
      "noun_prob": [0.022, 0.145, 1.0],
      "colour_score": [1.0, 1.0, 1.0]
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `matches` | **The answer:** names of the selected objects |
| `match_numbers` | The same objects as position numbers (`"3"`, `"5b"`), in the same order |
| `parsed` | How the request was understood. Translated terms show their source: `"pill ← viên thuốc"`. `lang` is the language used. Useful to show to users. |
| `excluded` | Objects that matched an include term but were removed by an exclude term ("… except …") |
| `closest` | Only when nothing matched: up to 3 likely candidates, for a "did you mean" hint |
| `scores` | Per object: how strongly it fits the request (0–1). **Diagnostic only.** Selection also uses colour, point counts, a comparison against other object names, and group agreement. A high score here doesn't mean selected (above, `obj_2_2_0` scores 0.927 but isn't a pill). Always use `matches`. |
| `terms[]` | Per parsed term: its parts (`noun`, `colours`, `points` for "4-pointed" stars, the Vietnamese `source`), which objects it matched, and per-object `noun_prob` and `colour_score` in `objects` order (`colour_score` ≥ 1.0 means the colour is present) |

An empty `matches` is a normal `200` answer: nothing fits the request.

### `POST /api/classify`

Sort every object into one of your labels. An object gets a label only if a search for that
label would select it. If several labels would, the best-fitting one wins. Objects that fit no
label are reported as unclassified.

**Request:** JSON

| Field | Required | Default | Description |
|---|---|---|---|
| `image_id` | yes | | From `/api/analyze` |
| `labels` | yes | | Labels separated by commas, `;` or new lines. Max 2000 characters, at most 30 labels. A label is a plain name (`pill`), or `name: request` to give it its own request, like `round things: ball or ring`, or `thuốc xanh: viên thuốc màu xanh lá`. |
| `lang` | no | `auto` | `auto`, `en` or `vi` |

```bash
curl -s http://127.0.0.1:8000/api/classify \
  -H 'Content-Type: application/json' \
  -d '{"image_id": "ce9b9f37a3b59d3a", "labels": "pill, plant\nround things: ball or ring"}'
```

```js
const res = await fetch(`${BASE}/api/classify`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ image_id: imageId, labels: "pill, plant\nround things: ball or ring" }),
});
const classes = await res.json();
```

**Response `200`** (real output; `assign`, `confidence` and `scores` shortened):

```json
{
  "labels": ["pill", "plant", "round things"],
  "parsed": {
    "pill": {"include": ["pill"], "exclude": [], "lang": "en"},
    "plant": {"include": ["plant"], "exclude": [], "lang": "en"},
    "round things": {"include": ["ball", "ring"], "exclude": [], "lang": "en"}
  },
  "classes": {"pill": ["obj_0_2_0"], "plant": ["obj_1_0_0", "obj_2_1_0"], "round things": ["obj_0_1_0", "obj_1_2_0"]},
  "class_numbers": {"pill": ["3"], "plant": ["4", "8"], "round things": ["2", "5b", "5c", "6"]},
  "unclassified": ["obj_0_0_0", "obj_1_1_0", "obj_2_0_0", "obj_2_2_0"],
  "unclassified_numbers": ["1", "5", "7", "9"],
  "assign": {"obj_0_0_0": null, "obj_0_2_0": "pill", "obj_1_0_0": "plant"},
  "confidence": {"obj_0_0_0": 0.0, "obj_0_2_0": 1.0, "obj_1_0_0": 0.94},
  "scores": {"pill": {"obj_0_2_0": 1.0}, "plant": {"obj_1_0_0": 0.94}}
}
```

| Field | Meaning |
|---|---|
| `labels` | Label names in order, after parsing and removing duplicates |
| `classes` / `class_numbers` | Label → objects (names / position numbers). Every label is present, possibly with an empty list. |
| `unclassified` / `unclassified_numbers` | Objects that no label selected |
| `assign` | Object name → label, or `null` |
| `confidence` | Object name → 0–1 confidence of its label (0 when unclassified) |
| `parsed` | How each label's request was understood |
| `scores` | Label → object → fit score (diagnostic, like `/api/query` `scores`) |

### `DELETE /api/image/{image_id}`

Drop the server's stored data for an image. It's safe to call twice.

```bash
curl -s -X DELETE http://127.0.0.1:8000/api/image/ce9b9f37a3b59d3a
```

```js
await fetch(`${BASE}/api/image/${imageId}`, { method: "DELETE" });
```

```json
{"removed": true}
```

`removed` is `false` when the server didn't have it, either because it was already deleted or
had expired.

---

## Objects, numbers and positions

Each object in `objects[]`:

| Field | Example | Meaning |
|---|---|---|
| `name` | `"obj_1_1_0"` | Stable id inside this analysis: `obj_<row>_<col>_<k>` (0-based tile row and column; `k` = 0 for the tile's main object, 1, 2… for extra objects, largest first) |
| `number` | `"5"`, `"5b"` | Human-friendly number. Tiles are numbered 1..N in reading order (left to right, top to bottom). The main object takes the tile number; extra objects get a letter (`5b`, `5c`). The same numbers are drawn on the `debug` image. |
| `tile` | `[1, 1]` | `[row, col]` of its tile, 0-based |
| `position` | `"row 2, col 2"` | The same as text, 1-based, in English |
| `box` | `[457, 406, 110, 254]` | Bounding box in the original image's pixels: `[x, y, width, height]` from the top-left corner |

Object lists in every response (`matches`, `groups`, `classes`, …) use `name`. The `*_numbers`
fields give the same objects as `number`. Look up details with
`analysis.objects.find(o => o.name === name)`.

## Text requests

The same rules apply to `query`, to `classify` label requests and to the `analyze` `query` field.

| Form | English | Vietnamese |
|---|---|---|
| Object | `pill`, `the plant`, `select all the stars` | `viên thuốc`, `cái cây`, `chọn tất cả ngôi sao` |
| Colour | `green capsules`, `black star` | `viên thuốc màu xanh lá`, `ngôi sao màu đen` |
| Several colours | `green and white capsule` (both) · `red or blue pill` (either) | `xanh lá và trắng` · `đỏ hoặc xanh` |
| Alternatives | `the star or the plant`, `pill, star` | `ngôi sao hoặc cái cây` |
| Exclusion | `everything except stars`, `pills but not blue` | `tất cả trừ ngôi sao`, `không phải` |
| Point count | `four-pointed star`, `star with 4 points` | `ngôi sao 4 cánh`, `ngôi sao năm cánh` |
| Colour only | `blue`, `everything green` | `màu tím` |

- **Colours** are measured from the object's pixels: red, orange, yellow, green, cyan, blue,
  purple, pink, white, black, gray (and Vietnamese "xanh", which means green or blue).
- **Point counts** are counted on the object's outline, because the model can't count.
- **`lang`**: Vietnamese with accents is always detected. Unaccented Vietnamese (`man hinh`,
  `vien thuoc`) is detected when it contains a known phrase; `lang: "vi"` forces it.
  `parsed.lang` shows what was used.
- Recognition uses CLIP and isn't perfect. Show `parsed` to users so they can rephrase, and
  use `closest` as a hint when nothing matched.

## Errors

Errors return a JSON body `{"error": "<message>"}` with a 4xx status:

| Status | `error` | When | What to do |
|---|---|---|---|
| `400` | `no file uploaded` | `find` or `analyze` without a `file` field | Send the image as `file` |
| `400` | `could not decode image` | The file isn't a readable image | Check the file |
| `400` | `threshold must be a number` | Bad `threshold` | Send e.g. `0.91` |
| `400` | `expected a JSON object` | Body isn't a JSON object | Send `{"image_id": …, …}` with `Content-Type: application/json` |
| `400` | `empty query` / `no labels given` | Missing `text` (`query` in `find`) / `labels` | Send some text |
| `404` | `unknown or expired image_id; analyze the image again` | The server no longer has the image | Call `/api/analyze` again with the same file |
| `405` | (plain text) `Method Not Allowed` | Wrong HTTP method | Check the table above |
| `413` | `file too large (max 20 MB)` | Upload over 20 MB | Resize or compress the image |

A refused connection means the server isn't running, or is still loading the model.

## JavaScript client

`examples/imgsim-client.mjs` is a small, dependency-free client that works in browsers and
Node.js 18+. It throws `ImgSimError`, which carries `.status`, for any non-2xx answer.
`queryOrAnalyze()` re-analyses automatically on `404`.

```js
import { ImgSimClient, ImgSimError } from "./imgsim-client.mjs";

const api = new ImgSimClient("http://127.0.0.1:8000");

// Browser: file from <input type="file">.  Node: const file = await fs.openAsBlob("sample7.png")
const found = await api.find(file, "tất cả viên thuốc");      // one call: positions
console.log(found.objects.map((o) => o.box));

const analysis = await api.analyze(file, { images: false });  // step by step
const pills = await api.query(analysis.image_id, "tất cả viên thuốc");
const classes = await api.classify(analysis.image_id, "pill, plant\nround things: ball or ring");
await api.forget(analysis.image_id);
```

Try it from the project folder: `node examples/imgsim-client.mjs sample7.png "tất cả viên thuốc"`.

## Integration notes

- **Positions for one request:** use `find`. The notes on `image_id` and `404` below don't apply to it.
- **Analyse once, query many times.** `analyze` is the expensive call; `query` and `classify`
  reuse its results. Keep the `image_id` alongside your own record of the image.
- **Handle `404` by re-analysing.** The cache is in memory, holds 16 images and is cleared on
  restart. Keep the original file, or re-fetch it, to recover.
- **Set long timeouts for `find` and `analyze`:** up to a few minutes on slow CPUs. Use about 30 s for the
  rest. `GET /api/health` shows whether a GPU is used (`device`).
- **Requests run concurrently,** but they share one model. Several `find` or `analyze` calls at once take
  proportionally longer; queue them on your side if latency matters.
- **Browser JavaScript on another website** (a different origin) is blocked by CORS unless
  the server allows it. Start the server with
  `IMGSIM_CORS_ORIGINS=https://your-app.example.com` (comma-separated, or `*` for any origin).
  For Docker: `docker run -e IMGSIM_CORS_ORIGINS=https://your-app.example.com …`.
  Server-side callers (Node, Python, curl) don't need this.
- **No authentication.** The server listens on `127.0.0.1` by default; the Docker image
  listens on all interfaces. To expose it beyond a trusted network, put it behind a reverse
  proxy or API gateway that handles TLS and authentication.
- **Coordinates** (`box`, `center`, `tile_box`) are in the uploaded image's pixels. If you display a resized image,
  scale the boxes by the same factor.
- **The response shape** is versioned by `api_version` in `/api/health`. Fields may be added in
  later versions; existing fields keep their meaning.
