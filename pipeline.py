"""End-to-end pipeline: image -> tiles -> objects -> CLIP embeddings -> similarity groups.

Library:  run(image_bytes, embedder, threshold) -> (JSON-ready dict, Segmentation, Features)
          the dict carries images as PNG data URIs unless include_images=False;
          Features (embeddings + colour profiles) feed query.TextMatcher for text queries
CLI:      python pipeline.py sample1.png [out_dir] [threshold]
          writes segment.py's outputs plus groups.png / groups.json / similarity.json
"""
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from query import colour_profile
from segment import Segmentation, position_label, segment
from similarity import DEFAULT_THRESHOLD, Embedder, average_linkage, contact_sheet, on_white


def decode_image(data: bytes) -> np.ndarray:
    """Bytes of any common format -> BGR array (alpha flattened onto white)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("could not decode image")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:] / 255.0
        return (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    return img


def to_pil(bgr_or_bgra: np.ndarray) -> Image.Image:
    code = cv2.COLOR_BGRA2RGBA if bgr_or_bgra.shape[2] == 4 else cv2.COLOR_BGR2RGB
    return Image.fromarray(cv2.cvtColor(bgr_or_bgra, code))


def data_uri(arr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", arr)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def run(image_bytes: bytes, embedder: Embedder, threshold: float = DEFAULT_THRESHOLD,
        include_images: bool = True) -> tuple[dict, Segmentation, dict]:
    t0 = time.perf_counter()
    img = decode_image(image_bytes)
    seg = segment(img)
    t1 = time.perf_counter()

    names = [o.name for o in seg.objects]
    if seg.objects:
        emb = embedder.embed([on_white(to_pil(o.rgba)) for o in seg.objects])
        sim = emb @ emb.T
        groups = average_linkage(sim, threshold)
    else:
        emb, sim, groups = np.zeros((0, embedder.dim), np.float32), np.zeros((0, 0)), []
    features = {"names": names, "embeddings": emb,
                "numbers": {o.name: o.number for o in seg.objects},
                "profiles": [colour_profile(o.rgba) for o in seg.objects]}
    t2 = time.perf_counter()

    result = {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "grid": list(seg.grid),
        "threshold": threshold,
        "tiles": [{"number": i + 1, "row": i // seg.grid[1], "col": i % seg.grid[1], "box": list(b)}
                  for i, b in enumerate(seg.tile_boxes)],
        # number: where the object is ("5" = tile 5's main object, "5b" = an extra one in tile 5)
        "objects": [{"name": o.name, "number": o.number, "tile": list(o.tile), "box": list(o.box),
                     "position": position_label(o.tile)} for o in seg.objects],
        "similarity": np.round(sim, 4).tolist(),
        "groups": [[names[i] for i in g] for g in groups],
        "timing_ms": {"segment": round((t1 - t0) * 1000), "embed": round((t2 - t1) * 1000)},
    }
    if include_images:
        result["debug"] = data_uri(seg.debug)
        for o, d in zip(seg.objects, result["objects"]):
            d["image"] = data_uri(o.rgba)
    return result, seg, features


def main(src: str, out_dir: str = "out", threshold: str = str(DEFAULT_THRESHOLD)) -> None:
    out = Path(out_dir)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    (out / "objects").mkdir(parents=True, exist_ok=True)

    result, seg, _ = run(Path(src).read_bytes(), Embedder(), float(threshold), include_images=False)

    for name, tile in seg.tiles:
        cv2.imwrite(str(out / "tiles" / f"{name}.png"), tile)
    for o in seg.objects:
        cv2.imwrite(str(out / "objects" / f"{o.name}.png"), o.rgba)
    cv2.imwrite(str(out / "debug.png"), seg.debug)
    names = [o.name for o in seg.objects]
    if seg.objects:
        contact_sheet([on_white(to_pil(o.rgba)) for o in seg.objects],
                      [[names.index(n) for n in g] for g in result["groups"]],
                      names, out / "groups.png")
    (out / "groups.json").write_text(json.dumps(
        {f"group_{k}": g for k, g in enumerate(result["groups"])}, indent=2))
    (out / "similarity.json").write_text(json.dumps(result, indent=2))

    print(f"{len(seg.tiles)} tiles ({seg.grid[0]}x{seg.grid[1]}), {len(seg.objects)} objects, "
          f"{len(result['groups'])} groups  {result['timing_ms']}")
    num = {o.name: o.number for o in seg.objects}
    for k, g in enumerate(result["groups"]):
        print(f"  group {k}: {['#' + num[n] for n in g]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
