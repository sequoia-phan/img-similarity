"""Group segmented objects (from segment.py) into similarity groups with CLIP embeddings.

Library:  Embedder().embed(images) -> embeddings;  average_linkage(sim, threshold) -> groups
CLI:      python similarity.py [objects_dir] [threshold]
  objects_dir  default out/objects
  threshold    cosine similarity needed to merge two groups (average linkage), default 0.91
Outputs: prints the groups, writes <objects_dir>/../groups.png and groups.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# Any CLIP checkpoint; override with the IMGSIM_MODEL environment variable.
# ViT-L/14 is the default: on eval_queries.py it scores 43/50 vs 38/50 for ViT-B/32, and B/32
# confuses faint grainy drawings with "pixel heart" (sample5). Cost: ~1.7 GB, ~2.5 s per image
# on Apple GPU (mps) vs ~0.4 s for B/32. Use IMGSIM_MODEL=openai/clip-vit-base-patch32 for speed.
MODEL_ID = os.environ.get("IMGSIM_MODEL", "openai/clip-vit-large-patch14")


def pick_device() -> str:
    """IMGSIM_DEVICE if set, else NVIDIA GPU (cuda) / Apple GPU (mps) when available, else CPU."""
    if os.environ.get("IMGSIM_DEVICE"):
        return os.environ["IMGSIM_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_dtype(device: str) -> torch.dtype:
    """IMGSIM_DTYPE if set (float32 | float16 | bfloat16), else half precision on GPUs
    (about 2x faster, half the memory; same results on eval_queries.py) and float32 on CPU."""
    name = os.environ.get("IMGSIM_DTYPE", "auto")
    if name != "auto":
        return DTYPES[name]
    return torch.float16 if device in ("cuda", "mps") else torch.float32


BATCH = 64  # images per forward pass (all rotations of all objects go in as one stream)


DEFAULT_THRESHOLD = 0.91


def on_white(rgba: Image.Image) -> Image.Image:
    """Composite a transparent cut-out onto white, padded to a square (CLIP centre-crops)."""
    rgba = rgba.convert("RGBA")
    side = int(max(rgba.size) * 1.15)
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
    canvas.alpha_composite(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
    return canvas.convert("RGB")


class Embedder:
    """Loads CLIP once; embed() is reusable across requests."""

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None,
                 dtype: torch.dtype | None = None):
        self.device = device or pick_device()
        self.dtype = dtype or pick_dtype(self.device)
        self.model = CLIPModel.from_pretrained(model_id).eval().to(self.device, self.dtype)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model_id = model_id
        self.dim = self.model.config.projection_dim

    def describe(self) -> str:
        name = torch.cuda.get_device_name() if self.device == "cuda" else \
            ("Apple GPU" if self.device == "mps" else "CPU")
        return f"{self.model_id} on {self.device} ({name}), {str(self.dtype).replace('torch.', '')}"

    @torch.no_grad()
    def embed(self, images: list[Image.Image], rotations=(0, 90, 180, 270)) -> np.ndarray:
        """L2-normalised CLIP embeddings, averaged over rotations for rotation robustness.
        All rotations of all images run as one batched stream (fewer, larger GPU passes)."""
        if not images:
            return np.zeros((0, self.dim), np.float32)
        batch = [im.rotate(a, expand=True, fillcolor=(255, 255, 255)) for a in rotations for im in images]
        feats = []
        for i in range(0, len(batch), BATCH):
            inputs = self.processor(images=batch[i:i + BATCH], return_tensors="pt")
            pixels = inputs["pixel_values"].to(self.device, self.dtype)
            out = self.model.get_image_features(pixel_values=pixels)  # v5: BaseModelOutputWithPooling
            feats.append(torch.nn.functional.normalize(out.pooler_output.float(), dim=-1))
        f = torch.cat(feats).view(len(rotations), len(images), -1).mean(0)
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()

    @torch.no_grad()
    def embed_text(self, phrases: list[str], templates: tuple[str, ...] = (
            "a drawing of a {}.", "an icon of a {}.", "a cartoon {}.", "a photo of a {}.")) -> np.ndarray:
        """L2-normalised CLIP text embeddings, one per phrase, averaged over prompt templates."""
        texts = [t.format(p) for p in phrases for t in templates]
        inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.get_text_features(**inputs).pooler_output.float()
        f = torch.nn.functional.normalize(out, dim=-1).view(len(phrases), len(templates), -1).mean(1)
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()


def average_linkage(sim: np.ndarray, threshold: float) -> list[list[int]]:
    """Agglomerative clustering: merge the two most similar clusters while avg sim >= threshold."""
    clusters = [[i] for i in range(len(sim))]
    while len(clusters) > 1:
        best, pair = -1.0, None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                s = sim[np.ix_(clusters[a], clusters[b])].mean()
                if s > best:
                    best, pair = s, (a, b)
        if best < threshold:
            break
        a, b = pair
        clusters[a] += clusters.pop(b)
    return sorted(clusters, key=len, reverse=True)


def contact_sheet(images: list[Image.Image], groups: list[list[int]], names: list[str], path: Path):
    from PIL import ImageDraw
    cell, label_h = 140, 18
    cols = max(len(g) for g in groups)
    sheet = Image.new("RGB", (cols * cell + 90, len(groups) * (cell + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, g in enumerate(groups):
        y = r * (cell + label_h)
        draw.text((8, y + cell // 2), f"group {r}", fill="black")
        for c, i in enumerate(g):
            im = images[i].copy()
            im.thumbnail((cell - 10, cell - 10))
            x = 90 + c * cell
            sheet.paste(im, (x + 5, y + 5))
            draw.text((x + 5, y + cell), names[i], fill="gray")
        draw.line((0, y + cell + label_h - 1, sheet.width, y + cell + label_h - 1), fill="#ccc")
    sheet.save(path)


def main(objects_dir: str = "out/objects", threshold: str = str(DEFAULT_THRESHOLD)) -> None:
    paths = sorted(Path(objects_dir).glob("*.png"))
    if not paths:
        sys.exit(f"no objects in {objects_dir}; run segment.py first")
    names = [p.stem for p in paths]
    images = [on_white(Image.open(p)) for p in paths]

    emb = Embedder().embed(images)
    sim = emb @ emb.T

    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print("similarity matrix:")
    print(" " * 12 + " ".join(f"{n[4:]:>6}" for n in names))
    for n, row in zip(names, sim):
        print(f"{n:>12} " + " ".join(f"{v:6.2f}" for v in row))

    groups = average_linkage(sim, float(threshold))
    print(f"\n{len(groups)} groups (threshold {threshold}):")
    for k, g in enumerate(groups):
        print(f"  group {k}: {[names[i] for i in g]}")

    out = Path(objects_dir).parent
    contact_sheet(images, groups, names, out / "groups.png")
    (out / "groups.json").write_text(json.dumps(
        {f"group_{k}": [names[i] for i in g] for k, g in enumerate(groups)}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
