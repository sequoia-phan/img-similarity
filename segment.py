"""Detect the tiles in a grid image, then the objects inside each tile, and cut them out.

Library:  segment(img_bgr) -> Segmentation   (in memory, used by pipeline.py / app.py)
CLI:      python segment.py sample1.png [out_dir]
  out_dir/tiles/tile_<row>_<col>.png        – each grid tile
  out_dir/objects/obj_<row>_<col>_<k>.png   – each object, tight crop, transparent background
  out_dir/debug.png                         – tiles (blue), main objects (red), extras (green),
                                              with position numbers drawn on
Numbering (so results can be located): tiles are 1..N in reading order (left->right,
top->bottom); a tile's main object takes the tile number ("5"), extra objects get a letter ("5b").
Tiles are found two ways (see detect_tiles): bordered tiles (rounded cards with gutters) by their
outlines, and borderless grids (tiles that touch, differing only in background shade) by
evenly spaced straight brightness steps. If no grid is found, the whole image is one tile.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


Box = tuple[int, int, int, int]  # x, y, w, h


@dataclass
class SegObject:
    name: str          # obj_<row>_<col>_<k>
    number: str        # "5" (main object of tile 5) or "5b", "5c" (extra objects)
    tile: tuple[int, int]
    box: Box           # in source-image coordinates
    rgba: np.ndarray   # BGRA crop, alpha = mask


@dataclass
class Segmentation:
    grid: tuple[int, int]                 # rows, cols
    tiles: list[tuple[str, np.ndarray]]   # (name, BGR crop)
    tile_boxes: list[Box] = field(default_factory=list)  # same order; tile number = index + 1
    objects: list[SegObject] = field(default_factory=list)
    debug: np.ndarray | None = None


def detect_tiles(img: np.ndarray) -> tuple[list[Box], tuple[int, int]]:
    """Tile boxes in reading order and (rows, cols).

    The bordered detector gives exact card boxes but can lock onto artwork when tiles have no
    borders (it then covers a small part of the image or finds the wrong layout). The line
    detector finds the layout from straight brightness steps. Bordered wins only when it covers
    the image and agrees with the line layout (or the line detector finds nothing)."""
    h, w = img.shape[:2]
    boxes, grid = detect_bordered_tiles(img)
    coverage = sum(b[2] * b[3] for b in boxes) / (h * w)
    lines = detect_grid_lines(img)
    bordered_ok = coverage >= 0.5 and grid != (1, 1)
    if bordered_ok and (lines is None or lines[1] == grid):
        return boxes, grid
    if lines is not None:
        return lines
    return [(0, 0, w, h)], (1, 1)


# --- borderless grids: evenly spaced straight brightness steps -------------------------------
LINE_BANDS = 12        # a line is split into bands; objects crossing it only spoil a few
LINE_PCT = 60          # robust "typical band" step (percentile of |band median step|)
LINE_MIN = 2.0         # grey levels: weakest acceptable boundary
LINE_VS_INTERIOR = 3.0  # every boundary must beat the tile interiors by this factor
SQUARE_VS_INTERIOR = 2.0  # looser factor for the division that makes tiles square (see below)
MAX_GRID = 8


def _step_scores(gray: np.ndarray, k: int = 3, w: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Robust boundary strength for every vertical line x (use gray.T for horizontal lines):
    per band, median over rows of (mean of w px left of x) - (mean of w px right of x)."""
    g = gray.astype(np.float32)
    H, W = g.shape
    c = np.cumsum(np.pad(g, ((0, 0), (1, 0))), axis=1)
    xs = np.arange(k + w, W - k - w)
    d = (c[:, xs - k] - c[:, xs - k - w]) / w - (c[:, xs + k + w] - c[:, xs + k]) / w
    bands = np.array_split(np.arange(H), LINE_BANDS)
    band_med = np.stack([np.median(d[b], axis=0) for b in bands])     # (bands, len(xs))
    return xs, np.percentile(np.abs(band_med), LINE_PCT, axis=0)


def _division(gray: np.ndarray, n: int, scores=None) -> tuple[list[tuple[float, int]], float]:
    """For n equal columns: the best boundary near each expected position as (score, x), and
    the typical score inside tiles (median over many positions: objects sit at the centres,
    so a few samples there overstate it — sample6)."""
    L = gray.shape[1]
    xs, score = scores if scores is not None else _step_scores(gray)
    at = lambda x: float(score[int(np.clip(round(x) - xs[0], 0, len(xs) - 1))])
    pitch = L / n
    r = int(pitch * 0.08)
    lines = [max((at(k * pitch + o), int(round(k * pitch + o))) for o in range(-r, r + 1))
             for k in range(1, n)]
    interior = float(np.median([at((k + f) * pitch) for k in range(n)
                                for f in np.linspace(0.15, 0.85, 15)]))
    return lines, interior


def _best_division(gray: np.ndarray) -> tuple[int, list[int], float]:
    """Number of equal columns (1 = none) and the boundary positions, for vertical lines."""
    scores = _step_scores(gray)
    best = (1, [], 0.0)
    for n in range(2, MAX_GRID + 1):
        lines, interior = _division(gray, n, scores)
        weakest = min(s for s, _ in lines)
        if weakest >= max(LINE_MIN, LINE_VS_INTERIOR * interior):
            # all boundaries real -> keep the finest such grid (coarser divisors also pass)
            best = (n, [x for _, x in lines], float(np.mean([s for s, _ in lines])))
    return best


def _square_division(gray: np.ndarray, other_pitch: float) -> tuple[int, list[int]] | None:
    """The division whose tiles are square given the other axis' tile size, if its boundaries
    pass a looser test. Tiles in these grids are square; a boundary between two tiles with the
    same background (sample6, column 1) is faint, so the strict test can miss it."""
    n = int(round(gray.shape[1] / other_pitch))
    if not 2 <= n <= MAX_GRID:
        return None
    lines, interior = _division(gray, n)
    if min(s for s, _ in lines) >= max(LINE_MIN, SQUARE_VS_INTERIOR * interior):
        return n, [x for _, x in lines]
    return None


def detect_grid_lines(img: np.ndarray) -> tuple[list[Box], tuple[int, int]] | None:
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    h, w = gray.shape
    n_cols, xs, _ = _best_division(gray)
    n_rows, ys, _ = _best_division(gray.T)
    if n_cols == 1 and n_rows == 1:
        return None
    # tiles far from square: re-check the axis with the wrong count against the other's pitch
    pw, ph = w / n_cols, h / n_rows
    if not 0.75 <= pw / ph <= 1.33:
        if n_cols >= n_rows:
            sq = _square_division(gray.T, pw)
            if sq:
                n_rows, ys = sq
        else:
            sq = _square_division(gray, ph)
            if sq:
                n_cols, xs = sq
    xb, yb = [0] + xs + [w], [0] + ys + [h]
    boxes = [(xb[c], yb[r], xb[c + 1] - xb[c], yb[r + 1] - yb[r])
             for r in range(n_rows) for c in range(n_cols)]
    return boxes, (n_rows, n_cols)


def detect_bordered_tiles(img: np.ndarray) -> tuple[list[Box], tuple[int, int]]:
    """Find the rounded-rectangle tiles via their border edges; returns boxes and (rows, cols)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 10, 40)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        # a tile: noticeably smaller than the whole image, big, and roughly square
        if not (0.15 * w < bw < 0.6 * w and 0.15 * h < bh < 0.6 * h):
            continue
        if not 0.8 < bw / bh < 1.25:
            continue
        boxes.append((x, y, bw, bh))

    # drop near-duplicates (outer/inner contour of the same border): keep the innermost
    boxes.sort(key=lambda b: b[2] * b[3])
    kept: list[tuple[int, int, int, int]] = []
    for b in boxes:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        if any(k[0] <= cx <= k[0] + k[2] and k[1] <= cy <= k[1] + k[3] for k in kept):
            continue
        kept.append(b)

    # sort into reading order (rows, then columns)
    kept.sort(key=lambda b: b[1])
    rows: list[list] = []
    for b in kept:
        if rows and abs(rows[-1][0][1] - b[1]) < b[3] / 2:
            rows[-1].append(b)
        else:
            rows.append([b])
    rows = [sorted(r, key=lambda b: b[0]) for r in rows]
    if not rows:
        return [(0, 0, w, h)], (1, 1)

    # snap to a regular grid: robust to one contour latching onto artwork instead of the border
    n_cols = max(len(r) for r in rows)
    full = [r for r in rows if len(r) == n_cols]
    size_w = int(np.median([b[2] for r in full for b in r]))
    size_h = int(np.median([b[3] for r in full for b in r]))
    col_x = [int(np.median([r[c][0] for r in full])) for c in range(n_cols)]
    row_y = [int(np.median([b[1] for b in r])) for r in rows]
    grid = [(cx, ry, size_w, size_h) for ry in row_y for cx in col_x]
    return grid, (len(rows), n_cols)


def detect_object(tile: np.ndarray, inset: int = 8) -> np.ndarray:
    """Return a foreground mask: pixels that differ from the tile's background colour."""
    h, w = tile.shape[:2]
    inner = np.zeros((h, w), np.uint8)
    inner[inset:h - inset, inset:w - inset] = 255  # ignore the rounded border

    lab = cv2.cvtColor(cv2.GaussianBlur(tile, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = np.median(lab[inner > 0], axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    mask = ((dist > 18) & (inner > 0)).astype(np.uint8) * 255

    # clean up: remove dotted-paper speckle, fill object interiors
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = 0.002 * h * w
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    # fill holes (e.g. white half of a capsule enclosed by its outline)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, 255, cv2.FILLED)
    return out


def split_objects(mask: np.ndarray, group_px: int = 21, pad: int = 4):
    """Split a mask into separate objects, largest first.

    Nearby fragments (e.g. the parts of a line drawing) are grouped by dilating before labelling.
    """
    h, w = mask.shape
    grouped = cv2.dilate(mask, np.ones((group_px, group_px), np.uint8))
    n, labels = cv2.connectedComponents(grouped)
    objs = []
    for i in range(1, n):
        m = np.where(labels == i, mask, 0).astype(np.uint8)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
               min(xs.max() + pad, w), min(ys.max() + pad, h))
        objs.append((m, box))
    objs.sort(key=lambda o: -int(o[0].astype(bool).sum()))
    return objs


def object_number(tile_index: int, k: int) -> str:
    """Tile 5's main object -> "5"; its extra objects -> "5b", "5c", ..."""
    return str(tile_index + 1) + ("" if k == 0 else chr(ord("a") + k))


def position_label(tile: tuple[int, int]) -> str:
    return f"row {tile[0] + 1}, col {tile[1] + 1}"


def _badge(img: np.ndarray, text: str, x: int, y: int, scale: float, bg: tuple) -> None:
    """Filled label with white text, top-left corner at (x, y), kept inside the image."""
    font, th = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(scale * 2))
    (tw, tht), base = cv2.getTextSize(text, font, scale, th)
    pad = max(3, round(scale * 6))
    w, h = tw + 2 * pad, tht + base + 2 * pad
    x = int(min(max(x, 0), img.shape[1] - w))
    y = int(min(max(y, 0), img.shape[0] - h))
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, cv2.FILLED)
    cv2.putText(img, text, (x + pad, y + pad + tht), font, scale, (255, 255, 255), th, cv2.LINE_AA)


def segment(img: np.ndarray) -> Segmentation:
    """Full segmentation of a BGR image: tiles -> objects (largest first per tile)."""
    boxes, (n_rows, n_cols) = detect_tiles(img)
    seg = Segmentation(grid=(n_rows, n_cols), tiles=[], debug=img.copy())
    labels = []  # drawn last so boxes never cover them
    scale = max(0.45, min(img.shape[:2]) / 1100)
    for idx, (x, y, w, h) in enumerate(boxes):
        r, c = divmod(idx, n_cols)
        tile = img[y:y + h, x:x + w]
        seg.tiles.append((f"tile_{r}_{c}", tile))
        seg.tile_boxes.append((int(x), int(y), int(w), int(h)))
        cv2.rectangle(seg.debug, (x, y), (x + w, y + h), (255, 0, 0), 2)
        labels.append((str(idx + 1), x + 4, y + 4, scale * 1.2, (190, 70, 20)))

        mask = detect_object(tile)
        rgba_full = cv2.cvtColor(tile, cv2.COLOR_BGR2BGRA)
        for k, (m, (x0, y0, x1, y1)) in enumerate(split_objects(mask)):
            rgba = rgba_full.copy()
            rgba[:, :, 3] = m
            number = object_number(idx, k)
            seg.objects.append(SegObject(
                name=f"obj_{r}_{c}_{k}", number=number, tile=(r, c),
                box=(int(x + x0), int(y + y0), int(x1 - x0), int(y1 - y0)),
                rgba=rgba[y0:y1, x0:x1]))
            color = (0, 0, 255) if k == 0 else (0, 160, 0)
            cv2.rectangle(seg.debug, (x + x0, y + y0), (x + x1, y + y1), color, 2)
            if k:  # extra objects get their own label; the main one shares the tile number
                labels.append((number, x + x1 + 3, y + y0, scale * 0.8, (0, 130, 0)))
    for text, lx, ly, sc, bg in labels:
        _badge(seg.debug, text, lx, ly, sc, bg)
    return seg


def main(src: str, out_dir: str = "out") -> None:
    img = cv2.imread(src)
    if img is None:
        sys.exit(f"cannot read {src}")
    out = Path(out_dir)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    (out / "objects").mkdir(parents=True, exist_ok=True)

    seg = segment(img)
    print(f"found {len(seg.tiles)} tiles ({seg.grid[0]}x{seg.grid[1]}), {len(seg.objects)} objects")
    for name, tile in seg.tiles:
        cv2.imwrite(str(out / "tiles" / f"{name}.png"), tile)
    for o in seg.objects:
        cv2.imwrite(str(out / "objects" / f"{o.name}.png"), o.rgba)
        print(f"  #{o.number:<4} {position_label(o.tile):<14} {o.name}: box={o.box}")
    cv2.imwrite(str(out / "debug.png"), seg.debug)


if __name__ == "__main__":
    main(*sys.argv[1:])
