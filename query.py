"""Match segmented objects against a natural-language request, in English or Vietnamese.

  "select all the pills"            -> every capsule
  "green capsules"                  -> capsules whose pixels are mostly green
  "the star or the plant"           -> union of two terms
  "pills except the blue one"       -> include minus exclude
  "red or blue pill" / "green and white capsule"  -> colour lists are distributed / combined

How it decides:
  * parse_query() — rule-based, instant: splits include/exclude, alternatives, colour words, noun.
            Vietnamese ("viên thuốc xanh lá trừ ngôi sao") is parsed by lang_vi.py and only
            the noun is translated to English (glossary, then opus-mt-vi-en).
  * noun  — CLIP zero-shot: softmax of the noun prompt against generic prompts ("an object",
            "a drawing", …). Raw CLIP cosines are not comparable across queries; this is.
            An object matches if it is strong against the strict generic set, OR it passes the
            lenient set and scores >= REL_ALPHA of the image's best object (the image's own
            objects act as negatives). Similarity groups then share a majority verdict.
            Tuned on eval_queries.py — re-run it after changing these.
  * colour — measured from the object's own pixels (hue histogram). CLIP B/32 is weak at colour.
  * points — "four-pointed star" / "ngôi sao 4 cánh": CLIP only checks "star"; the number of
            points is counted from the object's outline (CLIP cannot count).

Library:  TextMatcher(embedder).match(text, image_embeddings, colour_profiles, names)
CLI:      python query.py sample1.png "green pills"
"""
import re
import sys
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from lang_vi import Translator, detect_lang, fold, nfc, parse_vi
from similarity import DEFAULT_THRESHOLD, average_linkage

# ---------------------------------------------------------------- colours ---
# OpenCV hue is 0–180. Ranges overlap on purpose: teal is both "green" and "cyan".
HUE_COLOURS: dict[str, list[tuple[int, int]]] = {
    "red": [(0, 8), (170, 181)],
    "orange": [(8, 20)],
    "yellow": [(20, 33)],
    "green": [(33, 85)],
    "cyan": [(78, 100)],
    "blue": [(85, 125)],
    "purple": [(118, 155)],  # violet-blue (~120) counts as both, like teal for green/cyan
    "pink": [(150, 172)],
    "green/blue": [(33, 130)],  # Vietnamese "xanh"
}
NEUTRAL_COLOURS = ("white", "black", "gray")
SYNONYMS = {
    "teal": "cyan", "turquoise": "cyan", "aqua": "cyan", "mint": "green", "lime": "green",
    "violet": "purple", "magenta": "pink", "grey": "gray", "dark": "black", "navy": "blue",
}
COLOUR_WORDS = set(HUE_COLOURS) | set(NEUTRAL_COLOURS) | set(SYNONYMS)
HUE_MATCH, NEUTRAL_MATCH, MIN_COLOURED = 0.35, 0.30, 0.05

# {"hue_hist": [180 floats], "coloured": f, "white": f, "black": f, "gray": f,
#  "points": [possible point counts of the outline, see star_points]}
ColourProfile = dict


def _count_points(mask: np.ndarray, depth: float = 0.18) -> int:
    """Points of a star-like shape: deep concave valleys of the outline (convexity defects
    deeper than `depth` x the centre-to-tip radius). Convex shapes, rings, pills and serrated
    badges give 0; a four-pointed star gives 4."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n < 2:
        return 0
    comp = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True)
    if len(c) < 4:
        return 0
    m = cv2.moments(comp)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    radius = np.sqrt(((c[:, 0, 0] - cx) ** 2 + (c[:, 0, 1] - cy) ** 2).max())
    try:
        defects = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
    except cv2.error:
        return 0
    if defects is None:
        return 0
    return int((defects.reshape(-1, 4)[:, 3] / 256.0 > depth * radius).sum())


def star_points(bgra: np.ndarray) -> list[int]:
    """Point counts of the whole cut-out and of its main colour region. The second one handles
    objects merged with a neighbour (a blue star touching a faint heart) or with a coloured
    outline."""
    alpha = bgra[:, :, 3] > 128
    counts = {_count_points(alpha)}
    px = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2LAB)[alpha].astype(np.float32)
    if len(px) > 50:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, lbl, _ = cv2.kmeans(px, 3, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        best_area, best = 0, None
        for j in range(3):
            m = np.zeros(alpha.shape, np.uint8)
            m[alpha] = lbl[:, 0] == j
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
            if n > 1 and st[1:, cv2.CC_STAT_AREA].max() > best_area:
                best_area, best = st[1:, cv2.CC_STAT_AREA].max(), m
        if best is not None and best_area > 0.3 * alpha.sum():
            # fill holes (highlights, text) so only the outline counts
            n, lab, st, _ = cv2.connectedComponentsWithStats(1 - best, 4)
            h, w = best.shape
            for i in range(1, n):
                x, y, ww, hh, _ = st[i]
                if x > 0 and y > 0 and x + ww < w and y + hh < h:
                    best[lab == i] = 1
            counts.add(_count_points(best))
    return sorted(counts)


def colour_profile(bgra: np.ndarray) -> ColourProfile:
    """Pixel statistics of an object cut-out (alpha > 128 is the object)."""
    alpha = bgra[:, :, 3] > 128
    n = max(int(alpha.sum()), 1)
    hsv = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    coloured = alpha & (s > 60) & (v > 60)
    hist = np.bincount(h[coloured], minlength=181)[:181].astype(float)
    hist /= max(hist.sum(), 1)
    return {
        "hue_hist": hist.tolist(),
        "coloured": float(coloured.sum() / n),
        "white": float((alpha & (s < 40) & (v > 180)).sum() / n),
        "black": float((alpha & (v < 60)).sum() / n),
        "gray": float((alpha & (s < 40) & (v >= 60) & (v <= 180)).sum() / n),
        "points": star_points(bgra),
    }


def colour_score(profile: ColourProfile, colour: str) -> float:
    """How much of the object is `colour`, normalised so >= 1.0 means 'yes'."""
    if colour in NEUTRAL_COLOURS:
        return profile[colour] / NEUTRAL_MATCH
    if profile["coloured"] < MIN_COLOURED:
        return 0.0
    hist = profile["hue_hist"]
    frac = sum(sum(hist[a:b]) for a, b in HUE_COLOURS[colour])
    return frac / HUE_MATCH


# ---------------------------------------------------------------- parsing ---
STOPWORDS = set("""
a an the all any every each everything anything something some this that these those there
select choose pick click tap find show give get identify mark highlight return list want need
me i you we please can could would will should just only
image images picture pictures photo photos square squares tile tiles box boxes cell cells
object objects item items thing things one ones stuff kind type
with of in on at for to from which who that is are be being contain contains containing
has have having looks look like shaped shape colored coloured color colour
say says saying said read reads reading labeled labelled written show shows showing
display displays displaying depict depicts depicting
""".split())
EXCLUDE_RE = re.compile(r"\b(?:except(?:\s+for)?|but\s+not|excluding|exclude|without|other\s+than|not)\b")
SPLIT_RE = re.compile(r"\s*(,|/|&|\bor\b|\band\b|\bplus\b)\s*")


@dataclass
class Term:
    noun: str = ""                    # CLIP phrase (English); "" = any object
    colours: list[str] = field(default_factory=list)  # all must hold
    source: str = ""                  # original words when translated (Vietnamese)
    points: int | None = None         # "four-pointed star" -> 4, checked on the outline

    def label(self) -> str:
        if not self.noun:
            return " ".join(["anything"] + self.colours) if self.colours else "anything"
        pts = [f"{self.points}-pointed"] if self.points else []
        return " ".join(self.colours + pts + [self.noun])


NUMBERS_EN = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "twelve": 12}
POINT_WORDS_EN = r"pointed|point|tipped|tip|armed|arm|ray|spike|prong|winged|wing|corner|cornered"
POINTS_EN_RE = re.compile(rf"\b(\d+|{'|'.join(NUMBERS_EN)}) ?(?:{POINT_WORDS_EN})\b")
# folded Vietnamese: "4 cánh", "bốn cánh", "năm đỉnh", "sáu mũi", "tám tia", "có 4 cánh"
NUMBERS_VI = {"hai": 2, "ba": 3, "bon": 4, "tu": 4, "nam": 5, "sau": 6, "bay": 7, "tam": 8,
              "chin": 9, "muoi": 10}
POINTS_VI_RE = re.compile(rf"(?:\bco )?\b(\d+|{'|'.join(NUMBERS_VI)}) (?:canh|dinh|mui|tia|goc)\b")


def _number(w: str) -> int | None:
    return int(w) if w.isdigit() else NUMBERS_EN.get(w, NUMBERS_VI.get(w))


def extract_points(t: "Term") -> "Term":
    """Move a point count out of the noun: "four pointed star" -> noun "star", points 4."""
    m = POINTS_EN_RE.search(t.noun)
    if m:
        n = _number(m.group(1))
        t.points = n if n and n >= 2 else None
        t.noun = " ".join((t.noun[:m.start()] + " " + t.noun[m.end():]).split())
    return t


def _cut_points_vi(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Blank out "(có) 4 cánh" phrases before translation (MT turns them into noise such as
    "with wings"). Returns the text (same length) and [(position, count)]."""
    folded = fold(text.lower())
    cuts = []
    for m in POINTS_VI_RE.finditer(folded):
        n = _number(m.group(1))
        if n and n >= 2:
            cuts.append((m.start(), n))
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    return text, cuts


def _attach_points(text: str, terms: list["Term"], cuts: list[tuple[int, int]]) -> None:
    """Give each cut count to the term whose words end closest before it (else the next one)."""
    folded = fold(text.lower())
    spans = []
    for t in terms:
        i = folded.find(fold(t.source.lower())) if t.source else -1
        if i >= 0:
            spans.append((i, i + len(t.source), t))
    for pos, n in cuts:
        before = [sp for sp in spans if sp[1] <= pos + 1]
        after = [sp for sp in spans if sp[0] >= pos]
        target = max(before, key=lambda sp: sp[1])[2] if before else \
            (min(after, key=lambda sp: sp[0])[2] if after else (terms[0] if terms else None))
        if target is not None and target.noun:
            target.points = n


@dataclass
class Query:
    text: str
    include: list[Term]
    exclude: list[Term]
    lang: str = "en"


def _singular(w: str) -> str:
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _parse_terms(text: str) -> list[Term]:
    parts = SPLIT_RE.split(text)
    chunks, joiners = parts[0::2], parts[1::2]
    terms: list[Term] = []
    for chunk in chunks:
        words = re.findall(r"[a-z0-9]+", chunk)
        colours, rest = [], []
        for w in words:
            if w in COLOUR_WORDS:
                colours.append(SYNONYMS.get(w, w))
            elif w == "light" or w not in STOPWORDS:
                rest.append(_singular(w))
        rest = [w for w in rest if w != "light"]  # "light blue" -> blue
        terms.append(extract_points(Term(noun=" ".join(rest), colours=colours)))

    # "<colour> or <colour> <noun>" -> distribute the noun; "<colour> and <colour> <noun>" -> combine
    out: list[Term] = []
    i = 0
    while i < len(terms):
        t = terms[i]
        nxt = terms[i + 1] if i + 1 < len(terms) else None
        if nxt and t.colours and not t.noun and nxt.colours and nxt.noun:
            if joiners[i] == "and":
                nxt.colours = t.colours + nxt.colours
            else:
                out.append(Term(noun=nxt.noun, colours=t.colours))
            i += 1
            continue
        if t.colours or t.noun:
            out.append(t)
        i += 1
    return out


def parse_query(text: str, lang: str = "auto", translate=None) -> Query:
    """lang is a hint ('auto' | 'en' | 'vi', e.g. the UI language). Text with Vietnamese
    diacritics is always Vietnamese; a 'vi' hint also catches Vietnamese typed without accents."""
    lang = detect_lang(text, hint=lang)
    if lang == "vi":
        cut_text, cuts = _cut_points_vi(nfc(text))
        inc, exc = parse_vi(cut_text, translate or (lambda toks: " ".join(toks)))
        include = [extract_points(Term(noun=n, colours=c, source=s)) for n, c, s in inc]
        exclude = [extract_points(Term(noun=n, colours=c, source=s)) for n, c, s in exc]
        _attach_points(cut_text, include + exclude, cuts)
        return Query(text=text, include=include or [Term()], exclude=exclude, lang="vi")
    low = text.lower().strip()
    m = EXCLUDE_RE.search(low)
    inc_text, exc_text = (low[:m.start()], low[m.end():]) if m else (low, "")
    include = _parse_terms(inc_text)
    exclude = _parse_terms(exc_text)
    if not include:
        include = [Term()]  # "everything except …"
    return Query(text=text, include=include, exclude=exclude)


# ---------------------------------------------------------------- matching ---
# Strict negatives include category-like words ("symbol", "shape", "sticker"): precise, but they
# swallow simple icons (a plain star *is* a symbol). The lenient set leaves those out.
GENERIC = ["object", "thing", "shape", "icon", "drawing", "cartoon illustration", "sticker", "symbol"]
GENERIC_LENIENT = ["object", "thing", "drawing", "cartoon illustration", "picture", "image", "icon"]
NOUN_MATCH = 0.6           # softmax prob vs generic prompts
REL_ALPHA = 0.4            # lenient match must also reach this fraction of the image's best (strict)
# When nothing passes, accept a clear top cluster: the objects above the largest score gap
# (lenient score), if that gap is >= CLUSTER_RATIO, the cluster is <= half the candidates and
# its weakest member >= CLUSTER_FLOOR. E.g. two pixel hearts at 0.18/0.12 vs everything <= 0.02.
CLUSTER_RATIO, CLUSTER_FLOOR = 3.0, 0.1
# Words CLIP knows poorly on their own for these drawings. A noun whose last word is a key is
# also scored as each variant, keeping each object's best probability (tuned on eval_queries.py:
# "screen" alone misses the VOTE tablet; plain "monitor" also fires on a pixel heart).
NOUN_REWRITE = {"monitor": "computer monitor"}
NOUN_VARIANTS = {
    "screen": ["computer monitor"],
    "monitor": ["computer monitor"],
    "display": ["computer monitor"],
}


def noun_variants(noun: str) -> list[str]:
    noun = NOUN_REWRITE.get(noun, noun)
    head = noun.split()[-1] if noun else ""
    return [noun] + [v for v in NOUN_VARIANTS.get(head, []) if v != noun]


# Rival check: "pill vs object" cannot reject a shiny ball or an oval ring that CLIP finds
# pill-like (sample7). So the noun also competes against concrete rival names; a matched object
# must keep >= RIVAL_REL of the best object's share (the image's clearest example), or
# >= RIVAL_ABS outright. Rivals too close in meaning to the noun (cosine of the text
# embeddings >= RIVAL_SYNONYM, e.g. "capsule" for "pill") are left out.
RIVALS = ["pill", "ball", "ring", "star", "heart", "screen", "plant", "lightning bolt",
          "badge", "dna molecule", "circle", "button", "coin", "flower", "tree", "car",
          "house", "cloud", "sun", "moon", "arrow", "key", "phone", "cup", "book", "bottle",
          "fish", "cat", "dog", "bird", "apple", "clock", "gear", "shield", "crown", "diamond",
          "rocket", "sticker"]
RIVAL_REL, RIVAL_ABS, RIVAL_SYNONYM = 0.3, 0.5, 0.85


# Per-model overrides, tuned on eval_queries.py (CLIP models differ in score sharpness).
MODEL_SETTINGS = {
    "openai/clip-vit-base-patch32": {"noun_match": 0.6},
    "openai/clip-vit-large-patch14": {"noun_match": 0.5},
}


def top_cluster(scores: np.ndarray) -> np.ndarray:
    """Indices (into scores) of a clear top cluster, or empty."""
    if len(scores) == 0:
        return np.array([], int)
    order = np.argsort(-scores)
    s = scores[order]
    if len(s) == 1:
        return order if s[0] >= CLUSTER_FLOOR else np.array([], int)
    limit = max(1, len(s) // 2)
    ratios = [s[i] / max(s[i + 1], 1e-6) for i in range(min(limit, len(s) - 1))]
    k = int(np.argmax(ratios))
    if ratios[k] >= CLUSTER_RATIO and s[k] >= CLUSTER_FLOOR:
        return order[:k + 1]
    return np.array([], int)


class TextMatcher:
    def __init__(self, embedder, translator: Translator | None = None):
        self.embedder = embedder
        self.translator = translator or Translator()
        self.generic = embedder.embed_text(GENERIC)
        self.generic_lenient = embedder.embed_text(GENERIC_LENIENT)
        self.rivals = embedder.embed_text(RIVALS)
        cfg = MODEL_SETTINGS.get(getattr(embedder, "model_id", ""), {})
        self.noun_match = cfg.get("noun_match", NOUN_MATCH)
        self.rel_alpha = cfg.get("rel_alpha", REL_ALPHA)
        self._cache: dict[str, np.ndarray] = {}

    def _text(self, phrase: str) -> np.ndarray:
        if phrase not in self._cache:
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[phrase] = self.embedder.embed_text([phrase])[0]
        return self._cache[phrase]

    def noun_prob(self, noun: str, img_emb: np.ndarray, lenient: bool = False) -> np.ndarray:
        """P(noun | object) against generic prompts; 1.0 for an empty noun.
        With synonym variants (noun_variants), each object keeps its best variant."""
        if not noun:
            return np.ones(len(img_emb))
        generic = self.generic_lenient if lenient else self.generic
        best = np.zeros(len(img_emb))
        for v in noun_variants(noun):
            logits = 100 * np.concatenate(
                [(img_emb @ self._text(v))[:, None], img_emb @ generic.T], axis=1)
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            best = np.maximum(best, p[:, 0] / p.sum(1))
        return best

    def rival_prob(self, noun: str, img_emb: np.ndarray) -> np.ndarray:
        """Share of the noun (best variant) in a softmax over the noun + rival names."""
        best = np.zeros(len(img_emb))
        for v in noun_variants(noun):
            t = self._text(v)
            keep = self.rivals @ t < RIVAL_SYNONYM
            logits = 100 * np.concatenate([(img_emb @ t)[:, None], img_emb @ self.rivals[keep].T], 1)
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            best = np.maximum(best, p[:, 0] / p.sum(1))
        return best

    def term_match(self, term: Term, img_emb, profiles, groups=()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (matched bool[n], noun prob[n], min colour score[n]).
        groups: similarity groups (lists of indices) that share a majority noun verdict."""
        n = len(img_emb)
        noun_p = self.noun_prob(term.noun, img_emb)
        col = np.array([min((colour_score(p, c) for c in term.colours), default=1.0) for p in profiles]) \
            if n else np.zeros(0)
        if term.points:  # counted on the outline; a wrong count fails like a wrong colour
            pts_ok = np.array([term.points in p.get("points", ()) for p in profiles], bool)
            col = np.where(pts_ok, col, 0.0) if n else col
        col_ok = col >= 1.0
        if not term.noun:
            return col_ok, noun_p, col
        top = noun_p[col_ok].max() if col_ok.any() else 0.0
        lenient_p = self.noun_prob(term.noun, img_emb, lenient=True)
        nm, alpha = self.noun_match, self.rel_alpha
        noun_ok = (noun_p >= nm) | ((lenient_p >= nm) & (noun_p >= alpha * top))
        if not (noun_ok & col_ok).any():
            # nothing confident: accept a clear top cluster among colour-matching objects
            cand = np.where(col_ok)[0]
            winners = cand[top_cluster(lenient_p[cand])]
            if len(winners):
                noun_ok = noun_ok.copy()
                noun_ok[winners] = True
        if noun_ok.any() and RIVAL_REL > 0:
            rp = self.rival_prob(term.noun, img_emb)
            ref = rp[noun_ok & col_ok].max() if (noun_ok & col_ok).any() else rp[noun_ok].max()
            noun_ok = noun_ok & ((rp >= RIVAL_REL * ref) | (rp >= RIVAL_ABS))
        # near-identical objects share a verdict: if most of a similarity group matches the noun,
        # the rest does too (CLIP scores one rotated copy of a star much lower than its siblings).
        # Colour is still checked per object.
        for g in groups:
            if len(g) > 1 and noun_ok[g].sum() * 2 > len(g):
                noun_ok = noun_ok.copy()
                noun_ok[g] = True
        return noun_ok & col_ok, noun_p, col

    def evaluate(self, q: Query, img_emb: np.ndarray, profiles: list[ColourProfile]) -> dict:
        """Core of match/classify. Returns numpy arrays over objects:
        matched, inc, exc, best_p (prob vs generics of the best include term),
        best_cos (raw CLIP cosine of that term, comparable across labels), per_term."""
        n = len(img_emb)
        inc, exc = np.zeros(n, bool), np.zeros(n, bool)
        best_p, best_cos = np.zeros(n), np.full(n, -1.0)
        per_term = []
        groups = average_linkage(img_emb @ img_emb.T, DEFAULT_THRESHOLD) if n > 1 else []
        for kind, terms in (("include", q.include), ("exclude", q.exclude)):
            for t in terms:
                m, p, c = self.term_match(t, img_emb, profiles, groups)
                if kind == "include":
                    inc |= m
                    best_p = np.maximum(best_p, np.where(c >= 1.0, p, p * 0.5))
                    cos = img_emb @ self._text(t.noun) if t.noun else np.zeros(n)
                    best_cos = np.where(m, np.maximum(best_cos, cos), best_cos)
                else:
                    exc |= m
                per_term.append({"kind": kind, "term": t, "matched": m, "noun_prob": p, "colour_score": c})
        return {"matched": inc & ~exc, "inc": inc, "exc": exc,
                "best_p": best_p, "best_cos": best_cos, "per_term": per_term}

    def match(self, text: str, img_emb: np.ndarray, profiles: list[ColourProfile],
              names: list[str], lang: str = "auto") -> dict:
        q = parse_query(text, lang, self.translator)
        n = len(names)
        ev = self.evaluate(q, img_emb, profiles)
        matched, inc, exc, best_p = ev["matched"], ev["inc"], ev["exc"], ev["best_p"]
        per_term = [{"kind": t["kind"], "term": asdict(t["term"]), "label": t["term"].label(),
                     "matched": [names[i] for i in np.where(t["matched"])[0]],
                     "noun_prob": np.round(t["noun_prob"], 3).tolist(),
                     "colour_score": np.round(t["colour_score"], 2).tolist()} for t in ev["per_term"]]
        closest = [names[i] for i in np.argsort(-best_p)[:3] if best_p[i] > 0.02 and not matched[i]]
        return {
            "query": text,
            "parsed": _parsed(q),
            "matches": [names[i] for i in np.where(matched)[0]],
            "scores": {names[i]: round(float(best_p[i]), 3) for i in range(n)},
            "excluded": [names[i] for i in np.where(inc & exc)[0]],
            "closest": [] if matched.any() else closest,  # hints when nothing was confident
            "terms": per_term,
        }


    def classify(self, labels: list[str] | str, img_emb: np.ndarray, profiles: list[ColourProfile],
                 names: list[str], lang: str = "auto") -> dict:
        """Assign each object to at most one label.

        A label is "name" or "name: query" (the query may use colours / or / except).
        An object gets label L only if searching for L's query would select it; when several
        labels select it, the highest raw CLIP cosine wins (= labels-only softmax argmax).
        Objects no label selects are left unclassified (null).
        """
        specs = parse_labels(labels)
        n, k = len(names), len(specs)
        matched = np.zeros((k, n), bool)
        cos = np.full((k, n), -1.0)
        prob = np.zeros((k, n))
        queries = [parse_query(qtext, lang, self.translator) for _, qtext in specs]
        for j, q in enumerate(queries):
            ev = self.evaluate(q, img_emb, profiles)
            matched[j], cos[j], prob[j] = ev["matched"], ev["best_cos"], ev["best_p"]

        assign: list[str | None] = [None] * n
        conf = np.zeros(n)
        for i in range(n):
            cands = np.where(matched[:, i])[0]
            if len(cands):
                j = cands[np.argmax(cos[cands, i])]
                assign[i] = specs[j][0]
                # share among the competing labels (labels-only softmax), times prob vs generics
                z = np.exp(100 * (cos[cands, i] - cos[cands, i].max()))
                conf[i] = prob[j, i] * z.max() / z.sum()

        label_names = [s[0] for s in specs]
        return {
            "labels": label_names,
            "parsed": {name: _parsed(q) for (name, _), q in zip(specs, queries)},
            "assign": {names[i]: assign[i] for i in range(n)},
            "confidence": {names[i]: round(float(conf[i]), 3) for i in range(n)},
            "classes": {lab: [names[i] for i in range(n) if assign[i] == lab] for lab in label_names},
            "unclassified": [names[i] for i in range(n) if assign[i] is None],
            "scores": {lab: {names[i]: round(float(prob[j, i]), 3) for i in range(n)}
                       for j, lab in enumerate(label_names)},
        }


def _parsed(q: Query) -> dict:
    """Readable interpretation; translated terms show their source: 'green pill ← viên thuốc xanh lá'."""
    def show(t: Term) -> str:
        return f"{t.label()} ← {t.source}" if t.source and t.source != t.label() else t.label()
    return {"include": [show(t) for t in q.include], "exclude": [show(t) for t in q.exclude],
            "lang": q.lang}


def parse_labels(labels: list[str] | str) -> list[tuple[str, str]]:
    """Labels -> [(name, query), ...], deduped, max 30.

    Split on newlines / ';', then on commas. "name: query" takes the rest of its line, so its
    query may use commas: "green pill, blue pill, other: star, plant or sprout".
    """
    if isinstance(labels, str):
        pieces = []
        for line in re.split(r"[\n;]+", labels):
            colon = line.find(":")
            if colon < 0:
                pieces += line.split(",")
                continue
            cut = line.rfind(",", 0, colon)  # the label's name starts after the last comma
            pieces += line[:cut].split(",") if cut >= 0 else []
            pieces.append(line[cut + 1:])
        labels = pieces
    out, seen = [], set()
    for raw in labels:
        raw = raw.strip()
        if not raw:
            continue
        name, _, qtext = raw.partition(":") if ":" in raw else (raw, "", raw)
        name, qtext = name.strip(), (qtext or name).strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append((name, qtext))
    return out[:30]


def label_groups(groups: list[list[str]], assign: dict) -> list[dict]:
    """Majority label per similarity group; 'mixed' when members disagree."""
    out = []
    for g in groups:
        votes: dict = {}
        for name in g:
            votes[assign.get(name)] = votes.get(assign.get(name), 0) + 1
        top = max(votes.items(), key=lambda kv: (kv[1], kv[0] is not None))
        out.append({"members": g, "label": top[0], "agree": top[1] / len(g), "votes": votes})
    return out


def main(src: str, *args: str) -> None:
    import os
    from pathlib import Path

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import pipeline
    from similarity import Embedder

    emb = Embedder()
    result, _, feats = pipeline.run(Path(src).read_bytes(), emb, include_images=False)
    matcher = TextMatcher(emb)
    f = (feats["embeddings"], feats["profiles"], feats["names"])
    num = feats["numbers"]  # name -> position number ("5", "5b")
    pos = {o["name"]: o["position"] for o in result["objects"]}
    where = lambda names: ", ".join(f"#{num[n]} ({pos[n]})" for n in names) or "-"

    if args and args[0] == "--labels":
        r = matcher.classify(" ; ".join(args[1:]), *f)
        for lab in r["labels"]:
            print(f"{lab:>16}: {where(r['classes'][lab])}")
        print(f"{'(unclassified)':>16}: {where(r['unclassified'])}")
        print("similarity groups:")
        for g in label_groups(result["groups"], r["assign"]):
            print(f"  {g['label'] or '(unclassified)':>16}  agree={g['agree']:.0%}  "
                  f"{' '.join('#' + num[n] for n in g['members'])}")
        return

    for text in args or ("pills",):
        r = matcher.match(text, *f)
        print(f"{text!r}\n  parsed: include {r['parsed']['include']} exclude {r['parsed']['exclude']}")
        print(f"  matches: {where(r['matches'])}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python query.py IMAGE "query" ["query" ...]\n'
                 '       python query.py IMAGE --labels "pill, star" ["nature: plant or flower"]')
    main(*sys.argv[1:])
