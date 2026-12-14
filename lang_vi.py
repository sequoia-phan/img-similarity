"""Vietnamese support for text queries: language detection, rule-based parsing, vi->en nouns.

CLIP only understands English, so a Vietnamese request is parsed with Vietnamese rules
(exclusion / alternatives / colours / filler words) and only the object noun is translated:
  1. a glossary of common object nouns (exact, or diacritic-free when typed without accents)
  2. otherwise Helsinki-NLP/opus-mt-vi-en, prompted as "một bức ảnh {noun}." for context
The English thresholds then apply unchanged.

parse_vi(text, translate) -> (include, exclude), each a list of (noun_en, colours, source_text)
"""
import re
import unicodedata

MT_MODEL = "Helsinki-NLP/opus-mt-vi-en"


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def fold(s: str) -> str:
    """Strip Vietnamese diacritics, one char -> one char ('đ' -> 'd')."""
    out = []
    for ch in s:
        if ch in "đĐ":
            out.append("d" if ch == "đ" else "D")
        else:
            out.append(unicodedata.normalize("NFD", ch)[0])
    return "".join(out)


def has_diacritics(s: str) -> bool:
    return fold(s) != s


# --------------------------------------------------------------- vocab ---
# Values are English; keys are lowercase accented Vietnamese. Folded keys are derived.
GLOSSARY = {
    # medicine / science
    "viên thuốc": "pill", "thuốc": "pill", "viên nang": "capsule", "con nhộng": "capsule",
    "thuốc con nhộng": "capsule", "viên con nhộng": "capsule", "ống tiêm": "syringe",
    "kim tiêm": "syringe", "băng cá nhân": "bandage", "phân tử": "molecule", "adn": "DNA",
    "dna": "DNA", "nguyên tử": "atom", "kính hiển vi": "microscope", "y tế": "medicine",
    # nature
    "cây": "plant", "cái cây": "plant", "cây non": "seedling", "mầm": "sprout", "mầm cây": "sprout",
    "chồi": "sprout", "chồi non": "sprout", "lá": "leaf", "lá cây": "leaf", "hoa": "flower",
    "bông hoa": "flower", "cây cọ": "palm tree", "cây dừa": "palm tree", "núi": "mountain",
    "ngọn núi": "mountain", "mặt trời": "sun", "mặt trăng": "moon", "mây": "cloud",
    "đám mây": "cloud", "ngôi sao": "star", "sao": "star", "tia chớp": "lightning bolt",
    "tia sét": "lightning bolt", "sét": "lightning bolt", "lửa": "fire", "ngọn lửa": "fire",
    "giọt nước": "water drop", "nước": "water", "thiên nhiên": "nature", "tự nhiên": "nature",
    # tech
    "màn hình": "screen", "máy tính": "computer", "máy tính bảng": "tablet",
    "điện thoại": "phone", "chữ": "text", "con chữ": "text", "bóng đèn": "light bulb",
    "pin": "battery", "nam châm": "magnet", "máy ảnh": "camera", "tên lửa": "rocket",
    "công nghệ": "technology", "khoa học": "science",
    # shapes / symbols
    "hình tròn": "circle", "tròn": "circle", "hình vuông": "square", "vuông": "square",
    "hình tam giác": "triangle", "tam giác": "triangle", "trái tim": "heart",
    "hình trái tim": "heart", "mũi tên": "arrow", "ngôi sao năm cánh": "star",
    "hình ngôi sao": "star", "vương miện": "crown", "kim cương": "diamond", "đồng xu": "coin",
    "lá cờ": "flag", "cờ": "flag", "chìa khóa": "key", "ổ khóa": "lock", "khóa": "lock",
    "nốt nhạc": "music note", "chuông": "bell", "hộp quà": "gift box", "quà": "gift",
    # everyday objects
    "đồng hồ": "clock", "cái ly": "glass", "ly": "glass", "cốc": "cup", "tách": "cup",
    "chai": "bottle", "kéo": "scissors", "cái kéo": "scissors", "quyển sách": "book", "sách": "book", "bút": "pen", "cây bút": "pen", "ghế": "chair",
    "bàn": "table", "quả bóng": "ball", "bóng": "ball", "giày": "shoe", "mũ": "hat",
    "nón": "hat", "ô dù": "umbrella", "cái ô": "umbrella", "bản đồ": "map", "phong bì": "envelope",
    "lá thư": "letter", "nhà": "house", "ngôi nhà": "house", "cầu": "bridge", "cây cầu": "bridge",
    "cầu thang": "stairs", "ống khói": "chimney",
    # vehicles / street (captcha classics)
    "xe hơi": "car", "ô tô": "car", "xe ô tô": "car", "xe": "vehicle", "xe buýt": "bus",
    "xe đạp": "bicycle", "xe máy": "motorcycle", "xe mô tô": "motorcycle", "xe tải": "truck",
    "taxi": "taxi", "xe taxi": "taxi", "máy cày": "tractor", "thuyền": "boat", "tàu": "ship",
    "máy bay": "airplane", "đèn giao thông": "traffic light", "đèn tín hiệu": "traffic light",
    "vạch qua đường": "crosswalk", "vạch kẻ đường": "crosswalk", "trụ cứu hỏa": "fire hydrant",
    "vòi cứu hỏa": "fire hydrant",
    # animals / food
    "con mèo": "cat", "mèo": "cat", "con chó": "dog", "chó": "dog", "con chim": "bird",
    "chim": "bird", "con cá": "fish", "cá": "fish", "con bướm": "butterfly", "bướm": "butterfly",
    "quả táo": "apple", "táo": "apple", "quả chuối": "banana", "chuối": "banana",
    "trái cây": "fruit", "hoa quả": "fruit", "bánh": "cake",
}
COLOURS = {  # -> colour keys understood by query.colour_score
    "xanh lá cây": "green", "xanh lá": "green", "xanh lục": "green", "lục": "green",
    "xanh dương": "blue", "xanh nước biển": "blue", "xanh biển": "blue", "xanh lam": "blue",
    "xanh da trời": "blue", "lam": "blue", "xanh ngọc": "cyan", "xanh lơ": "cyan",
    "xanh": "green/blue",  # Vietnamese "xanh" covers both
    "đỏ": "red", "cam": "orange", "vàng": "yellow", "tím": "purple", "hồng": "pink",
    "trắng": "white", "đen": "black", "xám": "gray", "ghi": "gray",
}
FILLERS = {  # dropped anywhere in a term
    "chọn", "hãy", "tìm", "nhấn", "bấm", "click", "vào", "lấy", "đánh dấu", "giúp", "tôi",
    "cho", "vui lòng", "xin", "tất cả", "toàn bộ", "mọi", "mọi thứ", "các", "những", "mỗi",
    "cái", "chiếc", "là", "đều", "nào", "này", "đó", "ấy", "thôi", "nhé", "màu", "có màu",
    "màu sắc", "nhạt", "đậm", "sáng", "thứ", "đồ vật", "vật", "vật thể", "đối tượng", "mục",
    "một", "hết", "giùm", "dùm", "giúp tôi", "cho tôi", "ra",
    # bare classifiers mean "the one": "viên màu xanh" = "the blue one" (nouns like
    # "viên thuốc", "con mèo" are glossary phrases and are matched before fillers)
    "viên", "con", "quả", "trái", "bông", "ngôi", "tấm", "cục",
}
LEAD_FILLERS = {  # dropped only before the noun starts ("hình có viên thuốc" -> "viên thuốc")
    "hình", "hình ảnh", "ảnh", "bức ảnh", "bức hình", "ô", "ô vuông", "có", "chứa", "có chứa",
    "với", "của", "gồm",
}
EXCLUDE = {"ngoại trừ", "loại trừ", "trừ", "không phải", "không bao gồm", "nhưng không",
           "không có", "không", "bỏ qua"}
JOIN_OR = {"hoặc", "hay", "hoặc là"}
JOIN_AND = {"và", "cùng"}
VI_HINT_WORDS = {"chon", "tat", "ca", "cac", "nhung", "tru", "ngoai", "hoac", "mau", "xanh",
                 "trang", "den", "vien", "thuoc", "ngoi", "sao", "cay", "hinh", "khong",
                 "phai", "va", "tim", "vang", "hong", "xam", "nhong", "nang"}


def _index(table) -> tuple[dict, dict, int]:
    items = table.items() if isinstance(table, dict) else ((k, k) for k in table)
    exact, folded, longest = {}, {}, 1
    for k, v in items:
        exact[k] = v
        folded.setdefault(fold(k), v)
        longest = max(longest, len(k.split()))
    return exact, folded, longest


_GLOSS, _COL, _FILL, _LEAD, _EXCL, _OR, _AND = (
    _index(t) for t in (GLOSSARY, COLOURS, FILLERS, LEAD_FILLERS, EXCLUDE, JOIN_OR, JOIN_AND))


def match_at(tokens: list[str], i: int, idx) -> tuple[int, str | None]:
    """Longest phrase from `idx` starting at tokens[i] -> (length, value), or (0, None).
    Diacritic-free matching is only used when the user typed those words without accents."""
    exact, folded, longest = idx
    for n in range(min(longest, len(tokens) - i), 0, -1):
        words = tokens[i:i + n]
        key = " ".join(words)
        if key in exact:
            return n, exact[key]
        if not any(has_diacritics(w) for w in words) and key in folded:
            return n, folded[key]
    return 0, None


def detect_lang(text: str, hint: str = "auto") -> str:
    """'vi' when the text has Vietnamese diacritics, or the UI hint is vi and it uses
    Vietnamese words typed without accents; else 'en'."""
    t = nfc(text.lower())
    if has_diacritics(t):
        return "vi"
    words = re.findall(r"\w+", t)
    if hint == "vi" and VI_HINT_WORDS & set(words):
        return "vi"
    # unaccented Vietnamese in an English UI: a known phrase of 2+ words ("man hinh",
    # "ngoi sao 4 canh") or only Vietnamese function words ("chon tat ca")
    padded = f" {' '.join(words)} "
    if any(f" {k} " in padded for k in _vi_phrases()):
        return "vi"
    if len(words) >= 2 and all(w in VI_HINT_WORDS for w in words):
        return "vi"
    return "en"


_VI_PHRASES: set[str] = set()


def _vi_phrases() -> set[str]:
    """Folded multi-word Vietnamese entries (glossary, colours, connectives)."""
    if not _VI_PHRASES:
        for table in (GLOSSARY, COLOURS, FILLERS, LEAD_FILLERS, EXCLUDE, JOIN_OR, JOIN_AND):
            for k in table:
                f = fold(nfc(k.lower()))
                if " " in f:
                    _VI_PHRASES.add(f)
    return _VI_PHRASES


# --------------------------------------------------------- translation ---
class Translator:
    """vi -> en for noun phrases: glossary first, MarianMT for the rest. Lazy-loads the model."""

    def __init__(self, model_id: str = MT_MODEL):
        self.model_id = model_id
        self._model = self._tok = None
        self.available = True
        self._cache: dict[str, str] = {}

    def load(self) -> bool:
        if self._model is None and self.available:
            try:
                from transformers import MarianMTModel, MarianTokenizer
                self._tok = MarianTokenizer.from_pretrained(self.model_id)
                self._model = MarianMTModel.from_pretrained(self.model_id).eval()
            except Exception as e:  # missing model / sentencepiece: fall back to glossary only
                print(f"[lang_vi] translation model unavailable ({e}); using glossary only")
                self.available = False
        return self._model is not None

    def _mt(self, phrase: str) -> str:
        import torch
        if not self.load():
            return phrase
        with torch.no_grad():
            x = self._tok([f"một bức ảnh {phrase}."], return_tensors="pt")
            out = self._model.generate(**x, max_new_tokens=20, num_beams=4, max_length=None)
        return clean_mt(self._tok.batch_decode(out, skip_special_tokens=True)[0])

    def __call__(self, tokens: list[str]) -> str:
        """Translate a Vietnamese noun phrase (list of syllables) to English."""
        phrase = " ".join(tokens)
        if phrase in self._cache:
            return self._cache[phrase]
        units, i, covered = [], 0, True
        while i < len(tokens):
            n, en = match_at(tokens, i, _GLOSS)
            if n:
                units.append(en)
                i += n
            elif re.fullmatch(r"[a-z0-9]+", tokens[i]) and not (VI_HINT_WORDS & {tokens[i]}):
                units.append(tokens[i])  # an English / Latin word inside Vietnamese ("vote")
                i += 1
            else:
                covered = False
                break
        if covered:
            result = " ".join(reversed(units))  # Vietnamese is head-first: "phân tử ADN" -> "DNA molecule"
        else:
            result = self._mt(phrase) or phrase
        if len(self._cache) > 1024:
            self._cache.clear()
        self._cache[phrase] = result
        return result


_MT_PREFIX = re.compile(
    r"^(?:(?:it'?s|this is|there'?s|that'?s)\s+)?(?:(?:a|an|the)\s+)?"
    r"(?:(?:picture|photo|photograph|image|drawing|sketch|snapshot|shot)\s+(?:of|with|about)\s+)?"
    r"(?:(?:a|an|the)\s+)?")
_MT_SUFFIX = re.compile(r"\s+(?:picture|photo|photograph|image|drawing|sketch|shot)$")


def clean_mt(s: str) -> str:
    s = s.lower().strip().strip(".!?,;:\"' ")
    s = _MT_PREFIX.sub("", s)
    s = _MT_SUFFIX.sub("", s).strip()
    return s if 0 < len(s.split()) <= 8 else ""


# --------------------------------------------------------------- parse ---
def _terms(tokens: list[str], translate) -> list[tuple[str, list[str], str]]:
    """Tokens of one side (include or exclude) -> [(noun_en, colours, source)]."""
    chunks, joins, cur = [], [], []
    i = 0
    while i < len(tokens):
        if tokens[i] in (",", "/", "&"):
            chunks.append(cur), joins.append("or"); cur = []; i += 1
            continue
        n, _ = match_at(tokens, i, _OR)
        if n:
            chunks.append(cur), joins.append("or"); cur = []; i += n
            continue
        n, _ = match_at(tokens, i, _AND)
        if n:
            chunks.append(cur), joins.append("and"); cur = []; i += n
            continue
        cur.append(tokens[i]); i += 1
    chunks.append(cur)

    raw = []  # [noun_tokens, colours, source]
    for chunk in chunks:
        noun, colours, i = [], [], 0
        while i < len(chunk):
            n, _ = match_at(chunk, i, _GLOSS)
            if n >= 2:  # multi-word nouns win over colours: "trai tim" is a heart, not purple
                noun += chunk[i:i + n]; i += n
                continue
            n, c = match_at(chunk, i, _COL)
            if n:
                colours.append(c); i += n
                continue
            n, _ = match_at(chunk, i, _FILL)
            if n:
                i += n
                continue
            if not noun:
                n, _ = match_at(chunk, i, _LEAD)
                if n:
                    i += n
                    continue
            noun.append(chunk[i]); i += 1
        raw.append([noun, colours, " ".join(chunk)])

    # Vietnamese puts colours after the noun: "viên thuốc trắng hoặc xanh" -> the colour-only
    # alternative borrows the previous noun; "trắng và xanh" combines colours on that noun.
    out: list[list] = []
    for k, (noun, colours, src) in enumerate(raw):
        if not noun and colours and out and out[-1][0]:
            if k and joins[k - 1] == "and":
                out[-1][1] += colours
                out[-1][2] += " và " + src
            else:
                out.append([out[-1][0], colours, src])
            continue
        if noun or colours:
            out.append([noun, colours, src])
    return [(translate(n) if n else "", c, s) for n, c, s in out]


def parse_vi(text: str, translate) -> tuple[list, list]:
    tokens = re.findall(r"\w+|[,/&]", nfc(text.lower()))
    for i in range(len(tokens)):
        n, _ = match_at(tokens, i, _EXCL)
        if n:
            return _terms(tokens[:i], translate), _terms(tokens[i + n:], translate)
    return _terms(tokens, translate), []
