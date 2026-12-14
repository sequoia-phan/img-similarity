"""Regression test for text matching: known images, queries and expected objects.

Run:  .venv/bin/python eval_queries.py [-v]
Each case: query -> objects that MUST match; MAY lists objects where either answer is fine
(ambiguous: a teal pill for "green", a faint heart under a star). Object names are
obj_<row>_<col>_<k> as produced by segment.py for that image (shortened to r_c_k here).
Prints per-image precision / recall; -v lists every case.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

CAPS = {"0_1_0", "0_2_0", "1_0_0", "1_1_0", "2_2_0"}
BLACK_STARS = {"0_0_0", "1_0_0", "1_1_0", "2_2_0"}

# sample1: 0_0 VOTE screen, 0_1 cyan capsule, 0_2 teal capsule, 1_0 green capsule, 1_0_1 bolt,
#          1_1 green capsule, 1_2 blue star, 2_0 sprout, 2_1 DNA drawing, 2_2 mint capsule
# sample4: 0_0/1_0/1_1/2_2 black stars, 0_1 purple "YO" badge, 0_2 blue ring (heart inside),
#          1_2 green "WY" badge, 2_0 blue star (+ faint heart), 2_1 green pixel heart, 2_2_1 scrap
CASES = {
    "sample1.png": [
        ("pills", CAPS, set()),
        ("capsules", CAPS, set()),
        ("green capsules", {"1_0_0", "1_1_0", "2_2_0"}, {"0_2_0"}),
        ("blue pill", {"0_1_0"}, {"0_2_0"}),
        ("the star or the plant", {"1_2_0", "2_0_0"}, set()),
        ("pills except the blue one", {"1_0_0", "1_1_0", "2_2_0"}, {"0_2_0"}),
        ("everything except pills", {"0_0_0", "1_0_1", "1_2_0", "2_0_0", "2_1_0"}, set()),
        ("lightning bolt", {"1_0_1"}, set()),
        ("star", {"1_2_0"}, set()),
        ("plant", {"2_0_0"}, set()),
        ("molecule", {"2_1_0"}, set()),
        ("dna", {"2_1_0"}, set()),
        ("screen", {"0_0_0"}, {"2_1_0"}),
        ("chọn tất cả ô có màn hình", {"0_0_0"}, {"2_1_0"}),
        ("man hinh", {"0_0_0"}, {"2_1_0"}),
        ("monitor display", {"0_0_0"}, {"2_1_0"}),
        ("anything green", {"0_0_0", "1_0_0", "1_0_1", "1_1_0", "2_0_0", "2_2_0"}, {"0_2_0"}),
        ("car", set(), set()),
        ("heart", set(), set()),
        ("purple", set(), set()),
        ("viên thuốc", CAPS, set()),
        ("ngôi sao hoặc cây non", {"1_2_0", "2_0_0"}, set()),
        ("tất cả trừ viên thuốc", {"0_0_0", "1_0_1", "1_2_0", "2_0_0", "2_1_0"}, set()),
    ],
    "sample4.png": [
        ("star", BLACK_STARS | {"2_0_0"}, set()),
        ("black star", BLACK_STARS, set()),
        ("blue star", {"2_0_0"}, set()),
        ("heart", {"2_1_0"}, {"2_0_0", "0_2_0"}),
        ("green heart", {"2_1_0"}, {"2_0_0", "0_2_0"}),
        ("badge", {"0_1_0", "1_2_0"}, {"0_2_0"}),
        ("sticker with text", {"0_1_0", "1_2_0"}, set()),
        ("oval", {"0_2_0"}, set()),
        ("ring", {"0_2_0"}, set()),
        ("purple", {"0_1_0"}, set()),
        ("green", {"1_2_0", "2_1_0"}, {"0_2_0", "2_0_0"}),
        ("everything except stars", {"0_1_0", "0_2_0", "1_2_0", "2_1_0"}, {"2_0_0", "2_2_1"}),
        ("car", set(), set()),
        ("pill", set(), set()),
        ("ngôi sao", BLACK_STARS | {"2_0_0"}, set()),
        ("ngôi sao màu đen", BLACK_STARS, set()),
        ("trái tim", {"2_1_0"}, {"2_0_0", "0_2_0"}),
        ("màu tím", {"0_1_0"}, set()),
        # point counts are measured on the outline; #7 (2_0) is the blue star merged with a faint heart
        ("chọn tất cả các ô có ngôi sao 4 cánh", {"0_0_0", "1_0_0", "1_1_0", "2_0_0", "2_2_0"}, set()),
        ("four-pointed star", {"0_0_0", "1_0_0", "1_1_0", "2_0_0", "2_2_0"}, set()),
        ("star with 4 points", {"0_0_0", "1_0_0", "1_1_0", "2_0_0", "2_2_0"}, set()),
        ("ngôi sao 4 cánh màu đen", {"0_0_0", "1_0_0", "1_1_0", "2_2_0"}, set()),
        ("five-pointed star", set(), set()),
        ("màn hình", set(), set()),
        ("monitor", set(), set()),
    ],
    # sample5: #1 0_0 faint DNA, #2 0_1 green pixel heart, #3 0_2 green "WY" badge, #4 1_0 faint DNA
    #          with a small screen, #5 1_1 lightning bolt, #6 1_2 blue ring, #7 2_0 green pixel heart
    #          (+ 2_0_1 grey scrap), #8 2_1 green ball with a star, #9 2_2 screen "GO"
    "sample5.png": [
        ("pixel heart", {"0_1_0", "2_0_0"}, set()),
        ("heart", {"0_1_0", "2_0_0"}, set()),
        ("green heart", {"0_1_0", "2_0_0"}, set()),
        ("trái tim", {"0_1_0", "2_0_0"}, set()),
        ("dna", {"0_0_0", "1_0_0"}, set()),
        ("molecule", {"0_0_0", "1_0_0"}, set()),
        ("lightning bolt", {"1_1_0"}, set()),
        ("ring", {"1_2_0"}, set()),
        ("screen", {"2_2_0"}, {"1_0_0"}),
        ("chọn tất cả ô có màn hình", {"2_2_0"}, {"1_0_0"}),
        ("monitor", {"2_2_0"}, {"1_0_0"}),
        ("ball", {"2_1_0"}, set()),
        ("everything except hearts", {"0_0_0", "0_2_0", "1_0_0", "1_1_0", "1_2_0", "2_1_0", "2_2_0"},
         {"2_0_1"}),
        ("car", set(), set()),
    ],
    # sample6: borderless grid whose row boundaries are faint (same grey on both sides in column 1)
    #   #1 0_0 green pixel heart, #2 0_1 green "GO!" badge, #3 0_2 green ball with stars,
    #   #4 1_0 lightning bolt (+ faint badge behind), #5 1_1 bolt (+ 1_1_1 grey scrap),
    #   #6 1_2 screen "WY", #7 2_0 bolt, #8 2_1 bolt, #9 2_2 blue "WY" badge
    "sample6.png": [
        ("lightning bolt", {"1_0_0", "1_1_0", "2_0_0", "2_1_0"}, set()),
        ("tia sét", {"1_0_0", "1_1_0", "2_0_0", "2_1_0"}, set()),
        ("màn hình", {"1_2_0"}, set()),
        ("screen", {"1_2_0"}, set()),
        ("pixel heart", {"0_0_0"}, set()),
        ("ball", {"0_2_0"}, set()),
        ("blue badge", {"2_2_0"}, set()),
        ("everything except lightning", {"0_0_0", "0_1_0", "0_2_0", "1_2_0", "2_2_0"}, {"1_1_1"}),
    ],
    # sample7: #1 0_0 blue ball with stars, #2 0_1 green ring, #3 0_2 green/white capsule,
    #   #4 1_0 sprout, #5 1_1 faint DNA (in 3 pieces: 1_1_0..2), #6 1_2 purple ball with stars
    #   (+ faint screen behind), #7 2_0 screen "GO!", #8 2_1 sprout, #9 2_2 blue ring (+ faint ball)
    "sample7.png": [
        ("tất cả viên thuốc", {"0_2_0"}, set()),
        ("pill", {"0_2_0"}, set()),
        ("capsule", {"0_2_0"}, set()),
        ("green capsule", {"0_2_0"}, set()),
        ("ball", {"0_0_0", "1_2_0"}, set()),
        ("ring", {"0_1_0", "2_2_0"}, set()),
        ("plant", {"1_0_0", "2_1_0"}, set()),
        ("screen", {"2_0_0"}, {"1_2_0"}),
        ("everything except pills", {"0_0_0", "0_1_0", "1_0_0", "1_2_0", "2_0_0", "2_1_0", "2_2_0"},
         {"1_1_0", "1_1_1", "1_1_2"}),
    ],
}


def run(verbose: bool = False) -> dict:
    import pipeline
    from query import TextMatcher
    from similarity import Embedder

    emb = Embedder()
    matcher = TextMatcher(emb)
    totals = {}
    for image, cases in CASES.items():
        _, _, f = pipeline.run(Path(image).read_bytes(), emb, include_images=False)
        tp = fp = fn = 0
        failed = []
        for text, must, may in cases:
            got = {n.replace("obj_", "") for n in
                   matcher.match(text, f["embeddings"], f["profiles"], f["names"])["matches"]}
            c_fp = got - must - may
            c_fn = must - got
            tp += len(must & got)
            fp += len(c_fp)
            fn += len(c_fn)
            ok = not c_fp and not c_fn
            if not ok:
                failed.append(text)
            if verbose or not ok:
                print(f"  {'ok ' if ok else 'BAD'} {image:12} {text!r:30} "
                      + (f"missed {sorted(c_fn)} " if c_fn else "") + (f"extra {sorted(c_fp)}" if c_fp else ""))
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 1.0
        totals[image] = (prec, rec, len(cases) - len(failed), len(cases))
        print(f"{image}: precision {prec:.2f}  recall {rec:.2f}  cases {len(cases) - len(failed)}/{len(cases)}")
    return totals


if __name__ == "__main__":
    run(verbose="-v" in sys.argv)
