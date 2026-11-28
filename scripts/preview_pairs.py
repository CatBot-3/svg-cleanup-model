"""Contact sheet of random pairs: clean target next to its messy copies, with anchors drawn.

Anchors are dots (red = corner, green = smooth), handles are thin blue lines,
so redundant anchors, broken joins and polylines are visible at a glance.

    python scripts/preview_pairs.py --n 8 --out results/preview.png
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.doc import n_anchors  # noqa: E402
from svgclean.geometry import anchor_tangents, is_smooth_join  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402
from svgclean.render import on_white, render_rgba  # noqa: E402


def panel(doc, size: int, label: str) -> Image.Image:
    rgb = on_white(render_rgba(doc, size))
    rgb = 1 - (1 - rgb) * 0.55  # fade the fill so anchors and handles stand out
    img = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    k = size / doc.grid
    for sh in doc.shapes:
        if sh.kind == "circle":
            cx, cy, r = (v * k for v in sh.params)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 120, 0), width=2)
            continue
        if sh.kind == "rect":
            x, y, w, h = (v * k for v in sh.params)
            d.rectangle([x, y, x + w, y + h], outline=(200, 120, 0), width=2)
            continue
        for c in sh.contours:
            cur = c.start
            for s in c.segs:
                if s.kind == "C":
                    h1, h2, e = s.pts
                    d.line([cur[0] * k, cur[1] * k, h1[0] * k, h1[1] * k], fill=(90, 140, 255))
                    d.line([e[0] * k, e[1] * k, h2[0] * k, h2[1] * k], fill=(90, 140, 255))
                cur = s.end
            for (x, y), (ti, to) in zip(c.anchors(), anchor_tangents(c)):
                col = (0, 160, 0) if is_smooth_join(ti, to, 6.0) else (220, 0, 0)
                d.ellipse([x * k - 2.5, y * k - 2.5, x * k + 2.5, y * k + 2.5], fill=col)
    d.rectangle([0, 0, size - 1, size - 1], outline=(200, 200, 200))
    d.text((4, size - 14), label, fill=(0, 0, 0), font=ImageFont.load_default())
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--split", default="train", help="train, val, test or test_designer")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=220)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "preview.png"))
    args = ap.parse_args()
    proc = Path(args.processed)
    clean = {}
    for line in open(proc / "clean.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == args.split:
            clean[r["id"]] = r
    pairs = defaultdict(list)
    for line in open(proc / f"pairs_{args.split}.jsonl", encoding="utf-8"):
        p = json.loads(line)
        pairs[p["clean_id"]].append(p)
    rng = random.Random(args.seed)
    ids = [i for i in clean if pairs[i]]
    # always show some icons that have primitives, if any
    prim = [i for i in ids if clean[i]["primitives"]]
    pick = rng.sample(prim, min(2, len(prim)))
    pick += rng.sample([i for i in ids if i not in pick], min(args.n - len(pick), len(ids) - len(pick)))
    cols = 1 + max(len(pairs[i]) for i in pick)
    S = args.size
    sheet = Image.new("RGB", (cols * S, len(pick) * (S + 16)), "white")
    for r, cid in enumerate(pick):
        c = normalize(clean[cid]["svg"])
        ImageDraw.Draw(sheet).text((2, r * (S + 16) + 2), cid, fill=(0, 0, 0))
        y = r * (S + 16) + 16
        sheet.paste(panel(c, S, f"clean  {n_anchors(c)} anchors"), (0, y))
        for j, p in enumerate(pairs[cid], 1):
            m = normalize(p["svg"])
            lab = f"{p['source']}  {n_anchors(m)}a  " + ",".join(o[:6] for o in p["ops"] if o != "restart_shuffle")
            sheet.paste(panel(m, S, lab[:40]), (j * S, y))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
