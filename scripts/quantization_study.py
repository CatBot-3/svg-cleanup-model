"""Open question from the plan: which quantization grid keeps fidelity high without bloating the vocabulary?

For a random sample of raw icons, normalize at each grid size and compare the
render with the original SVG. Each coordinate is one token, so the coordinate
vocabulary is grid + 1 values; sequence length does not depend on the grid,
but coarse grids drop more contours as degenerate.

Fidelity is measured at two render sizes: 600 px (strict, ~12x typical use)
and 96 px (2x a large 48 px icon), because quantization error is a fraction of
a grid unit and only matters relative to the pixels it is viewed at.

Why 600 and not 512: when the render size equals the grid (or the grid is a
multiple of it), every grid line falls on a pixel boundary, and thresholding the
anti-aliased render at 0.5 rounds edges exactly the way quantization does, which
hides the error (a 512 grid scored better than a 1024 grid at 512 px). 600 px is
not a multiple of any grid tested.

    python scripts/quantization_study.py --n 400
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.normalize import normalize_svg  # noqa: E402
from svgclean.render import render_alpha  # noqa: E402


def iou(a, b):
    A, B = a > 0.5, b > 0.5
    return float((A & B).sum() / max((A | B).sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--grids", type=int, nargs="*", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--out", default=str(ROOT / "results" / "quantization.json"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(Path(args.raw) / "manifest.jsonl", encoding="utf-8")]
    rng = random.Random(0)
    sample = rng.sample(rows, min(args.n, len(rows)))
    res = {g: {s: {"iou600": [], "iou96": [], "dropped": 0} for s in ("material-symbols", "carbon")}
           for g in args.grids}
    for r in sample:
        svg = (Path(args.raw) / r["path"]).read_text(encoding="utf-8")
        ref600, ref96 = render_alpha(svg, 600), render_alpha(svg, 96)
        for g in args.grids:
            try:
                d, info = normalize_svg(svg, g)
            except Exception:
                continue
            bucket = res[g][r["set"]]
            bucket["iou600"].append(iou(render_alpha(d, 600), ref600))
            bucket["iou96"].append(iou(render_alpha(d, 96), ref96))
            bucket["dropped"] += info.dropped_degenerate
    table = ["| grid | vocab | set | IoU@600 mean | IoU@600 p5 | IoU@96 mean | IoU@96 p5 | contours dropped |",
             "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for g in args.grids:
        for s, b in res[g].items():
            if not b["iou600"]:
                continue
            a5, a9 = np.array(b["iou600"]), np.array(b["iou96"])
            summary[f"{g}/{s}"] = {"iou600_mean": a5.mean(), "iou600_p5": np.percentile(a5, 5),
                                   "iou96_mean": a9.mean(), "iou96_p5": np.percentile(a9, 5),
                                   "dropped": b["dropped"], "n": len(a5)}
            table.append(f"| {g} | {g + 1} | {s} | {a5.mean():.4f} | {np.percentile(a5, 5):.4f} | "
                         f"{a9.mean():.4f} | {np.percentile(a9, 5):.4f} | {b['dropped']} |")
    print("\n".join(table))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({k: {kk: float(vv) for kk, vv in v.items()}
                                          for k, v in summary.items()}, indent=2), encoding="utf-8")
    Path(args.out).with_suffix(".md").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
