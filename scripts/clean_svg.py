"""Clean SVG files with a trained model behind the render check (svgclean.cleanup).

    python scripts/clean_svg.py --ckpt runs/stage_a_single_path_v2/last.pt in.svg other.svg --out results/cleaned
    python scripts/clean_svg.py --ckpt runs/stage_a_single_path_v2/last.pt some_folder --samples 0   # greedy only

Each file is normalized onto the 256 grid, cleaned, and written to --out under
the same name. The table printed at the end says, per file, where the result
came from (model, a sampled model output, the fallback, or the input unchanged)
and how many anchors it has against the input. The stage A models were trained
on single-path drawings only, so other inputs mostly end up with the fallback.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.cleanup import Check, Cleaner  # noqa: E402
from svgclean.doc import n_anchors, to_svg  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="SVG files or folders of SVG files")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "cleaned"))
    ap.add_argument("--fallback", default="auto", help="inkscape:0.002, rdp_schneider:1.0, identity or auto")
    ap.add_argument("--samples", type=int, default=8, help="sampled candidates besides the greedy output")
    ap.add_argument("--check-iou", type=float, default=Check.min_iou)
    ap.add_argument("--check-color-iou", type=float, default=Check.min_color_iou)
    ap.add_argument("--check-thick", type=float, default=Check.max_thick)
    args = ap.parse_args()

    files = []
    for x in map(Path, args.inputs):
        files += sorted(x.glob("*.svg")) if x.is_dir() else [x]
    docs, names = [], []
    for f in files:
        try:
            docs.append(normalize(f.read_text(encoding="utf-8")))
            names.append(f)
        except Exception as e:  # noqa: BLE001
            print(f"skip {f}: {type(e).__name__}: {str(e)[:80]}")
    cl = Cleaner(args.ckpt, check=Check(args.check_iou, args.check_color_iou, args.check_thick),
                 fallback=args.fallback, samples=args.samples)
    results = cl.clean(docs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'file':40s} {'result from':28s} {'anchors':>12s} {'IoU vs input':>12s}")
    for f, doc, r in zip(names, docs, results):
        (out / f.name).write_text(to_svg(r.doc), encoding="utf-8")
        iou = f"{r.scores['iou']:.3f}" if r.scores else "1.000"
        print(f"{f.name[:40]:40s} {r.source:28s} {n_anchors(doc):5d} -> {n_anchors(r.doc):4d} {iou:>12s}")
    print(f"wrote {len(results)} files to {out}")


if __name__ == "__main__":
    main()
