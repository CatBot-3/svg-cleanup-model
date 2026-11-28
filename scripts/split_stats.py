"""How many inputs exceed the length cap, and could they be cut into shape groups that fit?

    python scripts/split_stats.py --dirs data/tokens_inline/emoji data/tokens_inline/emoji_more

For each input longer than --cap tokens: its number of shapes, whether one shape alone is
longer than --cap (no shape split can help), and how many consecutive groups of shapes,
each within --cap, a greedy left-to-right cut needs (keeping drawing order, so stacking
is preserved when the groups are put back together).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svgclean.tokenizer import CIRCLE, PATH, RECT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cap", type=int, default=2000)
    args = ap.parse_args()
    starts = {PATH, CIRCLE, RECT}
    for d in args.dirs:
        z = np.load(ROOT / d / f"{args.split}.npz")
        off, tok, src = z["src_off"], z["src_tok"], z["pair_source"]
        L = np.diff(off)
        big = np.nonzero(L > args.cap)[0]
        single, chunks, nshapes = 0, [], []
        for i in big:
            t = tok[off[i]:off[i + 1]]
            idx = [k for k, x in enumerate(t) if x in starts] + [len(t)]
            sizes = np.diff(idx)
            nshapes.append(len(sizes))
            if sizes.max() > args.cap:
                single += 1
                continue
            c, acc = 1, 0
            for s in sizes:
                if acc + s > args.cap and acc > 0:
                    c, acc = c + 1, 0
                acc += s
            chunks.append(c)
        vt = float(np.mean(src[big] == "vtracer")) if len(big) else 0.0
        print(f"{d} {args.split}: {len(L)} pairs, {len(big)} over {args.cap} tokens ({len(big) / len(L):.0%}, "
              f"{vt:.0%} of them VTracer); one shape alone over the cap: {single}; shapes per long input "
              f"median {int(np.median(nshapes)) if nshapes else 0}; groups needed p50/p90/max "
              f"{int(np.median(chunks)) if chunks else 0}/{int(np.percentile(chunks, 90)) if chunks else 0}/"
              f"{max(chunks) if chunks else 0}")


if __name__ == "__main__":
    main()
