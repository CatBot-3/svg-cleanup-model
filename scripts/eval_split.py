"""Long inputs: the shape-group splitter against sending the whole drawing to the fallback.

    python scripts/eval_split.py --ckpt runs/stage_c_emoji_more/last.pt \
        --sets data/tokens_inline/emoji:test data/tokens_inline/emoji:test_designer data/tokens_inline/emoji_more:test

Takes up to --n test pairs per set whose input is longer than the model's input cap (the
ones Cleaner used to hand straight to Inkscape), cleans them both ways and scores each
result against the clean drawing with svgclean.metrics.evaluate, as eval_model.py does.
Writes results/eval/split_<tag>/rows.csv and prints a summary by set and mess source,
plus how the split results were made (all runs by the model, some by the fallback, or
the joined result failed and the whole drawing went to the fallback).
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svgclean.cleanup import Check, Cleaner  # noqa: E402
from svgclean.archives import open_arrays
from svgclean.splits import policy_for
from svgclean.metrics import evaluate  # noqa: E402
from svgclean.doc import n_anchors  # noqa: E402
from svgclean.tokenizer import decode  # noqa: E402

KEYS = ["iou_vs_clean", "color_iou_vs_clean", "anchor_ratio", "spurious_corners", "extrema_covered"]


def _score(job):
    out, messy, clean = job
    s = evaluate(out, messy, clean)
    if s.get("anchors") is not None:
        s["anchor_ratio"] = s["anchors"] / max(1, n_anchors(clean))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="token_dir:split")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="long")
    args = ap.parse_args()
    cl = Cleaner(str(ROOT / args.ckpt), check=Check(), samples=args.samples, batch=args.batch)
    cap = cl.cfg["data"]["max_src_len"]
    print(f"model input cap {cap}, fallback {cl.fallback}", flush=True)
    rows = []
    sets = [spec.rsplit(":", 1) for spec in args.sets]
    policy = policy_for(cl.cfg["data"], ROOT, [d for d, split in sets])
    for d, split in sets:
        physical = "test" if split == "final" else split
        z = open_arrays(ROOT / d / f"{physical}.npz")
        off, coff = z["src_off"], z["clean_off"]
        eligible = policy.mask(split, z["clean_id"])[z["pair_clean"]]
        long_ids = np.flatnonzero((np.diff(off) > cap) & eligible).tolist()
        pick = sorted(random.Random(0).sample(long_ids, min(args.n, len(long_ids))))
        messy = [decode(z["src_tok"][off[i]:off[i + 1]].tolist(), cl.vocab) for i in pick]
        clean = [decode(z["clean_tok"][coff[c]:coff[c + 1]].tolist(), cl.vocab)
                 for c in (z["pair_clean"][i] for i in pick)]
        name = f"{Path(d).name}:{split}"
        print(f"{name}: {len(pick)} of {len(long_ids)} long inputs", flush=True)
        if not pick:
            continue
        for mode, split_long, balanced in (("whole -> fallback", False, False), ("split greedy", True, False),
                                           ("split balanced", True, True)):
            t0 = time.time()
            res = cl.clean(messy, split_long=split_long, balanced=balanced)
            print(f"  {mode}: {time.time() - t0:.0f} s", flush=True)
            with Pool(args.workers) as pool:
                sc = pool.map(_score, [(r.doc, m, c) for r, m, c in zip(res, messy, clean)])
            for i, r, s in zip(pick, res, sc):
                rows.append({"set": name, "pair_id": str(z["pair_id"][i]), "source": str(z["pair_source"][i]),
                             "mode": mode, "made_by": r.source} | {k: s.get(k, "") for k in KEYS})
    if not rows:
        ap.error("No eligible over-cap examples in the selected sets")
    out = ROOT / "results" / "eval" / f"split_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = defaultdict(list)
    for r in rows:
        by[(r["set"], r["source"], r["mode"])].append(r)
        by[(r["set"], "all", r["mode"])].append(r)
    print(f"\n{'set':24s} {'source':10s} {'mode':18s} {'n':>4s} {'iou':>6s} {'>=.97':>6s} {'col':>6s} "
          f"{'anchors':>8s} {'corners':>8s} {'extrema':>8s}")
    for (s, src, mode), rs in sorted(by.items()):
        g = lambda k: [float(x[k]) for x in rs if x[k] != ""] or [float("nan")]  # noqa: E731
        print(f"{s:24s} {src:10s} {mode:18s} {len(rs):4d} {st.mean(g('iou_vs_clean')):6.3f} "
              f"{np.mean([v >= 0.97 for v in g('iou_vs_clean')]):6.0%} {st.mean(g('color_iou_vs_clean')):6.3f} "
              f"{st.median(g('anchor_ratio')):8.2f} {st.median(g('spurious_corners')):8.1f} "
              f"{st.mean(g('extrema_covered')):8.3f}")
    made = Counter((r["mode"], r["made_by"].split(" (")[0]) for r in rows if r["mode"] != "whole -> fallback")
    print("\nsplit results made by:", dict(made))
    detail = Counter((r["mode"], r["made_by"]) for r in rows if r["mode"] != "whole -> fallback")
    print("detail:", dict(detail.most_common(12)))
    print(f"wrote {out / 'rows.csv'}")


if __name__ == "__main__":
    main()
