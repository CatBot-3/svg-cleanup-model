"""Score the rule-based baselines on held-out pairs and draw fidelity-simplicity curves.

Every method runs at several settings of its own slider (see baselines.SWEEPS),
because a single setting would only show one point of a trade-off. Two
reference points are added: "identity" (return the messy input unchanged) and
"oracle" (return the clean target).

    python scripts/run_baselines.py --n 300
    python scripts/run_baselines.py --processed data/processed_emoji --out results/baselines_emoji \
        --methods identity oracle rdp_schneider vtracer svgo inkscape --ymetric color_iou_vs_clean
Outputs go to results/baselines/: rows.csv (one row per output), summary.csv,
summary.md, and fidelity_vs_anchors.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.baselines import (SWEEPS, inkscape_baseline, inkscape_path, potrace_baseline,  # noqa: E402
                                simplify_doc, svgo_available, svgo_baseline, vtracer_baseline)
from svgclean.metrics import evaluate  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402

METRICS = ["valid", "iou_vs_input", "iou_vs_clean", "rmse_vs_clean", "color_iou_vs_clean",
           "color_err_vs_clean", "anchors", "anchor_ratio", "elements", "colours", "colour_ratio",
           "bytes", "tokens", "anchors_at_extrema", "extrema_covered", "smooth_preserved",
           "spurious_corners", "primitives_recovered", "path_circles"]


def load_pairs(proc: Path, split: str, n: int, seed: int):
    clean = {}
    for line in open(proc / "clean.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == split:
            clean[r["id"]] = r
    pairs = [json.loads(l) for l in open(proc / f"pairs_{split}.jsonl", encoding="utf-8")]
    rng = random.Random(seed)
    by_src = defaultdict(list)
    for p in pairs:
        by_src[p["source"]].append(p)
    # stratify: same share of potrace pairs as in the data, but at least a few of each
    out = []
    for src, ps in by_src.items():
        k = max(10, round(n * len(ps) / len(pairs)))
        out += rng.sample(ps, min(k, len(ps)))
    grid = int(next(iter(clean.values()))["svg"].split('viewBox="0 0 ')[1].split()[0])
    items = []
    for p in out:
        c = clean[p["clean_id"]]
        items.append({"pair": p, "clean_row": c, "messy": normalize(p["svg"], grid),
                      "clean": normalize(c["svg"], grid)})
    return items


def _score(job):
    """Worker: evaluate one output (top-level so Windows' spawn can pickle it)."""
    o, messy, clean = job
    return {"valid": 0.0} if o is None else evaluate(o, messy, clean)


def run_method(name, value, items):
    messy = [it["messy"] for it in items]
    if name == "identity":
        return messy
    if name == "oracle":
        return [it["clean"] for it in items]
    if name == "rdp_schneider":
        return [simplify_doc(m, tol=value) for m in messy]
    if name == "potrace":
        return potrace_baseline(messy, opttolerance=value)
    if name == "vtracer":
        return vtracer_baseline(messy, level=int(value))
    if name == "svgo":
        return svgo_baseline(messy, precision=int(value))
    if name == "inkscape":
        return inkscape_baseline(messy, threshold=value)
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="*", default=["identity", "oracle"] + list(SWEEPS))
    ap.add_argument("--out", default=str(ROOT / "results" / "baselines"))
    ap.add_argument("--append", action="store_true",
                    help="keep earlier rows.csv results for methods not run this time")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="processes for scoring; scoring dominates run time on emoji")
    ap.add_argument("--ymetric", default="iou_vs_clean",
                    help="fidelity axis of the plot; color_iou_vs_clean for emoji")
    args = ap.parse_args()

    items = load_pairs(Path(args.processed), args.split, args.n, args.seed)
    print(f"{len(items)} pairs from {args.split}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    from multiprocessing import Pool
    pool = Pool(args.workers)
    for name in args.methods:
        if name == "svgo" and not svgo_available():
            print("skip svgo: run `npm install` in the repo first")
            continue
        if name == "inkscape" and inkscape_path() is None:
            print("skip inkscape: not installed")
            continue
        values = SWEEPS[name][1] if name in SWEEPS else [None]
        for v in values:
            t = time.time()
            outs = run_method(name, v, items)
            scored = pool.map(_score, [(o, it["messy"], it["clean"]) for it, o in zip(items, outs)],
                              chunksize=4)
            for it, r in zip(items, scored):
                if r.get("anchors") is not None:
                    r["anchor_ratio"] = r["anchors"] / max(1, it["clean_row"]["anchors"])
                    r["colour_ratio"] = r["colours"] / max(1, it["clean_row"].get("colours", 1))
                r.update({"method": name, "setting": v, "pair_id": it["pair"]["pair_id"],
                          "source": it["pair"]["source"], "set": it["clean_row"]["set"]})
                rows.append(r)
            print(f"{name:14s} {str(v):8s} {time.time() - t:6.1f}s", flush=True)
    pool.close()

    if args.append and (out / "rows.csv").exists():
        ran = {r["method"] for r in rows}
        old = []
        for r in csv.DictReader(open(out / "rows.csv", encoding="utf-8")):
            if r["method"] in ran:
                continue
            for k in METRICS + ["setting"]:
                v = r.get(k)
                r[k] = None if v in (None, "") else float(v)
            old.append(r)
        rows = old + rows

    keys = ["method", "setting", "source", "set", "pair_id"] + METRICS
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["setting"])].append(r)
    summary = []
    for (m, v), rs in groups.items():
        s = {"method": m, "setting": v, "n": len(rs)}
        for k in METRICS:
            vals = [r[k] for r in rs if r.get(k) is not None]
            s[k] = float(np.mean(vals)) if vals else None
        summary.append(s)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "setting", "n"] + METRICS)
        w.writeheader()
        w.writerows(summary)
    cols = ["valid", "iou_vs_clean", "color_iou_vs_clean", "anchor_ratio", "colour_ratio",
            "anchors_at_extrema", "extrema_covered", "smooth_preserved", "spurious_corners",
            "primitives_recovered"]
    lines = ["| method | setting | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for s in summary:
        cells = [f"{s[c]:.3f}" if isinstance(s[c], float) else "" for c in cols]
        lines.append(f"| {s['method']} | {s['setting'] if s['setting'] is not None else ''} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        by_method = defaultdict(list)
        for s in summary:
            by_method[s["method"]].append(s)
        for m, ss in by_method.items():
            ss = [s for s in ss if s["anchor_ratio"] is not None and s[args.ymetric] is not None]
            ss.sort(key=lambda s: s["anchor_ratio"])
            xs, ys = [s["anchor_ratio"] for s in ss], [s[args.ymetric] for s in ss]
            if m in ("identity", "oracle"):
                ax.scatter(xs, ys, marker="*" if m == "oracle" else "x", s=90, label=m, zorder=3,
                           color="black" if m == "oracle" else "gray")
            else:
                ax.plot(xs, ys, marker="o", label=m)
        ax.set_xlabel("anchors / clean target's anchors  (lower = simpler)")
        ax.set_ylabel(("colour IoU" if "color" in args.ymetric else "IoU") + " with clean target  (higher = more faithful)")
        ax.set_title(f"Fidelity vs simplicity, {args.split} split, {len(items)} pairs")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fidelity_vs_anchors.png")
    except ImportError:
        print("matplotlib not installed; skipped the plot")


if __name__ == "__main__":
    main()
