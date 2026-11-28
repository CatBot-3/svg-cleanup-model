"""Add extra traced copies of every training drawing to a processed dataset.

    python scripts/add_traces.py --processed data/processed --sets material-symbols --extra 3
    python scripts/add_traces.py --processed data/processed_icons_new --extra 3
    python scripts/add_traces.py --processed data/processed_emoji --tracer vtracer --extra 3

Icons are traced with potrace (black and white), emoji with VTracer (colour),
as in build_dataset.py.

build_dataset.py makes one potrace copy per icon. Fresh mess regenerates only
synthetic pairs during training, so that one trace is repeated every epoch, and
traced input is what the demo will see. This adds ``--extra`` more traces per
icon, each at a resolution the icon does not have yet (out of --trace-res), with
new random potrace settings, kept only above --min-trace-iou as in the build.
They go to <processed>/traces_<split>.jsonl, which tokenize_dataset.py reads next
to pairs_<split>.jsonl. Validation and test keep their single trace, so earlier
scores stay comparable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.corrupt import scores  # noqa: E402
from svgclean.doc import from_svg, n_anchors, n_tokens, to_svg  # noqa: E402
from svgclean.trace import random_vtracer_params, trace_doc, trace_vtracer  # noqa: E402

A = None


def _seed(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def one(job):
    row, used = job
    cid = row["id"]
    rng = random.Random(_seed(cid) ^ (A.seed + 7919))
    free = [r for r in A.trace_res if r not in used]
    out = []
    for k, res in enumerate(rng.sample(free, min(A.extra, len(free))), start=1):
        try:
            clean = from_svg(row["svg"])
            if A.tracer == "vtracer":
                params = random_vtracer_params(rng)
                tr = trace_vtracer(clean, res, **params)
            else:
                params = {"alphamax": rng.choice([0.8, 1.0, 1.2]), "opticurve": rng.random() < 0.7,
                          "opttolerance": rng.choice([0.2, 0.4])}
                tr = trace_doc(clean, res, **params)
            sc = scores(tr, clean)
        except Exception:  # noqa: BLE001
            continue
        if tr.shapes and sc["iou"] >= A.min_trace_iou and sc["color_iou"] >= A.min_trace_color_iou:
            tag = "t" if A.tracer == "potrace" else "ve"   # build_dataset uses #t and #v0, #v1
            out.append({"pair_id": f"{cid}#{tag}{k}", "clean_id": cid, "source": A.tracer, "ops": [f"{A.tracer}@{res}px"],
                        "svg": to_svg(tr), "iou": round(sc["iou"], 4), "color_iou": round(sc["color_iou"], 4),
                        "anchors": n_anchors(tr), "tokens": n_tokens(tr), "elements": len(tr.shapes),
                        "colours": len({sh.fill for sh in tr.shapes}), "params": params})
    return out


def init(a):
    global A
    A = a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--extra", type=int, default=3, help="at most this many more traces, at unused resolutions")
    ap.add_argument("--tracer", choices=["potrace", "vtracer"], default="potrace")
    ap.add_argument("--trace-res", type=int, nargs="*", default=None,
                    help="default 96 128 192 256 for potrace, 128 192 256 384 for VTracer (as build_dataset.py)")
    ap.add_argument("--min-trace-iou", type=float, default=0.92)
    ap.add_argument("--min-trace-color-iou", type=float, default=0.90)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N icons only (smoke test)")
    ap.add_argument("--out", default=None, help="default <processed>/traces_<split>.jsonl")
    args = ap.parse_args()
    if args.trace_res is None:
        args.trace_res = [96, 128, 192, 256] if args.tracer == "potrace" else [128, 192, 256, 384]
    domains = ("icon",) if args.tracer == "potrace" else ("emoji", "illustration")
    proc = Path(args.processed)
    rows = [r for r in map(json.loads, open(proc / "clean.jsonl", encoding="utf-8"))
            if r["split"] == args.split and r.get("domain", "icon") in domains
            and (args.sets is None or r["set"] in args.sets)]
    if args.limit:
        rows = rows[:args.limit]
    ids = {r["id"] for r in rows}
    used = {i: set() for i in ids}  # resolutions each icon was already traced at
    for p in map(json.loads, open(proc / f"pairs_{args.split}.jsonl", encoding="utf-8")):
        if p["source"] == args.tracer and p["clean_id"] in used:
            used[p["clean_id"]].add(int(p["ops"][0].split("@")[1].rstrip("px")))
    dst = Path(args.out) if args.out else proc / f"traces_{args.split}.jsonl"
    t0, n, kept, res = time.time(), 0, 0, Counter()
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool, open(dst, "w", encoding="utf-8") as f:
        for out in pool.imap_unordered(one, [(r, used[r["id"]]) for r in rows], chunksize=16):
            n += 1
            for p in out:
                f.write(json.dumps(p) + "\n")
                kept += 1
                res[p["ops"][0]] += 1
            if n % 2000 == 0:
                el = time.time() - t0
                print(f"{n}/{len(rows)}  {el:.0f}s  ({el / n * (len(rows) - n):.0f}s left)", flush=True)
    print(f"{kept} traces for {n} icons in {time.time() - t0:.0f}s -> {dst}; {dict(res)}")


if __name__ == "__main__":
    main()
