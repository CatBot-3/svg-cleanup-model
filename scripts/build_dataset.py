"""Build (messy -> clean) training pairs from the raw icon and emoji sets.

For every raw drawing:
  1. normalize onto the grid, and check the normalized drawing still renders
     like the original (shape IoU >= --min-norm-iou, colour IoU >= --min-color-iou),
     which catches unsupported SVG features;
  2. canonicalize, with its render check;
  3. make --variants synthetic messy copies, plus traced copies: one potrace copy
     for icons, --vtracer-variants VTracer copies for emoji, each traced from a
     render at a random resolution and kept only if it still looks like the clean
     drawing.

Outputs in --out:
  clean.jsonl              one row per clean icon (split, family, clean SVG, stats)
  pairs_{train,val,test,test_designer}.jsonl   one row per messy copy (points to its clean_id);
                           test_designer holds the held-out emoji set (fetch_icons.HOLDOUT)
  failures.jsonl           icons that were dropped, with the reason
  stats.json               counts, sequence lengths, op frequencies

Splits are by family (see fetch_icons.py), hashed, so near-duplicates never
straddle train and test, and the split is stable when the data is rebuilt.

    python scripts/build_dataset.py --limit 300      # quick smoke run
    python scripts/build_dataset.py --sets material-symbols carbon                 # icons
    python scripts/build_dataset.py --sets twemoji fluent-emoji-flat emojione fxemoji noto \
        --out data/processed_emoji                                                 # emoji
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.canonical import canonicalize  # noqa: E402
from svgclean.corrupt import make_messy, scores  # noqa: E402
from svgclean.doc import n_anchors, n_tokens, to_svg  # noqa: E402
from svgclean.normalize import NormalizeError, normalize_svg  # noqa: E402
from svgclean.render import compare  # noqa: E402
from svgclean.trace import random_vtracer_params, trace_doc, trace_vtracer  # noqa: E402

ARGS = None


def split_of(family: str, val: float = 0.1, test: float = 0.1) -> str:
    h = int(hashlib.sha1(family.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def _seed(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def process(row: dict) -> dict:
    a = ARGS
    out = {"row": row, "clean": None, "pairs": [], "fail": None}
    domain = row.get("domain", "icon")
    try:
        svg = (Path(a.raw) / row["path"]).read_text(encoding="utf-8")
        doc, ninfo = normalize_svg(svg, a.grid)
    except (NormalizeError, Exception) as e:
        out["fail"] = f"normalize: {e}"[:200]
        return out
    if ninfo.had_opacity:
        out["fail"] = "normalize: partial opacity is out of scope for v1"
        return out
    nc = compare(svg, doc, 256)
    if nc["iou"] < a.min_norm_iou or nc["color_iou"] < a.min_color_iou:
        out["fail"] = f"normalize_mismatch iou={nc['iou']:.3f} color_iou={nc['color_iou']:.3f}"
        return out
    if domain == "icon" and len({sh.fill for sh in doc.shapes}) == 1:
        # icons are monochrome: one ink colour, whatever the set shipped it in (Fluent uses #212121)
        for sh in doc.shapes:
            sh.fill = "#000000"
    clean, cinfo = canonicalize(doc)
    if clean is None:
        out["fail"] = "canonicalize: no picture-preserving form"
        return out
    cid = row["id"]
    clean_svg = to_svg(clean)
    out["clean"] = {
        "id": cid, "set": row["set"], "domain": domain, "style": row["style"], "name": row["name"],
        "variant": row["variant"], "family": row["family"], "split_key": row.get("split_key", row["family"]),
        "split": "test_designer" if row.get("holdout") else split_of(row.get("split_key", row["family"])),
        "svg": clean_svg, "anchors": n_anchors(clean), "tokens": n_tokens(clean),
        "elements": len(clean.shapes), "colours": len({sh.fill for sh in clean.shapes}),
        "primitives": sum(1 for sh in clean.shapes if sh.kind != "path"),
        "norm_iou": round(nc["iou"], 4), "norm_color_iou": round(nc["color_iou"], 4),
        "canon_fallback": cinfo.fallback, "had_arcs": ninfo.had_arcs,
    }
    rng = random.Random(_seed(cid) ^ a.seed)

    def add(pair_id, source, ops, messy, sc, params=None):
        p = {"pair_id": pair_id, "clean_id": cid, "source": source, "ops": ops,
             "svg": to_svg(messy), "iou": round(sc["iou"], 4), "color_iou": round(sc["color_iou"], 4),
             "anchors": n_anchors(messy), "tokens": n_tokens(messy), "elements": len(messy.shapes),
             "colours": len({sh.fill for sh in messy.shapes})}
        if params:
            p["params"] = params
        out["pairs"].append(p)

    for k in range(a.variants):
        messy, ops, sc = make_messy(clean, rng, min_iou=a.min_pair_iou, min_color_iou=a.min_color_iou)
        if messy is not None:
            add(f"{cid}#s{k}", "synthetic", ops, messy, sc)
    if domain == "icon" and a.trace_res:  # potrace is monochrome: icons only
        res = rng.choice(a.trace_res)
        params = {"alphamax": rng.choice([0.8, 1.0, 1.2]), "opticurve": rng.random() < 0.7,
                  "opttolerance": rng.choice([0.2, 0.4])}
        try:
            tr = trace_doc(clean, res, **params)
            sc = scores(tr, clean)
            if tr.shapes and sc["iou"] >= a.min_trace_iou:
                add(f"{cid}#t", "potrace", [f"potrace@{res}px"], tr, sc, params)
        except Exception as e:
            out["trace_error"] = str(e)[:200]
    if domain in ("emoji", "illustration"):  # VTracer: the colour vectorizer this project is meant to clean up after
        for k in range(a.vtracer_variants):
            res = rng.choice(a.vtracer_res)
            params = random_vtracer_params(rng)
            try:
                tr = trace_vtracer(clean, res, **params)
                sc = scores(tr, clean)
                if tr.shapes and sc["iou"] >= a.min_trace_iou and sc["color_iou"] >= a.min_trace_color_iou:
                    add(f"{cid}#v{k}", "vtracer", [f"vtracer@{res}px"], tr, sc, params)
            except Exception as e:
                out["trace_error"] = str(e)[:200]
    return out


def _init(args):
    global ARGS
    ARGS = args


def pct(xs, ps=(50, 90, 99, 100)):
    if not xs:
        return {}
    xs = sorted(xs)
    return {f"p{p}": xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] for p in ps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--variants", type=int, default=4, help="synthetic messy copies per icon")
    ap.add_argument("--trace-res", type=int, nargs="*", default=[96, 128, 192, 256])
    ap.add_argument("--min-norm-iou", type=float, default=0.93)
    ap.add_argument("--min-pair-iou", type=float, default=0.97)
    ap.add_argument("--min-trace-iou", type=float, default=0.92)
    ap.add_argument("--min-color-iou", type=float, default=0.95,
                    help="colour IoU a normalized or synthetic copy must keep")
    ap.add_argument("--min-trace-color-iou", type=float, default=0.90)
    ap.add_argument("--vtracer-variants", type=int, default=2, help="VTracer copies per emoji")
    ap.add_argument("--vtracer-res", type=int, nargs="*", default=[128, 192, 256, 384])
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="random subset size, for smoke runs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(Path(args.raw) / "manifest.jsonl", encoding="utf-8")]
    if args.sets:
        rows = [r for r in rows if r["set"] in args.sets]
    if args.limit:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"pairs_{s}.jsonl", "w", encoding="utf-8")
             for s in ("train", "val", "test", "test_designer")}
    fclean = open(out / "clean.jsonl", "w", encoding="utf-8")
    ffail = open(out / "failures.jsonl", "w", encoding="utf-8")
    seen = set()
    st = Counter()
    ops = Counter()
    toks = {"clean": [], "synthetic": [], "potrace": [], "vtracer": []}
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, res in enumerate(pool.imap_unordered(process, rows, chunksize=8), 1):
            if res["fail"]:
                st["failed"] += 1
                st["fail:" + res["fail"].split(":")[0].split(" ")[0]] += 1
                ffail.write(json.dumps({"id": res["row"]["id"], "reason": res["fail"]}) + "\n")
                continue
            c = res["clean"]
            key = (c["family"], c["svg"])
            if key in seen:  # e.g. an icon identical in two styles
                st["duplicate"] += 1
                continue
            seen.add(key)
            fclean.write(json.dumps(c) + "\n")
            st[f"clean:{c['split']}"] += 1
            st[f"clean_set:{c['set']}"] += 1
            st["canon_fallback"] += int(c["canon_fallback"])
            toks["clean"].append(c["tokens"])
            for p in res["pairs"]:
                files[c["split"]].write(json.dumps(p) + "\n")
                st[f"pairs:{c['split']}"] += 1
                st[f"pairs_src:{p['source']}"] += 1
                toks[p["source"]].append(p["tokens"])
                for o in p["ops"]:
                    ops[o.split("@")[0]] += 1
            if i % 500 == 0:
                el = time.time() - t0
                print(f"{i}/{len(rows)}  {el:.0f}s  ({el / i * (len(rows) - i):.0f}s left)", flush=True)
    for f in list(files.values()) + [fclean, ffail]:
        f.close()
    stats = {
        "args": vars(args), "seconds": round(time.time() - t0, 1), "counts": dict(st),
        "op_frequency": dict(ops), "tokens": {k: pct(v) for k, v in toks.items()},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats["counts"], indent=1))
    print("tokens:", json.dumps(stats["tokens"]))


if __name__ == "__main__":
    main()
