"""Add flat illustrations from MMSVG-Illustration (OmniSVG) to data/raw, for research and demo use.

    python scripts/fetch_mmsvg.py --parquet data/raw_mmsvg/*.parquet --limit 20000

MMSVG-Illustration (huggingface.co/datasets/OmniSVG/MMSVG-Illustration, CC BY-NC-SA 4.0:
non-commercial only) holds about 255,000 illustrations, already resized to 200 x 200 and
simplified with picosvg. Download the parquet shards first (about 490 MB and 10,000 rows
each; only the id and svg columns are read here).

Kept: drawings with plain fills only (no gradients, masks, strokes, images or text) that
normalize like any other set and whose clean token sequence (inline colours) fits
--max-tgt-len. Each becomes data/raw/mmsvg/<id>.svg plus a manifest row with domain
"illustration", which build_dataset.py traces with VTracer like emoji. Every drawing is its
own family, so the split is a hash of its id. These SVGs went through picosvg, so their
construction is machine-made rather than a designer's own, as with OpenMoji.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

UNSUPPORTED = re.compile(r"<(linearGradient|radialGradient|mask|pattern|image|text|filter|use)\b|"
                         r"stroke=\"(?!none)|stroke:|url\(#", re.I)
MAX_TGT = 1536


def check(item):
    """(id, svg, token length) for a drawing the pipeline can take, else (id, None, reason)."""
    from svgclean.normalize import normalize_svg
    from svgclean.tokenizer import TokenizeError, Vocab, encode
    sid, svg = item
    if UNSUPPORTED.search(svg):
        return sid, None, "unsupported"
    try:
        doc, _ = normalize_svg(svg)
        n = len(encode(doc, Vocab(inline_color=True)))
    except TokenizeError:
        return sid, None, "tokenize"
    except Exception:  # noqa: BLE001
        return sid, None, "normalize"
    if n > MAX_TGT:
        return sid, None, "too_long"
    return sid, svg, n


def main():
    global MAX_TGT
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--limit", type=int, default=20000, help="drawings to keep at most")
    ap.add_argument("--max-tgt-len", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set-name", default="mmsvg",
                    help="manifest set and folder name; a second batch of shards goes in its own set "
                         "(e.g. mmsvg2) so the first set and its test pairs stay as they are")
    ap.add_argument("--exclude-set", nargs="*", default=[],
                    help="sets whose drawing ids are skipped (no drawing in two sets)")
    args = ap.parse_args()
    MAX_TGT = args.max_tgt_len
    import pyarrow.parquet as pq

    files = sorted(f for p in args.parquet for f in glob.glob(p))
    items = []
    for f in files:
        t = pq.read_table(f, columns=["id", "svg"])
        items += list(zip(t.column("id").to_pylist(), t.column("svg").to_pylist()))
    random.Random(args.seed).shuffle(items)
    out = Path(args.out)
    manifest = out / "manifest.jsonl"
    old = [json.loads(l) for l in open(manifest, encoding="utf-8")] if manifest.exists() else []
    seen = {r["name"] for r in old if r["set"] in args.exclude_set}
    items = [it for it in items if it[0] not in seen]
    print(f"{len(items)} drawings in {len(files)} shard(s)", flush=True)

    d = out / args.set_name
    d.mkdir(parents=True, exist_ok=True)
    kept, reasons, lens = [], {}, []
    with Pool(args.workers) as pool:
        for sid, svg, r in pool.imap_unordered(check, items, chunksize=32):
            if svg is None:
                reasons[r] = reasons.get(r, 0) + 1
                continue
            if len(kept) < args.limit:
                (d / f"{sid}.svg").write_text(svg, encoding="utf-8")
                kept.append({"id": f"{args.set_name}/{sid}", "set": args.set_name, "domain": "illustration",
                             "style": "", "name": sid, "variant": "", "family": f"mmsvg:{sid}",
                             "path": f"{args.set_name}/{sid}.svg",
                             "license": "CC-BY-NC-SA-4.0", "source": "OmniSVG/MMSVG-Illustration",
                             "holdout": False})
                lens.append(r)
    rows = [r for r in old if r["set"] != args.set_name] + kept
    with open(manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lens.sort()
    print(f"kept {len(kept)} of {len(items)}; rejected {reasons}; clean tokens p50 "
          f"{lens[len(lens) // 2] if lens else 0}, p90 {lens[int(len(lens) * 0.9)] if lens else 0}; "
          f"wrote {len(rows)} rows to {manifest}")


if __name__ == "__main__":
    main()
