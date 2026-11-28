"""Turn a processed dataset (clean.jsonl + pairs_*.jsonl) into token arrays for training.

    python scripts/tokenize_dataset.py --processed data/processed --out data/tokens/icons
    python scripts/tokenize_dataset.py --processed data/processed_emoji --out data/tokens/emoji
    python scripts/tokenize_dataset.py --processed data/processed --out data/tokens/material --sets material-symbols

Writes one .npz per split with flat int16 token arrays, int8 role arrays and
offsets, so a training step slices sequences instead of parsing SVG text:

  clean_tok, clean_role, clean_off      every clean target of the split
  clean_id, clean_set, clean_domain, clean_elements
  src_tok, src_role, src_off             every messy input of the split
  pair_clean                             index of each pair's clean target
  pair_id, pair_source                   synthetic / potrace / vtracer / identity

Extra traces from add_traces.py (<processed>/traces_<split>.jsonl) are read
along with the split's pairs. The train split also gets one identity pair per clean drawing (input = target),
so the model learns to leave an already clean SVG alone instead of rewriting it.
Pairs that do not fit the vocabulary (a coordinate beyond the grid margin, more
palette colours than allowed) are skipped and counted; they are rare.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.splits import effective_family
from svgclean.doc import from_svg  # noqa: E402
from svgclean.tokenizer import TokenizeError, Vocab, encode, roles  # noqa: E402

VOCAB = Vocab()


def init(inline: bool):
    """Pool initializer: workers are spawned processes, so the layout is set in each of them."""
    global VOCAB
    VOCAB = Vocab(inline_color=inline)


SPLITS = ("train", "val", "test", "test_designer")


def tok(svg: str):
    """(tokens, roles, error, number of elements)."""
    try:
        doc = from_svg(svg)
        t = encode(doc, VOCAB)
        return t, roles(t, VOCAB), None, len(doc.shapes)
    except (TokenizeError, ValueError, KeyError) as e:
        return None, None, type(e).__name__ + ": " + str(e)[:80], 0


def pack(seqs):
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    flat = np.fromiter((x for s in seqs for x in s), dtype=np.int64, count=int(off[-1]))
    return flat, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-identity", action="store_true")
    ap.add_argument("--sets", nargs="*", default=None, help="keep only these sets (default: all)")
    ap.add_argument("--inline-color", action="store_true",
                    help="colour on each shape instead of a palette header (tokenizer docstring)")
    args = ap.parse_args()
    init(args.inline_color)
    proc, out = Path(args.processed), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean_rows = [json.loads(l) for l in open(proc / "clean.jsonl", encoding="utf-8")]
    if args.sets:
        clean_rows = [r for r in clean_rows if r["set"] in args.sets]
    kept_ids = {r["id"] for r in clean_rows}
    stats = {"vocab_size": VOCAB.size, "grid": VOCAB.grid, "margin": VOCAB.margin,
             "max_colors": VOCAB.max_colors, "layout": VOCAB.layout, "splits": {}}
    with Pool(args.workers, initializer=init, initargs=(args.inline_color,)) as pool:
        clean_tok = pool.map(tok, [r["svg"] for r in clean_rows], chunksize=64)
        for split in SPLITS:
            f = proc / f"pairs_{split}.jsonl"
            if not f.exists():
                continue
            skipped = Counter()
            idx = [i for i, r in enumerate(clean_rows) if r["split"] == split and clean_tok[i][0] is not None]
            skipped["clean_unfit"] = sum(1 for i, r in enumerate(clean_rows)
                                         if r["split"] == split and clean_tok[i][0] is None)
            local = {clean_rows[i]["id"]: k for k, i in enumerate(idx)}
            pairs = [p for p in map(json.loads, open(f, encoding="utf-8")) if p["clean_id"] in kept_ids]
            extra = proc / f"traces_{split}.jsonl"  # add_traces.py: more potrace copies per icon
            if extra.exists():
                pairs += [p for p in map(json.loads, open(extra, encoding="utf-8")) if p["clean_id"] in kept_ids]
            ptok = pool.map(tok, [p["svg"] for p in pairs], chunksize=64)
            src, srole, pclean, pid, psrc = [], [], [], [], []
            for p, (t, r, err, _) in zip(pairs, ptok):
                if p["clean_id"] not in local:
                    skipped["target_unfit"] += 1
                    continue
                if t is None:
                    skipped[err.split(":")[0]] += 1
                    continue
                src.append(t); srole.append(r); pclean.append(local[p["clean_id"]])
                pid.append(p["pair_id"]); psrc.append(p["source"])
            if split == "train" and not args.no_identity:
                for k, i in enumerate(idx):
                    src.append(clean_tok[i][0]); srole.append(clean_tok[i][1]); pclean.append(k)
                    pid.append(clean_rows[i]["id"] + "#id"); psrc.append("identity")
            ct, co = pack([clean_tok[i][0] for i in idx])
            cr, _ = pack([clean_tok[i][1] for i in idx])
            st, so = pack(src)
            sr, _ = pack(srole)
            np.savez(out / f"{split}.npz",
                     clean_tok=ct.astype(np.int16), clean_role=cr.astype(np.int8), clean_off=co,
                     clean_id=np.array([clean_rows[i]["id"] for i in idx]),
                     clean_family=np.array([effective_family(clean_rows[i]) for i in idx]),
                     clean_set=np.array([clean_rows[i]["set"] for i in idx]),
                     clean_domain=np.array([clean_rows[i].get("domain", "icon") for i in idx]),
                     clean_elements=np.array([clean_tok[i][3] for i in idx], np.int16),
                     src_tok=st.astype(np.int16), src_role=sr.astype(np.int8), src_off=so,
                     pair_clean=np.array(pclean, np.int32), pair_id=np.array(pid),
                     pair_source=np.array(psrc), layout=np.array(VOCAB.layout))
            sl = np.diff(so)
            tl = np.diff(co)[np.array(pclean, np.int64)] if len(pclean) else np.zeros(0)
            cover = {str(c): float(np.mean((sl <= c) & (tl <= c))) for c in (512, 768, 1024, 1536, 2048, 4096)}
            stats["splits"][split] = {
                "clean": len(idx), "pairs": len(src), "by_source": dict(Counter(psrc)),
                "skipped": dict(skipped),
                "src_len": {f"p{q}": int(np.percentile(sl, q)) for q in (50, 90, 99)} if len(sl) else {},
                "tgt_len": {f"p{q}": int(np.percentile(tl, q)) for q in (50, 90, 99)} if len(tl) else {},
                "pairs_fitting_len": cover,
            }
            print(split, json.dumps(stats["splits"][split]), flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
