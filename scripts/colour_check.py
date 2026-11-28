"""Where do a model's colour errors come from? A breakdown over multi-colour test drawings.

    python scripts/colour_check.py --ckpt runs/stage_c_emoji_flat_warm/last.pt --dirs data/tokens/emoji
    python scripts/colour_check.py --ckpt runs/stage_c_emoji_flat_inline/last.pt --dirs data/tokens_inline/emoji

Decodes N test pairs greedily (the same pairs for any checkpoint: chosen by seed
among pair ids, so token files in either layout give the same drawings) and
sorts each multi-colour output into
  right colours, right places   every clean colour has a match in the output and back, and colour IoU >= 0.95
  right colours, wrong places   the colours match, colour IoU < 0.95
  wrong colour set              a colour missing, extra or merged
Two colours match when no channel differs by more than render.COLOR_TOL, the
same tolerance the colour IoU uses, because the mess itself shifts colours by a
few levels (palette fragmentation, tracer quantization) and such a shift is
invisible. Matching outputs that are not exact are counted separately.

For outputs with matching colours it also says whether the colours appear in
the input's order of first use or the clean target's. Outputs with a wrong
colour set are split by cause (one output can have several):
  input lacks a clean colour   no input colour matches some clean colour, so copying cannot succeed
  dropped a colour             a clean colour that the input has is missing from the output
  invented a colour            an output colour matches no input colour
Each category is also counted per mess source.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svgclean.data import DataFilter, PairDataset, check_layout, collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.render import COLOR_TOL, compare  # noqa: E402
from svgclean.tokenizer import Vocab, decode  # noqa: E402

TOL = int(COLOR_TOL * 255)
SHAPE_OK = 0.97   # shape IoU at or above which the geometry counts as right (the training pairs' bar)


def order(doc):
    out = []
    for s in doc.shapes:
        if s.fill not in out:
            out.append(s.fill)
    return out


def rgb(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def near(a, b):
    return max(abs(x - y) for x, y in zip(rgb(a), rgb(b))) <= TOL


def unmatched(xs, ys):
    """Colours of xs with no colour of ys within the tolerance."""
    return [x for x in xs if not any(near(x, y) for y in ys)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dirs", nargs="*", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda")
    vocab = Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).cuda().eval()
    model.load_state_dict(ck["model"])
    d = ck["config"]["data"]
    ds = PairDataset([str(ROOT / x) for x in args.dirs], args.split, DataFilter(max_src_len=d["max_src_len"],
                                                                                max_tgt_len=10 ** 6))
    check_layout(ds, vocab)
    ids = sorted(str(ds.parts[p]["pair_id"][i]) for p, i, _, _ in ds.index)
    where = {str(ds.parts[p]["pair_id"][i]): k for k, (p, i, _, _) in enumerate(ds.index)}
    pick = random.Random(args.seed).sample(ids, min(args.n, len(ids)))
    idx = sorted((where[p] for p in pick), key=lambda k: ds.src_lens[k])
    cat, ordr, why, by_src, wrong_places = Counter(), Counter(), Counter(), Counter(), Counter()
    wrong_places_iou = []
    near_not_exact = 0
    for b0 in range(0, len(idx), 12):
        items = [ds[k] for k in idx[b0:b0 + 12]]
        b = collate(items)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model.generate(b["src"].cuda(), b["src_role"].cuda(), vocab,
                                  max_len=max(len(it["tgt"]) for it in items) + 64)
        for it, o in zip(items, outs):
            m, c, out = decode(it["src"], vocab), decode(it["tgt"], vocab), decode(o, vocab)
            if not out.shapes:
                cat["empty output"] += 1
                continue
            if len(order(c)) < 2:
                cat["one colour (skipped)"] += 1
                continue
            cs, ms, os_ = order(c), order(m), order(out)
            same = not unmatched(cs, os_) and not unmatched(os_, cs)
            near_not_exact += same and set(cs) != set(os_)
            sc = compare(out, c, 256)
            ci = sc["color_iou"]
            label = ("right colours, right places" if same and ci >= 0.95 else
                     "right colours, wrong places" if same else "wrong colour set")
            cat[label] += 1
            by_src[(it["source"], label)] += 1
            if label == "right colours, wrong places":
                # colour IoU also drops when the geometry is off, so split by shape IoU:
                # shapes right but colour IoU low means colours really sit on the wrong shapes
                wrong_places[f"shape IoU >= {SHAPE_OK}" if sc["iou"] >= SHAPE_OK else f"shape IoU < {SHAPE_OK}"] += 1
                wrong_places_iou.append((round(sc["iou"], 3), round(ci, 3)))
            if not same:
                in_input = [x for x in cs if not unmatched([x], ms)]
                why["input lacks a clean colour"] += len(in_input) < len(cs)
                why["dropped a colour"] += bool(unmatched(in_input, os_))
                why["invented a colour"] += bool(unmatched(os_, ms))
            else:
                # order of first use, each output colour mapped to its nearest input / clean colour
                def as_seen(ref):
                    seq = []
                    for x in os_:
                        y = min(ref, key=lambda r: max(abs(p - q) for p, q in zip(rgb(x), rgb(r))))
                        if y not in seq:
                            seq.append(y)
                    return seq
                in_order = [x for x in ms if x in set(as_seen(ms))]
                ordr["input's order" if as_seen(ms) == in_order else
                     "clean order" if as_seen(cs) == cs else "other order"] += 1
    multi = sum(v for k, v in cat.items() if k.startswith(("right", "wrong")))
    print(f"{ck['config'].get('name')} step {ck['step']}, {len(idx)} {args.split} pairs, {multi} multi-colour outputs"
          f" (colours match within {TOL}/255 per channel)")
    for k, v in cat.most_common():
        share = f" ({v / multi:.0%} of multi-colour)" if k.startswith(("right", "wrong")) and multi else ""
        print(f"  {k}: {v}{share}")
    print(f"  right colours, wrong places, by shape IoU: {dict(wrong_places)}")
    print(f"    (shape IoU, colour IoU) of each: {sorted(wrong_places_iou, reverse=True)}")
    print(f"  matching but not exact colours: {near_not_exact}")
    print("  colour order of matching outputs:", dict(ordr))
    print("  wrong colour set, by cause:", dict(why))
    for src in sorted({s for s, _ in by_src}):
        row = {lab: by_src[(src, lab)] for lab in ("right colours, right places", "right colours, wrong places",
                                                    "wrong colour set")}
        print(f"  {src}: {row}")


if __name__ == "__main__":
    main()
