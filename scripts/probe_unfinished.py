"""Why does greedy decoding run out of room? Re-decode the pairs whose output never finished.

    python scripts/probe_unfinished.py --ckpt runs/stage_c_mmsvg/last.pt \
        --set data/tokens_inline/emoji:test_designer:results/eval/stage_c_mmsvg_test_designer_last_designer/rows.csv

For each traced pair the eval marked unfinished, prints input / clean / output length in tokens,
shapes and contours (M tokens) in each, and how repetitive the output is: the share of its
16-token windows that already appeared earlier in the output, and the position of the first such
repeat. A model that loops repeats itself; a model that only copies too much of a long input does not.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svgclean.data import collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import CIRCLE, EOS, M, PATH, RECT, Vocab, roles  # noqa: E402


def stats(t):
    shapes = sum(1 for x in t if x in (PATH, CIRCLE, RECT))
    return len(t), shapes, sum(1 for x in t if x == M)


def repeats(t, n=16):
    seen, rep, first = set(), 0, None
    for i in range(len(t) - n + 1):
        w = tuple(t[i:i + n])
        if w in seen:
            rep += 1
            first = i if first is None else first
        seen.add(w)
    return rep / max(1, len(t) - n + 1), first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", nargs="+", required=True, help="token_dir:split:rows.csv")
    ap.add_argument("--source", default="vtracer")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    vocab = Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    max_len = ck["config"]["data"]["max_tgt_len"]
    for spec in args.set:
        d, split, rows = spec.split(":", 2)
        z = np.load(ROOT / d / f"{split}.npz")
        off, coff = z["src_off"], z["clean_off"]
        pid = {str(p): i for i, p in enumerate(z["pair_id"])}
        rs = [r for r in csv.DictReader(open(ROOT / rows, encoding="utf-8"))
              if r["method"] == "model" and r["source"] == args.source]
        unf = [r["pair_id"] for r in rs if float(r["finished"] or 0) != 1]
        print(f"== {d}:{split}: {len(unf)} unfinished of {len(rs)} {args.source} pairs")
        print(f"  {'pair':48s} {'in tok/sh/M':>15s} {'clean':>15s} {'out':>15s} {'repeat':>7s} {'first rep':>9s}")
        agg = []
        for p in unf:
            i = pid[p]
            src = z["src_tok"][off[i]:off[i + 1]].tolist()
            c = z["pair_clean"][i]
            clean = z["clean_tok"][coff[c]:coff[c + 1]].tolist()
            b = collate([{"src": np.asarray(src), "src_role": np.asarray(roles(src, vocab)), "tgt": np.asarray(src[:2]),
                          "tgt_role": np.asarray(roles(src, vocab)[:2]), "pair_id": p, "source": ""}])
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model.generate(b["src"].to(dev), b["src_role"].to(dev), vocab, max_len=max_len, count_limits=None, crawl_limit=None)[0]
            r, first = repeats(out)
            si, sc, so = stats(src), stats(clean), stats(out)
            agg.append((si, sc, so, r, out[-1] == EOS))
            f = lambda s: f"{s[0]}/{s[1]}/{s[2]}"  # noqa: E731
            print(f"  {p[:48]:48s} {f(si):>15s} {f(sc):>15s} {f(so):>15s} {r:7.0%} {str(first):>9s}")
        if agg:
            md = lambda k, j: int(np.median([a[k][j] for a in agg]))  # noqa: E731
            print(f"  median: input {md(0,0)} tok {md(0,1)} shapes {md(0,2)} contours; clean {md(1,0)}/{md(1,1)}/{md(1,2)}; "
                  f"output {md(2,0)}/{md(2,1)}/{md(2,2)}; repeat {np.median([a[3] for a in agg]):.0%}; "
                  f"finished now {sum(a[4] for a in agg)}")


if __name__ == "__main__":
    main()
