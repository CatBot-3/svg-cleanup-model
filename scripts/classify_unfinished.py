"""Sort a model's unfinished outputs by kind of loop, from eval_model.py rows.

    python scripts/classify_unfinished.py --ckpt runs/stage_c_cov/last.pt \
        --set data/tokens_inline/emoji/test_designer.npz:results/eval/stage_c_cov_test_designer_last_designer/rows.csv

Re-decodes (greedy, no caps) every pair the rows mark unfinished and sorts it:
  crawl                      an open contour whose last segments each move the pen <= 1 grid unit
  repeats whole shapes       16-token windows mostly repeated and more than 8 shapes
  repeats segments in a shape  mostly repeated, few shapes
  other                      long, not repeating
  finished on re-run         batched and single decoding differ slightly in bf16
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from contour_laps import contours  # noqa: E402
from svgclean.data import collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import CIRCLE, EOS, PATH, RECT, Vocab, roles  # noqa: E402


def repeat_share(t, n=16):
    seen, rep = set(), 0
    for i in range(len(t) - n + 1):
        w = tuple(t[i:i + n])
        rep += w in seen
        seen.add(w)
    return rep / max(1, len(t) - n + 1)


def kind(out, vocab):
    if out[-1] == EOS:
        return "finished on re-run"
    cs = contours(out, vocab)
    st, ends, closed = cs[-1] if cs else ((0, 0), [], True)
    if not closed and len(ends) >= 10:
        e = np.array(ends[-40:])
        if np.median(np.abs(np.diff(e, axis=0)).max(1)) <= 1.0:
            return "crawl"
    nsh = sum(x in (PATH, CIRCLE, RECT) for x in out)
    if repeat_share(out) > 0.5:
        return "repeats whole shapes" if nsh > 8 else "repeats segments in a shape"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", nargs="+", required=True, help="tokens.npz:rows.csv")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    vocab = Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    total = Counter()
    for spec in args.set:
        npz, rows = spec.split(":", 1)
        z = np.load(ROOT / npz)
        off = z["src_off"]
        pid = {str(p): i for i, p in enumerate(z["pair_id"])}
        rs = [r for r in csv.DictReader(open(ROOT / rows, encoding="utf-8"))
              if r["method"] == "model" and float(r["finished"] or 0) != 1]
        kinds, ex = Counter(), {}
        for r in rs:
            i = pid[r["pair_id"]]
            s = z["src_tok"][off[i]:off[i + 1]].tolist()
            ro = roles(s, vocab)
            b = collate([{"src": np.asarray(s), "src_role": np.asarray(ro), "tgt": np.asarray(s[:2]),
                          "tgt_role": np.asarray(ro[:2]), "pair_id": "x", "source": ""}])
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model.generate(b["src"].to(dev), b["src_role"].to(dev), vocab, max_len=1536,
                                     count_limits=None, crawl_limit=None)[0]
            k = kind(out, vocab)
            kinds[k] += 1
            ex.setdefault(k, r["pair_id"])
        total.update(kinds)
        print(f"{npz}: {len(rs)} unfinished: {dict(kinds)}", flush=True)
        print(f"   e.g. {ex}", flush=True)
    print(f"all: {dict(total)}")


if __name__ == "__main__":
    main()
