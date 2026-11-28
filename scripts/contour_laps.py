"""Does a contour that never closes go round the same outline again? Count its laps.

    python scripts/contour_laps.py --ckpt runs/stage_c_mmsvg_ctrl/last.pt --npz data/tokens_inline/emoji/test_designer.npz \
        --pairs "fxemoji/pigside#v0"

For every contour in the greedy output: segments, how often the pen comes back within --tol grid
units of the contour's start point (a lap) before the contour ends, and the share of segment end
points that are within --tol of an earlier end point of the same contour (retracing).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svgclean.data import collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import C, EOS, L, M, Vocab, Z, roles  # noqa: E402


def contours(t, vocab):
    """(start point, [segment end points], closed) per contour, coordinates in grid units."""
    out, i = [], 0
    val = lambda x: x - vocab.coord0  # noqa: E731
    while i < len(t):
        if t[i] == M:
            if i + 2 >= len(t):                 # output cut off right after M
                break
            start, ends, i = (val(t[i + 1]), val(t[i + 2])), [], i + 3
            closed = False
            while i < len(t):
                if t[i] == L:
                    ends.append((val(t[i + 1]), val(t[i + 2]))) if i + 2 < len(t) else None
                    i += 3
                elif t[i] == C:
                    ends.append((val(t[i + 5]), val(t[i + 6]))) if i + 6 < len(t) else None
                    i += 7
                else:
                    closed = t[i] == Z
                    break
            out.append((start, ends, closed))
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--tol", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    vocab = Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    z = np.load(ROOT / args.npz)
    off = z["src_off"]
    pid = {str(p): i for i, p in enumerate(z["pair_id"])}
    for p in args.pairs:
        i = pid[p]
        src = z["src_tok"][off[i]:off[i + 1]].tolist()
        sr = roles(src, vocab)
        b = collate([{"src": np.asarray(src), "src_role": np.asarray(sr), "tgt": np.asarray(src[:2]),
                      "tgt_role": np.asarray(sr[:2]), "pair_id": p, "source": ""}])
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model.generate(b["src"].to(dev), b["src_role"].to(dev), vocab, max_len=1536, count_limits=None, crawl_limit=None)[0]
        print(f"== {p}: {'finished' if out[-1] == EOS else 'NOT finished'}, {len(out)} tokens")
        for k, (st, ends, closed) in enumerate(contours(out, vocab)):
            e = np.array(ends) if ends else np.zeros((0, 2))
            near_start = np.abs(e - np.array(st)).max(1) <= args.tol if len(e) else np.zeros(0, bool)
            laps = int((near_start[1:] & ~near_start[:-1]).sum()) if len(e) > 1 else 0
            retrace = 0
            for j in range(1, len(e)):
                if (np.abs(e[:j] - e[j]).max(1) <= args.tol).any():
                    retrace += 1
            first_back = int(np.argmax(near_start)) if near_start.any() else -1
            print(f"   contour {k}: {len(e)} segments, {'closed' if closed else 'OPEN'}, start {st}, "
                  f"back at start {laps} times (first after segment {first_back}), "
                  f"{retrace / max(1, len(e) - 1):.0%} of end points retrace earlier ones")


if __name__ == "__main__":
    main()
