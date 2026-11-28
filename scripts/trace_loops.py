"""What is the model doing while it loops? Follow its copy pointer through the input.

    python scripts/trace_loops.py --ckpt runs/stage_c_mmsvg_ctrl/last.pt --npz data/tokens_inline/emoji/test_designer.npz \
        --pairs "fxemoji/wineglass#v1" "fxemoji/bullhorn#v0"

Greedy-decodes each pair, then runs the output back through the model (teacher-forced, which
gives the same distributions) to read, at every output token, where the copy pointer looks in
the input (the input token with most pointer attention) and how much the token is copied rather
than generated. For each output shape it prints its colour, length, segments, and which input
shapes the pointer read while writing it. If a loop re-reads the same input shape again and
again, the model has lost its place in the input; if it reads new input while repeating
itself, it is not copying at all.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svgclean.data import collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import CIRCLE, EOS, PATH, RECT, C, L, M, Vocab, Z, roles  # noqa: E402

SHAPE = (PATH, CIRCLE, RECT)


def shape_index(t):
    """Index of the shape each token belongs to (-1 before the first)."""
    out, k = [], -1
    for x in t:
        k += x in SHAPE
        out.append(k)
    return np.array(out)


def period(t, tail=400):
    """Smallest P such that the last ``tail`` tokens mostly repeat with period P (0 if none)."""
    t = np.array(t[-tail:])
    for P in range(2, len(t) // 2):
        if (t[P:] == t[:-P]).mean() > 0.9:
            return P
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--max-len", type=int, default=1536)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    vocab = Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    z = np.load(ROOT / args.npz)
    off, coff = z["src_off"], z["clean_off"]
    pid = {str(p): i for i, p in enumerate(z["pair_id"])}
    for p in args.pairs:
        i = pid[p]
        src = z["src_tok"][off[i]:off[i + 1]].tolist()
        c = z["pair_clean"][i]
        clean = z["clean_tok"][coff[c]:coff[c + 1]].tolist()
        sr = roles(src, vocab)
        b = collate([{"src": np.asarray(src), "src_role": np.asarray(sr), "tgt": np.asarray(src[:2]),
                      "tgt_role": np.asarray(sr[:2]), "pair_id": p, "source": ""}])
        s, srole = b["src"].to(dev), b["src_role"].to(dev)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model.generate(s, srole, vocab, max_len=args.max_len, count_limits=None, crawl_limit=None)[0]
            tin = torch.tensor([out[:-1]], device=dev)
            trole = torch.tensor([roles(out, vocab)[:-1]], device=dev)
            mem, keep = model.encode(s, srole)
            h = model.decode(tin, trole, mem, keep)
            with torch.autocast(device_type=dev.type, enabled=False):
                hf = h.float()
                q, k = model.ptr_q(hf), model.pointer_keys(mem).float()
                att = ((q @ k.transpose(1, 2)) / q.shape[-1] ** 0.5).masked_fill(~keep[:, None, :], float("-inf")).softmax(-1)[0]
                copy = torch.sigmoid(-model.gate(hf))[0, :, 0]
        ptr = att.argmax(-1).cpu().numpy()                    # input position read for output token t+1
        copy = copy.cpu().numpy()
        s_shape, o_shape = shape_index(src), shape_index(out)
        n_src_sh = int(s_shape.max()) + 1
        finished = out[-1] == EOS
        P = 0 if finished else period(out)
        print(f"\n== {p}: input {len(src)} tokens, {n_src_sh} shapes; clean {len(clean)} tokens, "
              f"{int(shape_index(clean).max()) + 1} shapes; output {len(out)} tokens, {int(o_shape.max()) + 1} shapes, "
              f"{'finished' if finished else 'NOT finished'}" + (f", repeats with period {P} tokens" if P else ""))
        if P:
            print(f"   repeating unit: {vocab_str(out[-P:], vocab)}")
        print(f"   {'out shape':>9s} {'tokens':>11s} {'segs':>5s} {'colour':>13s} {'copied':>6s}  input shapes read (pointer, by tokens)")
        for k in range(int(o_shape.max()) + 1):
            idx = np.where(o_shape == k)[0]
            idx = idx[idx >= 1]                                # token t is predicted at step t-1
            steps = idx - 1
            read = Counter(int(s_shape[ptr[j]]) for j in steps)
            col = out[idx[0] + 1:idx[0] + 4] if out[idx[0]] == PATH else []
            segs = sum(out[j] in (L, C) for j in idx)
            reads = ", ".join(f"{sh}:{n}" for sh, n in sorted(read.items(), key=lambda x: -x[1])[:4])
            print(f"   {k:9d} {idx[0]:5d}-{idx[-1]:5d} {segs:5d} {str([c - vocab.chan0 for c in col]):>13s} "
                  f"{copy[steps].mean():6.2f}  {reads}")
            if k >= 14 and o_shape.max() > 18:
                print(f"   ... {int(o_shape.max()) - k} more shapes")
                break
        # the input shape the pointer reads, token by token, over the last 300 output tokens
        tail = ptr[-300:]
        print(f"   pointer over the last 300 tokens: input positions {tail.min()}-{tail.max()} of {len(src)}, "
              f"input shapes {sorted(Counter(int(s_shape[x]) for x in tail).items())}")
        if not finished:
            # a runaway contour: does the pointer move forward, stand still or cycle?
            last = ptr[-200:]
            fwd = (np.diff(last) > 0).mean()
            back = (np.diff(last) < -20).sum()
            print(f"   last 200 steps: pointer moves forward on {fwd:.0%} of steps, jumps back >20 tokens {back} times")


def vocab_str(t, vocab):
    names = {PATH: "PATH", CIRCLE: "CIRCLE", RECT: "RECT", M: "M", L: "L", C: "C", Z: "Z", EOS: "EOS"}
    out = []
    for x in t[:60]:
        out.append(names.get(x, str(x - vocab.coord0) if x >= vocab.coord0 else f"#{x}"))
    return " ".join(out) + (" ..." if len(t) > 60 else "")


if __name__ == "__main__":
    main()
