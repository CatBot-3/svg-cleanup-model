"""How often would the count head's decoding caps cut off a correct output? Calibrate them on val.

    python scripts/calibrate_counts.py --ckpt runs/stage_c_mmsvg_fix/last.pt --n 3000

For each validation pair it compares the clean target's shapes, contours and length with the count
head's prediction, and prints, for several (factor, add) settings, the share of targets that would
exceed the cap (and so could not be written in full), by source. A cap that cuts off more than a
fraction of a percent of correct outputs costs more than the runaway outputs it stops.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train import make_dataset  # noqa: E402
from svgclean.data import collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import Vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    cfg, vocab = ck["config"], Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    ds = make_dataset(cfg, "val", vocab=vocab)
    idx = np.random.default_rng(0).choice(len(ds), min(args.n, len(ds)), replace=False)
    true, pred, src = [], [], []
    for b0 in range(0, len(idx), args.batch):
        items = [ds[int(i)] for i in idx[b0:b0 + args.batch]]
        b = collate(items)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            mem, keep = model.encode(b["src"].to(dev), b["src_role"].to(dev))
            p = torch.expm1(model.predict_counts(mem, keep).clamp_min(0)).float().cpu()
        true.append(b["counts"]); pred.append(p); src += [it["source"] for it in items]
    true, pred, src = torch.cat(true).numpy(), torch.cat(pred).numpy(), np.array(src)
    names = ["shapes", "contours", "tokens"]
    for j, nm in enumerate(names):
        err = np.abs(np.log1p(pred[:, j]) - np.log1p(true[:, j]))
        print(f"{nm:9s} median |log error| {np.median(err):.3f}  (x{np.exp(np.median(err)):.2f}), "
              f"p95 x{np.exp(np.percentile(err, 95)):.2f}")
    print(f"\nshare of {len(true)} val targets over the cap (factor * predicted + add):")
    for f, a in ((1.25, 2), (1.5, 3), (2.0, 3), (2.0, 8), (3.0, 8)):
        row = []
        for s in sorted(set(src)) + ["all"]:
            m = np.ones(len(src), bool) if s == "all" else src == s
            over_s = (true[m, 0] > np.ceil(pred[m, 0] * f + a)).mean()
            over_c = (true[m, 1] > np.ceil(pred[m, 1] * f + a)).mean()
            row.append(f"{s} {over_s:.1%}/{over_c:.1%}")
        print(f"  shapes/contours f={f} a={a}: " + ", ".join(row))
    for f, a in ((1.25, 64), (1.5, 64), (2.0, 64), (2.0, 128)):
        over = true[:, 2] > np.ceil(pred[:, 2] * f + a)
        print(f"  length f={f} a={a}: {over.mean():.1%} over")


if __name__ == "__main__":
    main()
