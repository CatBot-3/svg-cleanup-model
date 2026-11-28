"""Teacher-forced loss and accuracy of a checkpoint, by split and by mess source.

    python scripts/loss_by_source.py --ckpt runs/stage_a_single_path_v2/last.pt --n 2000

Answers "memorising, underfitting, or something else?" with three comparisons:
  * train vs val on the same source: a large gap means the model memorised
    the training pairs (more data or regularisation helps, more parameters do not);
  * a high loss on both: the model cannot fit the task (more capacity or more
    training helps);
  * low teacher-forced error but bad free-running outputs: errors compound
    during decoding (exposure bias), which a render check or reranking addresses.
Uses the stored pairs and the checkpoint's own data filter. ``seq_ok`` is the
share of targets the model gets entirely right when every earlier token is given.
``within1/2/4`` count a coordinate as right when it misses the designer's value by at
most 1, 2 or 4 grid units (of 256): a trace blurs exact coordinates, so on traced
input exact-match accuracy understates how close the model is.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.splits import policy_for
from svgclean.data import DataFilter, PairDataset, check_layout, collate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import PAD, Vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--n", type=int, default=2000, help="pairs per split and source")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dirs", nargs="*", default=None, help="token directories instead of the checkpoint's")
    ap.add_argument("--sources", nargs="*", default=["synthetic", "potrace", "vtracer", "identity"])
    ap.add_argument("--length-bins", nargs="*", type=int, default=None, metavar="EDGE",
                    help="split each row by input length at these edges (e.g. 512 1024 1536), "
                         "sampling up to --n pairs per bin")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    cfg, vocab = ck["config"], Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    d = cfg["data"]
    print(f"{cfg.get('name')} step {ck['step']}")
    dirs = args.dirs or d.get("eval_dirs", d["dirs"])
    policy = policy_for(d, ROOT, dirs)
    edges = sorted(args.length_bins or [])
    names = ([f"<{edges[0]}"] + [f"{a}-{b}" for a, b in zip(edges, edges[1:])] + [f">={edges[-1]}"]) if edges else [""]

    def bin_of(n):
        return sum(n >= e for e in edges)

    by_len = "input len" if edges else ""
    print(f"{'split':6s} {'source':10s} {by_len:>10s} {'pairs':>6s} {'NLL':>6s} {'tok acc':>8s} {'coord acc':>9s} "
          f"{'within1':>7s} {'within2':>7s} {'within4':>7s} {'seq_ok':>7s} {'tgt len':>8s}")
    for split in args.splits:
        for source in args.sources:
            flt = DataFilter(sets=d.get("sets"), sources=[source], max_elements=d.get("max_elements"),
                             max_src_len=d["max_src_len"], max_tgt_len=d["max_tgt_len"])
            use_dirs = (args.dirs or d["dirs"]) if split == "train" else dirs
            ds = PairDataset([str(ROOT / x) for x in use_dirs], split, flt, split_policy=policy)
            check_layout(ds, vocab)
            if len(ds) == 0:
                continue
            rng = random.Random(0)
            if edges:   # up to n pairs from every length bin, so long inputs are not crowded out
                groups = defaultdict(list)
                for i in range(len(ds)):
                    groups[bin_of(int(ds.src_lens[i]))].append(i)
                idx = [i for g in sorted(groups) for i in rng.sample(groups[g], min(args.n, len(groups[g])))]
            else:
                idx = rng.sample(range(len(ds)), min(args.n, len(ds)))
            idx.sort(key=lambda i: ds.src_lens[i] + ds.tgt_lens[i])
            tot = defaultdict(lambda: defaultdict(float))
            for b0 in range(0, len(idx), args.batch):
                chunk = idx[b0:b0 + args.batch]
                b = collate([ds[i] for i in chunk])
                b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                     enabled=device.type == "cuda"):
                    logp = model(b["src"], b["src_role"], b["tgt_in"], b["tgt_role"])
                t = b["tgt_out"]
                m = t != PAD
                nll = -logp.gather(-1, t[..., None]).squeeze(-1)
                pred = logp.argmax(-1)
                right = (pred == t) & m
                coord = (t >= vocab.coord0) & m
                # coordinate tokens are ordered by value, so |pred - t| is the miss in grid units
                miss = (pred - t).abs()
                near = coord & (pred >= vocab.coord0)
                per = {"nll": (nll * m).sum(-1), "tok": m.sum(-1), "right": right.sum(-1),
                       "coord_right": (right & coord).sum(-1), "coord": coord.sum(-1),
                       "w1": (near & (miss <= 1)).sum(-1), "w2": (near & (miss <= 2)).sum(-1),
                       "w4": (near & (miss <= 4)).sum(-1),
                       "seq_ok": (right | ~m).all(-1)}
                per = {k: v.float().tolist() for k, v in per.items()}
                for j, i in enumerate(chunk):
                    acc = tot[bin_of(int(ds.src_lens[i]))]
                    for k, v in per.items():
                        acc[k] += v[j]
                    acc["seq"] += 1
            for g in sorted(tot):
                a = tot[g]
                print(f"{split:6s} {source:10s} {names[g]:>10s} {int(a['seq']):6d} {a['nll'] / a['tok']:6.3f} "
                      f"{a['right'] / a['tok']:8.3f} {a['coord_right'] / max(1, a['coord']):9.3f} "
                      f"{a['w1'] / max(1, a['coord']):7.3f} {a['w2'] / max(1, a['coord']):7.3f} "
                      f"{a['w4'] / max(1, a['coord']):7.3f} {a['seq_ok'] / a['seq']:7.3f} {a['tok'] / a['seq']:8.0f}", flush=True)


if __name__ == "__main__":
    main()
