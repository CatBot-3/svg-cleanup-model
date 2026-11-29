"""Greedy / sampled decoding with the exported ONNX graphs (reference for the JavaScript demo).

    python scripts/onnx_generate.py export/onnx export/stage_c_more_weights.pt --check 20

Mirrors Seq2Seq.generate for batch size 1 (no count head, no crawl guard): grammar-masked steps, the copy
distribution mixed outside the graph, shape numbers as in training. --check compares the tokens with PyTorch's
generate on emoji test inputs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.tokenizer import BOS, CIRCLE, EOS, PAD, PATH, RECT, Grammar, Vocab, roles  # noqa: E402


class OnnxCleaner:
    def __init__(self, onnx_dir, vocab: Vocab, providers=("CPUExecutionProvider",)):
        d = Path(onnx_dir)
        so = ort.SessionOptions()
        self.enc = ort.InferenceSession(str(d / "encoder.onnx"), so, providers=list(providers))
        self.dec = ort.InferenceSession(str(d / "decoder.onnx"), so, providers=list(providers))
        self.v = vocab
        self.n_layers = sum(1 for i in self.dec.get_inputs() if i.name.startswith("past_k"))
        self.heads = self.dec.get_inputs()[-1].shape[1]
        self.dh = self.dec.get_inputs()[-1].shape[3]

    def generate(self, src_tokens, max_len=1536, temperature=0.0, top_p=1.0, rng=None):
        v = self.v
        src = np.array([src_tokens], dtype=np.int64)
        rl = np.array([roles(src_tokens, v)], dtype=np.int64)
        enc = self.enc.run(None, {"src": src, "src_role": rl})
        ptr_k, cross = enc[0], enc[1:]
        S = src.shape[1]
        feeds = {"ptr_k": ptr_k}
        for i in range(self.n_layers):
            feeds[f"cross_k{i}"], feeds[f"cross_v{i}"] = cross[2 * i], cross[2 * i + 1]
            feeds[f"past_k{i}"] = np.zeros((1, self.heads, 0, self.dh), np.float32)
            feeds[f"past_v{i}"] = np.zeros((1, self.heads, 0, self.dh), np.float32)
        g = Grammar(v)
        out = [BOS]
        role = g.step(BOS)
        cur, n_shape = BOS, 0
        src_ids = src[0]
        for pos in range(max_len - 1):
            feeds.update(token=np.array([[cur]], np.int64), role=np.array([[role]], np.int64),
                         shape_id=np.array([[max(0, n_shape - 1)]], np.int64), pos=np.array(pos, np.int64))
            res = self.dec.run(None, feeds)
            logp_vocab, att, gate = res[0][0], res[1][0], float(res[2][0, 0])
            for i in range(self.n_layers):
                feeds[f"past_k{i}"], feeds[f"past_v{i}"] = res[3 + 2 * i], res[4 + 2 * i]
            p_copy = np.zeros_like(logp_vocab)
            np.add.at(p_copy, src_ids, att)
            ls = -math.log1p(math.exp(-gate)) if gate > -30 else gate       # log sigmoid(g)
            lns = -math.log1p(math.exp(gate)) if gate < 30 else -gate       # log sigmoid(-g)
            logits = np.logaddexp(ls + logp_vocab, lns + np.log(np.maximum(p_copy, 1e-30)))
            mask = np.full_like(logits, -np.inf)
            for lo, hi in g.allowed():
                mask[lo:hi + 1] = 0.0
            z = logits + mask
            if temperature <= 0:
                t = int(np.argmax(z))
            else:
                p = np.exp((z - z.max()) / temperature)
                p /= p.sum()
                order = np.argsort(-p)
                cum = np.cumsum(p[order])
                keep = order[(cum - p[order]) <= top_p]
                q = np.zeros_like(p)
                q[keep] = p[keep]
                q /= q.sum()
                t = int(rng.choice(len(q), p=q))
            role = g.step(t)
            out.append(t)
            n_shape += t in (PATH, CIRCLE, RECT)
            cur = t
            if g.done:
                break
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_dir")
    ap.add_argument("weights")
    ap.add_argument("--check", type=int, default=10)
    ap.add_argument("--pairs", default="data/processed_emoji/pairs_test.jsonl")
    a = ap.parse_args()
    import torch
    from svgclean.model import ModelConfig, Seq2Seq
    from svgclean.normalize import normalize
    from svgclean.tokenizer import encode
    ck = torch.load(a.weights, map_location="cpu")
    v = Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    oc = OnnxCleaner(a.onnx_dir, v)
    rows = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
    rows = [r for r in rows if r["tokens"] <= 400][:: max(1, len(rows) // 400)][: a.check]
    same = 0
    for r in rows:
        toks = encode(normalize(r["svg"]), v)
        t0 = time.time()
        ref = model.generate(torch.tensor([toks]), torch.tensor([roles(toks, v)]), v, max_len=1536)[0]
        t1 = time.time()
        got = oc.generate(toks)
        t2 = time.time()
        same += ref == got
        print(f"{r['pair_id']:55s} src {len(toks):4d} out {len(ref):4d}/{len(got):4d} "
              f"{'same' if ref == got else 'DIFF'}  torch {t1 - t0:.1f}s onnx {t2 - t1:.1f}s")
    print(f"{same}/{len(rows)} identical")


if __name__ == "__main__":
    main()
