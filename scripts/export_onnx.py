"""Export model 1 to ONNX for in-browser inference (the website demo).

    python scripts/export_onnx.py export/stage_c_more_weights.pt export/onnx

Writes two graphs that share no state:

  encoder.onnx   src (1, S) int64, src_role (1, S) int64
                 -> ptr_k (1, S, D), then per decoder layer the cross-attention keys and values (1, H, S, Dh)
  decoder.onnx   one decoding step: token, role, shape_id (1, 1) int64, pos () int64, ptr_k, the cross keys and
                 values, and the self-attention cache (1, H, P, Dh) per layer
                 -> log p_vocab (1, V), pointer attention (1, S), gate logit (1, 1), and the cache with one more step

The caller mixes the copy distribution itself: p(t) = sigmoid(g) p_vocab(t) + sigmoid(-g) * sum of the attention on
input positions holding t. Doing the scatter outside the graph keeps it to operators every ONNX Runtime backend has.
Batch size is 1 and there is no padding, so no masks are needed. Positions use the same rotary table as training.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import CIRCLE, PATH, RECT  # noqa: E402

MAX_POS = 4096


def rope_table(model: Seq2Seq, n: int = MAX_POS):
    inv = model.enc[0].att.rope.inv_freq.float()
    t = torch.arange(n, dtype=torch.float32)
    f = torch.outer(t, inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos(), emb.sin()


def rot_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


class Encoder(nn.Module):
    def __init__(self, m: Seq2Seq):
        super().__init__()
        self.m = m
        cos, sin = rope_table(m)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, src, src_role):
        m, c = self.m, self.m.c
        S = src.shape[1]
        starts = ((src == PATH) | (src == CIRCLE) | (src == RECT)).long()
        sid = (starts.cumsum(-1) - 1).clamp(0, c.max_shape_index - 1)
        x = m.tok(src) + m.role(src_role) + m.src_shape(sid)
        cos, sin = self.cos[:S][None, None], self.sin[:S][None, None]
        H, Dh = c.n_heads, c.d_model // c.n_heads
        for layer in m.enc:
            h = layer.n1(x)
            q, k, v = layer.att.qkv(h).view(1, S, 3, H, Dh).permute(2, 0, 3, 1, 4)
            q, k = q * cos + rot_half(q) * sin, k * cos + rot_half(k) * sin
            a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(Dh), dim=-1) @ v
            x = x + layer.att.out(a.transpose(1, 2).reshape(1, S, c.d_model))
            x = x + layer.ff.b(F.gelu(layer.ff.a(layer.n2(x))))
        mem = m.enc_norm(x)
        outs = [m.ptr_k(mem)]
        for layer in m.dec:
            k, v = layer.cross.kv(mem).view(1, S, 2, H, Dh).permute(2, 0, 3, 1, 4)
            outs += [k, v]
        return tuple(outs)


class DecoderStep(nn.Module):
    def __init__(self, m: Seq2Seq):
        super().__init__()
        self.m = m
        cos, sin = rope_table(m)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, token, role, shape_id, pos, ptr_k, *kv):
        m, c = self.m, self.m.c
        n = len(m.dec)
        cross, past = kv[:2 * n], kv[2 * n:]
        H, Dh, D = c.n_heads, c.d_model // c.n_heads, c.d_model
        y = m.tok(token) + m.role(role) + m.tgt_shape(shape_id.clamp(0, c.max_shape_index - 1))
        cos = self.cos[pos][None, None, None]
        sin = self.sin[pos][None, None, None]
        new = []
        for i, layer in enumerate(m.dec):
            h = layer.n1(y)
            q, k, v = layer.att.qkv(h).view(1, 1, 3, H, Dh).permute(2, 0, 3, 1, 4)
            q, k = q * cos + rot_half(q) * sin, k * cos + rot_half(k) * sin
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v], dim=2)
            new += [k, v]
            a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(Dh), dim=-1) @ v
            y = y + layer.att.out(a.transpose(1, 2).reshape(1, 1, D))
            h = layer.n2(y)
            q = layer.cross.q(h).view(1, 1, H, Dh).transpose(1, 2)
            a = torch.softmax(q @ cross[2 * i].transpose(-1, -2) / math.sqrt(Dh), dim=-1) @ cross[2 * i + 1]
            y = y + layer.cross.out(a.transpose(1, 2).reshape(1, 1, D))
            y = y + layer.ff.b(F.gelu(layer.ff.a(layer.n3(y))))
        h = m.dec_norm(y)[:, 0]                                     # (1, D)
        logp_vocab = F.log_softmax(h @ m.tok.weight.t(), dim=-1)    # tied output layer
        q = m.ptr_q(h)                                              # (1, D)
        att = torch.softmax((q[:, None, :] @ ptr_k.transpose(1, 2))[:, 0] / math.sqrt(D), dim=-1)  # (1, S)
        g = m.gate(h)                                               # (1, 1)
        return (logp_vocab, att, g, *new)


def load(path):
    ck = torch.load(path, map_location="cpu")
    model = Seq2Seq(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def export(weights: str, out_dir: str, opset: int = 17):
    model, ck = load(weights)
    c = model.c
    assert c.copy and c.shape_index and not c.count_head, "export expects the copy head and shape numbers"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n, H, Dh, D = len(model.dec), c.n_heads, c.d_model // c.n_heads, c.d_model
    S = 37
    src = torch.randint(13, 600, (1, S))
    role = torch.randint(1, 19, (1, S))
    enc = Encoder(model).eval()
    cross_names = [f"cross_{kind}{i}" for i in range(n) for kind in ("k", "v")]
    with torch.no_grad():
        torch.onnx.export(enc, (src, role), out / "encoder.onnx", opset_version=opset, dynamo=False,
                          input_names=["src", "src_role"], output_names=["ptr_k", *cross_names],
                          dynamic_axes={"src": {1: "S"}, "src_role": {1: "S"}, "ptr_k": {1: "S"},
                                        **{nm: {2: "S"} for nm in cross_names}})
        enc_out = enc(src, role)
        dec = DecoderStep(model).eval()
        P = 5
        past = [torch.randn(1, H, P, Dh) for _ in range(2 * n)]
        args = (torch.tensor([[11]]), torch.tensor([[1]]), torch.tensor([[0]]), torch.tensor(P),
                enc_out[0], *enc_out[1:], *past)
        past_names = [f"past_{kind}{i}" for i in range(n) for kind in ("k", "v")]
        new_names = [f"new_{kind}{i}" for i in range(n) for kind in ("k", "v")]
        torch.onnx.export(dec, args, out / "decoder.onnx", opset_version=opset, dynamo=False,
                          input_names=["token", "role", "shape_id", "pos", "ptr_k", *cross_names, *past_names],
                          output_names=["logp_vocab", "att", "gate", *new_names],
                          dynamic_axes={"ptr_k": {1: "S"}, "att": {1: "S"},
                                        **{nm: {2: "S"} for nm in cross_names},
                                        **{nm: {2: "P"} for nm in past_names},
                                        **{nm: {2: "P1"} for nm in new_names}})
    return model, ck


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
