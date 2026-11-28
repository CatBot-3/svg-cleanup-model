"""Model 1: encoder-decoder transformer over SVG tokens, trained from scratch.

Shape (original Transformer / T5): the encoder reads the whole messy sequence,
the decoder writes the clean one token by token and looks at every encoder
position through cross-attention. That fits cleanup, where output and input
differ in length and an output anchor may depend on input far away.

Choices and why:
* Pre-layer-norm blocks: train stably without a careful warmup schedule.
* Rotary position embeddings (RoPE) in self-attention: positions enter as
  relative offsets, which degrade more gracefully on sequences longer than
  those seen in training than learned absolute positions do.
* A role embedding added to every token (see tokenizer.Grammar): "137" means
  something different as an x, a y, a handle or a radius. The grammar already
  knows which, so the model does not have to infer it from context.
* One embedding table shared by encoder input, decoder input and output layer:
  the vocabulary is the same on both sides, and tying saves parameters.
* scaled_dot_product_attention picks a fused attention kernel, so memory grows
  roughly linearly with sequence length instead of quadratically.
* Optional copy mechanism (pointer-generator, See et al. 2017), ``copy = true``:
  most coordinates of a clean drawing already appear in the messy input, so
  besides predicting a token from the vocabulary the decoder may point at a
  source position and copy its token. A learned gate g mixes the two:
      p(token) = g * p_vocab(token) + (1 - g) * attention on source positions holding token
  Without it the model must retype every number from its own memory, and one
  wrong digit moves an anchor; with it, keeping an anchor is a lookup.

``generate`` runs greedy decoding with a key/value cache and masks every step
to the tokens the grammar allows, so outputs always parse.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import BOS, CIRCLE, EOS, N_ROLES, PAD, PATH, R_X, R_Y, RECT, C, Grammar, L, M, Vocab


# (factor, add, len_factor, len_add) for the count head's decoding caps. Calibrated on 3,000 val pairs of
# stage_c_mmsvg_fix (scripts/calibrate_counts.py): 3 x predicted + 8 shapes or contours cuts off 0.7% of
# correct traced outputs (1.5 x + 3 would cut 11%), 2 x predicted + 128 tokens 0.5% of all outputs.
COUNT_LIMITS = (3.0, 8.0, 2.0, 128.0)

# Decoding rule against crawling: an open contour whose segments each move the pen by the same step of at
# most one grid unit (e.g. +1 in y, again and again) until it leaves the drawing. In the clean test drawings
# the longest such run is 13 segments (MMSVG; emoji 4 to 9), so after 16 identical tiny steps in a row, the y
# coordinate that would make a 17th is masked out and the model has to take its next choice.
# Off by default: on stage_c_mmsvg_ctrl it changed nothing (fxemoji traced: 20 unfinished with and without),
# because the model steps around it, writing one zero or two-unit step and then crawling on (tools/eval_crawl.ps1).
CRAWL_LIMIT = None


@dataclass
class ModelConfig:
    vocab_size: int = 654
    n_roles: int = N_ROLES
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    rope_base: float = 10000.0
    copy: bool = False          # pointer-generator output head
    count_head: bool = False    # predict the output's shapes, contours and length from the encoder
    shape_index: bool = False   # add an embedding of each token's shape number (input and output)
    max_shape_index: int = 64   # shape numbers at or above this share the last embedding


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._cache = (0, None, None)

    def cos_sin(self, n: int, device, dtype):
        if self._cache[0] < n or self._cache[1].device != device:
            t = torch.arange(max(n, 2048), device=device, dtype=torch.float32)
            f = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat([f, f], dim=-1)
            self._cache = (emb.shape[0], emb.cos(), emb.sin())
        _, c, s = self._cache
        return c[:n].to(dtype), s[:n].to(dtype)


def _rot_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(x, cos, sin):
    # x: (B, H, S, D); cos/sin: (S, D)
    return x * cos[None, None] + _rot_half(x) * sin[None, None]


class SelfAttention(nn.Module):
    def __init__(self, d: int, h: int, dropout: float, rope: Rotary):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = dropout
        self.rope = rope

    def forward(self, x, key_keep=None, causal=False, cache: Optional[Dict] = None, pos0: int = 0):
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = self.rope.cos_sin(pos0 + S, x.device, q.dtype)
        q, k = apply_rope(q, cos[pos0:], sin[pos0:]), apply_rope(k, cos[pos0:], sin[pos0:])
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        mask = key_keep[:, None, None, :] if key_keep is not None else None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.drop if self.training else 0.0,
                                           is_causal=causal and cache is None and mask is None)
        return self.out(y.transpose(1, 2).reshape(B, S, D))


class CrossAttention(nn.Module):
    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        self.h, self.dh = h, d // h
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.drop = dropout

    def forward(self, x, mem, mem_keep, cache: Optional[Dict] = None):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        if cache is not None and "xk" in cache:
            k, v = cache["xk"], cache["xv"]
        else:
            S = mem.shape[1]
            k, v = self.kv(mem).view(B, S, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
            if cache is not None:
                cache["xk"], cache["xv"] = k, v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_keep[:, None, None, :],
                                           dropout_p=self.drop if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class FFN(nn.Module):
    def __init__(self, d: int, ff: int, dropout: float):
        super().__init__()
        self.a, self.b, self.drop = nn.Linear(d, ff), nn.Linear(ff, d), nn.Dropout(dropout)

    def forward(self, x):
        return self.b(self.drop(F.gelu(self.a(x))))


class EncoderLayer(nn.Module):
    def __init__(self, c: ModelConfig, rope: Rotary):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.att = SelfAttention(c.d_model, c.n_heads, c.dropout, rope)
        self.ff = FFN(c.d_model, c.d_ff, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, keep):
        x = x + self.drop(self.att(self.n1(x), key_keep=keep))
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, c: ModelConfig, rope: Rotary):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(c.d_model) for _ in range(3))
        self.att = SelfAttention(c.d_model, c.n_heads, c.dropout, rope)
        self.cross = CrossAttention(c.d_model, c.n_heads, c.dropout)
        self.ff = FFN(c.d_model, c.d_ff, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mem, mem_keep, cache=None, pos0=0):
        x = x + self.drop(self.att(self.n1(x), causal=True, cache=cache, pos0=pos0))
        x = x + self.drop(self.cross(self.n2(x), mem, mem_keep, cache=cache))
        return x + self.drop(self.ff(self.n3(x)))


class Seq2Seq(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model, padding_idx=PAD)
        self.role = nn.Embedding(c.n_roles, c.d_model)
        rope = Rotary(c.d_model // c.n_heads, c.rope_base)
        self.enc = nn.ModuleList(EncoderLayer(c, rope) for _ in range(c.enc_layers))
        self.dec = nn.ModuleList(DecoderLayer(c, rope) for _ in range(c.dec_layers))
        self.enc_norm, self.dec_norm = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.drop = nn.Dropout(c.dropout)
        if c.copy:
            self.ptr_q = nn.Linear(c.d_model, c.d_model)
            self.ptr_k = nn.Linear(c.d_model, c.d_model)
            self.gate = nn.Linear(c.d_model, 1)
        if c.count_head:
            self.count = nn.Sequential(nn.Linear(c.d_model, c.d_model), nn.GELU(), nn.Linear(c.d_model, 3))
        if c.shape_index:
            # which shape (1st, 2nd, ...) a token belongs to, on both sides: the decoder can tell how many
            # shapes it has written and the encoder how many the input has, which a model that repeats the
            # same shape 35 times evidently does not track. Zero at the start, so a warm start is unchanged.
            self.src_shape = nn.Embedding(c.max_shape_index, c.d_model)
            self.tgt_shape = nn.Embedding(c.max_shape_index, c.d_model)
        self.last_copy = None   # mean copy weight (1 - g) of the last training forward, for logging
        self.keep_att = False   # keep the pointer attention of the next forward in last_att (coverage loss)
        self.last_att = None
        self.apply(self._init)
        if c.shape_index:
            with torch.no_grad():
                self.src_shape.weight.zero_()
                self.tgt_shape.weight.zero_()
        if c.count_head:
            # start at typical counts (5 shapes, 7 contours, 600 tokens) rather than 0, so the new head's
            # first, large errors do not pull hard on an encoder that is already trained
            with torch.no_grad():
                self.count[-1].bias.copy_(torch.log1p(torch.tensor([5.0, 7.0, 600.0])))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed(self, tok, role, extra=None):
        x = self.tok(tok) + self.role(role)
        return self.drop(x if extra is None else x + extra)

    def shape_ids(self, tok):
        """Number of the shape each token belongs to (0 for tokens before the first shape)."""
        starts = (tok == PATH) | (tok == CIRCLE) | (tok == RECT)
        return (starts.long().cumsum(-1) - 1).clamp(0, self.c.max_shape_index - 1)

    def encode(self, src, src_role):
        keep = src != PAD
        x = self.embed(src, src_role, self.src_shape(self.shape_ids(src)) if self.c.shape_index else None)
        for layer in self.enc:
            x = layer(x, keep)
        return self.enc_norm(x), keep

    def decode(self, tgt_in, tgt_role, mem, mem_keep, caches=None, pos0=0, shape_ids=None):
        """Decoder hidden states (B, T, D); ``head`` turns them into next-token log-probabilities.
        ``shape_ids`` (shape_index models, incremental decoding): the shape number of each token of
        ``tgt_in``; computed from ``tgt_in`` when it holds the whole prefix."""
        extra = None
        if self.c.shape_index:
            ids = self.shape_ids(tgt_in) if shape_ids is None else shape_ids.clamp(0, self.c.max_shape_index - 1)
            extra = self.tgt_shape(ids)
        y = self.embed(tgt_in, tgt_role, extra)
        for i, layer in enumerate(self.dec):
            y = layer(y, mem, mem_keep, cache=None if caches is None else caches[i], pos0=pos0)
        return self.dec_norm(y)

    def pointer_keys(self, mem):
        return self.ptr_k(mem) if self.c.copy else None

    def head(self, h, src, mem_keep, ptr_k=None):
        """Next-token log-probabilities (B, T, V) in float32.

        Runs outside autocast: the copy distribution adds up attention weights,
        and bf16 keeps only about three significant digits.
        """
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            logp_vocab = F.log_softmax(h @ self.tok.weight.float().t(), dim=-1)  # tied output layer
            if not self.c.copy:
                return logp_vocab
            q, k = self.ptr_q(h), ptr_k.float()
            att = (q @ k.transpose(1, 2)) / math.sqrt(q.shape[-1])
            att = att.masked_fill(~mem_keep[:, None, :], float("-inf")).softmax(-1)   # (B, T, S)
            if self.keep_att:
                self.last_att = att
            B, T, S = att.shape
            p_copy = torch.zeros(B, T, logp_vocab.shape[-1], device=h.device, dtype=torch.float32)
            p_copy.scatter_add_(2, src[:, None, :].expand(B, T, S), att)
            g = self.gate(h)                                                           # (B, T, 1)
            if self.training:
                self.last_copy = torch.sigmoid(-g).detach().mean()
            # log(g * p_vocab + (1 - g) * p_copy), computed in log space so it cannot underflow
            return torch.logaddexp(F.logsigmoid(g) + logp_vocab, F.logsigmoid(-g) + p_copy.clamp_min(1e-30).log())

    def predict_counts(self, mem, keep):
        """log(1 + n) of the clean output's shapes, contours and tokens, from the mean encoder state (B, 3).

        The decoder learns to stop from one token per drawing (EOS); this head gives the
        encoder an explicit sense of how much output the input calls for, and generate()
        uses it to cap shapes, contours and length.
        """
        k = keep[..., None].to(mem.dtype)
        pooled = (mem * k).sum(1) / k.sum(1).clamp_min(1)
        with torch.autocast(device_type=mem.device.type, enabled=False):
            return self.count(pooled.float())

    def forward(self, src, src_role, tgt_in, tgt_role, return_counts: bool = False):
        """Teacher-forced next-token log-probabilities (B, T, V); with ``return_counts`` also
        the count head's predictions (B, 3)."""
        mem, keep = self.encode(src, src_role)
        h = self.decode(tgt_in, tgt_role, mem, keep)
        logp = self.head(h, src, keep, self.pointer_keys(mem))
        if return_counts:
            return logp, self.predict_counts(mem, keep)
        return logp

    @torch.no_grad()
    def generate(self, src, src_role, vocab: Vocab, max_len: int = 2048, temperature: float = 0.0,
                 top_p: float = 1.0, generator: Optional[torch.Generator] = None,
                 count_limits: Optional[tuple] = COUNT_LIMITS,
                 crawl_limit: Optional[int] = CRAWL_LIMIT) -> List[List[int]]:
        """Grammar-constrained decoding. Returns one token list per input (BOS ... EOS).

        temperature 0 is greedy. Above 0 it samples from the grammar-allowed tokens,
        keeping the smallest set whose probability reaches ``top_p`` (nucleus
        sampling), which gives the render check several different candidates.

        With a count head and ``count_limits`` = (factor, add, len_factor, len_add), each
        output may have at most factor * predicted + add shapes and as many contours (a new
        shape or contour is then masked out, which leaves EOS), and decoding of that input
        stops after len_factor * predicted length + len_add tokens. None turns this off.

        ``crawl_limit`` (see CRAWL_LIMIT): after that many segments in a row that each move the pen
        by the same step of at most one grid unit, the end point that would repeat the step once more
        is masked out. None turns this off.
        """
        self.eval()
        B = src.shape[0]
        mem, keep = self.encode(src, src_role)
        ptr_k = self.pointer_keys(mem)
        lim_s = lim_c = lim_n = None
        if self.c.count_head and count_limits is not None:
            f, a, lf, la = count_limits
            pred = torch.expm1(self.predict_counts(mem, keep).clamp_min(0)).tolist()
            lim_s = [math.ceil(p[0] * f + a) for p in pred]
            lim_c = [math.ceil(p[1] * f + a) for p in pred]
            lim_n = [min(max_len, math.ceil(p[2] * lf + la)) for p in pred]
        n_cont = [0] * B
        n_shape = [0] * B                                   # shapes begun (decoder shape numbers)
        guards = [CrawlGuard(crawl_limit) for _ in range(B)] if crawl_limit is not None else None
        caches = [dict() for _ in self.dec]
        grammars = [Grammar(vocab) for _ in range(B)]
        out = [[BOS] for _ in range(B)]
        roles = [g.step(BOS) for g in grammars]
        cur = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        cur_role = torch.tensor(roles, device=src.device).view(B, 1)
        for pos in range(max_len - 1):
            sid = torch.tensor([max(0, n - 1) for n in n_shape], device=src.device).view(B, 1)
            h = self.decode(cur, cur_role, mem, keep, caches=caches, pos0=pos, shape_ids=sid)[:, -1:]
            logits = self.head(h, src, keep, ptr_k)[:, 0]
            mask = torch.full_like(logits, float("-inf"))
            for b, g in enumerate(grammars):
                allowed = g.allowed() if not g.done else [(PAD, PAD)]
                if lim_s is not None and not g.done and not g.pending and g.state in ("after_z", "shape"):
                    if g.n_shapes >= lim_s[b]:
                        allowed = [r for r in allowed if r != (PATH, RECT)]
                    if g.state == "after_z" and n_cont[b] >= lim_c[b]:
                        allowed = [r for r in allowed if r != (M, M)]
                for lo, hi in allowed:
                    mask[b, lo:hi + 1] = 0.0
                if guards is not None and not g.done and g.pending and g.pending[0] == R_Y:
                    y = guards[b].forbidden_y()
                    if y is not None and vocab.coord0 <= y < vocab.size:
                        mask[b, y] = float("-inf")             # the y that would crawl once more
            if temperature <= 0:
                nxt = (logits + mask).argmax(-1).tolist()
            else:
                probs = torch.softmax((logits + mask) / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = probs.sort(-1, descending=True)
                    drop = sp.cumsum(-1) - sp > top_p          # outside the nucleus
                    sp = sp.masked_fill(drop, 0.0)
                    probs = torch.zeros_like(probs).scatter_(-1, si, sp)
                nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1).tolist()
            new_roles = []
            for b, t in enumerate(nxt):
                if grammars[b].done:
                    new_roles.append(0)
                    continue
                r = grammars[b].step(t)
                new_roles.append(r)
                out[b].append(t)
                n_cont[b] += t == M
                n_shape[b] += t in (PATH, CIRCLE, RECT)
                if guards is not None:
                    guards[b].update(t, r)
                if lim_n is not None and len(out[b]) >= lim_n[b] and not grammars[b].done:
                    grammars[b].state = "done"          # over its predicted length: stop, unfinished
            if all(g.done for g in grammars):
                break
            cur = torch.tensor(nxt, device=src.device).view(B, 1)
            cur_role = torch.tensor(new_roles, device=src.device).view(B, 1)
        return out


class CrawlGuard:
    """Follows one output's end points during decoding and names the y coordinate that would make the
    (limit + 1)-th identical tiny step in a row (see CRAWL_LIMIT). Coordinates are token ids, which
    are consecutive in grid units, so differences of ids are differences in grid units."""

    def __init__(self, limit: int):
        self.limit = limit
        self.prev = None        # last end point (x, y) of the current contour
        self.px = None          # x of the point being written
        self.step = None        # last step (dx, dy)
        self.run = 0            # identical tiny steps in a row, ending with ``step``
        self.at_m = False       # the point being written starts a contour

    def update(self, t: int, role: int):
        if t == M:
            self.at_m = True
        elif t in (L, C):
            self.at_m = False
        elif role == R_X:
            self.px = t
        elif role == R_Y:
            pt = (self.px, t)
            if self.at_m or self.prev is None:
                self.step, self.run = None, 0
            else:
                d = (pt[0] - self.prev[0], pt[1] - self.prev[1])
                tiny = max(abs(d[0]), abs(d[1])) <= 1
                self.run = self.run + 1 if tiny and d == self.step else (1 if tiny else 0)
                self.step = d
            self.prev = pt

    def forbidden_y(self):
        """The y to mask while the next token is an end point's y, or None."""
        if self.at_m or self.step is None or self.run < self.limit or self.px is None:
            return None
        if self.px - self.prev[0] != self.step[0]:
            return None
        return self.prev[1] + self.step[1]


def coverage_loss(att, tgt_out):
    """Coverage loss (See et al. 2017) on the pointer attention (B, T, S): at each output step, the
    attention it puts on input positions that earlier steps already read, sum_s min(a_t, c_t) with
    c_t the sum of the attention of all earlier steps. Averaged over non-padding steps; 0 when the
    model reads every input position once, up to 1 when it re-reads what it read before."""
    m = tgt_out != PAD
    cov = att.cumsum(1) - att
    per = torch.minimum(att, cov).sum(-1)
    return (per * m).sum() / m.sum().clamp(min=1)


def loss_fn(logp, tgt_out, label_smoothing: float = 0.0, ul_cand=None, ul_weight: float = 0.0):
    """Token-level negative log-likelihood over non-padding positions, and token accuracy.

    Takes log-probabilities (the model's output), not logits: the copy mixture
    is a sum of two distributions, not the softmax of one score.

    ``ul_cand`` (B, T), 0 where unused: a token that would continue a loop at that position
    (decoder_aug.DecoderAug). It adds ul_weight * -log(1 - p(token)) (unlikelihood training,
    Welleck et al. 2019), averaged over the same positions as the likelihood term.
    """
    m = tgt_out != PAD
    nll = -logp.gather(-1, tgt_out[..., None]).squeeze(-1)
    if label_smoothing > 0:
        nll = (1 - label_smoothing) * nll - label_smoothing * logp.mean(-1)
    loss = (nll * m).sum() / m.sum().clamp(min=1)
    if ul_cand is not None and ul_weight > 0:
        um = ul_cand != PAD
        if um.any():
            p = logp.gather(-1, ul_cand[..., None]).squeeze(-1).exp()
            ul = -torch.log1p(-p.clamp(max=1 - 1e-5))
            loss = loss + ul_weight * (ul * um).sum() / m.sum().clamp(min=1)
    with torch.no_grad():
        acc = ((logp.argmax(-1) == tgt_out) & m).sum().float() / m.sum().clamp(min=1)
    return loss, acc
