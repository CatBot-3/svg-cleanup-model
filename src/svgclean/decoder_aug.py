"""Training-time changes to the decoder side, against outputs that never finish.

Greedy decoding on traced input sometimes runs to the length cap: the model either repeats
what it just wrote (a loop) or keeps adding segments to one contour. Teacher forcing is a
likely cause: in training the decoder always reads a correct prefix, so it never learns what
to do after its own mistake. Two changes to what the decoder reads, both applied per batch by
``DecoderAug`` (the training collate function):

1. Jitter (``jitter_p``). Some coordinates and colour channels of the decoder INPUT are moved
   by a few units; the targets stay correct. The model sees prefixes with small mistakes and
   learns to continue correctly after them instead of building on them.

2. Loops with an unlikelihood penalty (``loop_p``). A span the target just wrote (the previous
   whole shape, or the last one to four segments of the current contour) is written again
   once or twice, as a model stuck in a loop would. Loss is not taken on the inserted copies
   (the model should not learn to write them); right after them the target is the true
   continuation, so the model learns to leave the loop. On the next ``ul_window`` positions
   the token that would continue the loop (one period back) gets an unlikelihood penalty
   -log(1 - p), unless it is the true next token: drawings whose own shapes repeat (many
   MMSVG illustrations) are never penalised for repeating what the clean drawing repeats.

Both keep the grammar valid: a copied whole shape or whole segments is a legal sequence, and
roles are recomputed.
"""
from __future__ import annotations

import random
from typing import List, Optional

import numpy as np
import torch

from .data import collate
from .tokenizer import CIRCLE, EOS, L, PATH, R_CH_B, R_CH_R, R_X, RECT, C, M, Vocab, Z, roles


class DecoderAug:
    def __init__(self, vocab: Vocab, max_tgt_len: int, jitter_p: float = 0.0, jitter_coord: int = 3,
                 jitter_chan: int = 8, loop_p: float = 0.0, loop_max_len: int = 160, ul_window: int = 24,
                 seed: int = 0):
        self.v, self.max_tgt_len = vocab, max_tgt_len
        self.jitter_p, self.jitter_coord, self.jitter_chan = jitter_p, jitter_coord, jitter_chan
        self.loop_p, self.loop_max_len, self.ul_window = loop_p, loop_max_len, ul_window
        self.seed, self._rng = seed, None

    def rng(self) -> random.Random:
        if self._rng is None:  # one stream per DataLoader worker (torch seeds each worker differently)
            self._rng = random.Random(torch.initial_seed() + self.seed)
        return self._rng

    # ---- loops
    def loop_spans(self, t: List[int]):
        """Candidate (start, end) spans to repeat, each ending where the next token begins a new
        shape or a new segment (or closes the contour), so that repeating it is grammatical."""
        shapes = [i for i, x in enumerate(t) if x in (PATH, CIRCLE, RECT)]
        spans = [(a, b) for a, b in zip(shapes, shapes[1:]) if b - a <= self.loop_max_len]
        if shapes and t[-1] == EOS and len(t) - 1 - shapes[-1] <= self.loop_max_len:
            spans.append((shapes[-1], len(t) - 1))           # the last shape, before EOS
        seg_spans, segs, r = [], [], roles(t, self.v)
        for i, x in enumerate(t):
            if r[i] != 1:                                    # only structure tokens
                continue
            if x == M:
                segs = []
            elif x in (L, C, Z):
                for m in range(1, min(4, len(segs)) + 1):
                    if i - segs[-m] <= self.loop_max_len:
                        seg_spans.append((segs[-m], i))
                if x == Z:
                    segs = []
                else:
                    segs.append(i)
        return spans, seg_spans

    def add_loop(self, t: List[int], rng: random.Random):
        """Target with one span repeated; returns (sequence, loss mask, unlikelihood candidates),
        all aligned to the sequence, or None when no span fits."""
        spans, seg_spans = self.loop_spans(t)
        pool = spans if spans and (not seg_spans or rng.random() < 0.5) else seg_spans
        if not pool:
            return None
        a, b = rng.choice(pool)
        P, reps = b - a, rng.choice((1, 1, 2))
        if len(t) + reps * P > self.max_tgt_len:
            return None
        seq = t[:b] + t[a:b] * reps + t[b:]
        keep = np.ones(len(seq), bool)
        keep[b:b + reps * P] = False                         # no loss on writing the copies
        cand = np.zeros(len(seq), np.int64)
        for i in range(b + reps * P, min(len(seq), b + reps * P + self.ul_window)):
            if seq[i - P] != seq[i]:
                cand[i] = seq[i - P]                         # continuing the loop would write this
        return seq, keep, cand

    # ---- jitter
    def jitter(self, t: np.ndarray, r: np.ndarray, rng: random.Random) -> np.ndarray:
        v, out = self.v, t.copy()
        for i in range(1, len(t)):
            if rng.random() >= self.jitter_p:
                continue
            if r[i] >= R_X:                                  # any coordinate role
                d = rng.randint(1, self.jitter_coord) * rng.choice((-1, 1))
                out[i] = min(max(t[i] + d, v.coord0), v.size - 1)
            elif R_CH_R <= r[i] <= R_CH_B:
                d = rng.randint(1, self.jitter_chan) * rng.choice((-1, 1))
                out[i] = min(max(t[i] + d, v.chan0), v.coord0 - 1)
        return out

    def __call__(self, items: List[dict]) -> dict:
        rows, n_loops = [], 0
        for x in items:
            seed = x.get("draw_seed")
            rng = self.rng() if seed is None else random.Random(seed ^ self.seed ^ 0xDEC0DE)
            t = x["tgt"].tolist()
            res = self.add_loop(t, rng) if self.loop_p and rng.random() < self.loop_p else None
            if res is None:
                seq, keep, cand = t, np.ones(len(t), bool), np.zeros(len(t), np.int64)
                r = x["tgt_role"]
            else:
                seq, keep, cand = res
                r = np.asarray(roles(seq, self.v), np.int64)
                n_loops += 1
            seq = np.asarray(seq, np.int64)
            tin = self.jitter(seq, r, rng) if self.jitter_p else seq
            rows.append((tin[:-1], r[:-1], np.where(keep, seq, 0)[1:], cand[1:]))
        b = collate(items)                                   # src side, counts and metadata
        T = max(len(r[0]) for r in rows)
        B = len(items)
        tin = torch.zeros((B, T), dtype=torch.long)
        trole = torch.zeros((B, T), dtype=torch.long)
        tout = torch.zeros((B, T), dtype=torch.long)
        ul = torch.zeros((B, T), dtype=torch.long)
        for i, (a, r, o, c) in enumerate(rows):
            m = len(a)
            tin[i, :m], trole[i, :m] = torch.from_numpy(a), torch.from_numpy(r)
            tout[i, :m], ul[i, :m] = torch.from_numpy(o), torch.from_numpy(c)
        b.update({"tgt_in": tin, "tgt_role": trole, "tgt_out": tout, "ul_cand": ul, "n_loops": n_loops})
        return b


def make_decoder_aug(cfg: dict, vocab: Vocab) -> Optional[DecoderAug]:
    """DecoderAug from the config's [train.decoder_aug] table, or None when it is absent."""
    a = cfg["train"].get("decoder_aug")
    if not a:
        return None
    return DecoderAug(vocab, cfg["data"]["max_tgt_len"], seed=cfg["train"]["seed"], **a)
