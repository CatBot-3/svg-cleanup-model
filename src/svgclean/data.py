"""Training data: token arrays from tokenize_dataset.py, filtered, batched by length.

Batches are built by token budget rather than a fixed count: sequences of
similar length are grouped (sort by length within large random pools), and a
batch takes as many as fit ``max_tokens`` counting padding. Short single-path
icons then go 100 to a batch and long emoji a handful, which keeps GPU memory
steady and wastes little compute on padding.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .archives import open_arrays
from .tokenizer import CIRCLE, PATH, PAD, R_PAD, RECT, M


@dataclass
class DataFilter:
    sets: Optional[List[str]] = None          # e.g. ["material-symbols"]; None = all
    sources: Optional[List[str]] = None       # synthetic / potrace / vtracer / identity
    max_elements: Optional[int] = None        # clean target's element count (1 = single path)
    max_src_len: int = 2048
    max_tgt_len: int = 2048


class PairDataset(Dataset):
    """Pairs from one or more token directories (e.g. data/tokens/icons and data/tokens/emoji).

    ``repeat`` (one int per directory) lists each directory's pairs that many
    times per epoch, to give a small domain more weight in the mix.
    """

    def __init__(self, dirs: Sequence[str], split: str, flt: DataFilter, limit: Optional[int] = None,
                 seed: int = 0, repeat: Optional[Sequence[int]] = None, split_policy=None):
        self.parts = []
        self._files = []
        index = []
        self.counts = {}
        for di, d in enumerate(dirs):
            physical = "test" if split == "final" else split
            f = Path(d) / f"{physical}.npz"
            if not f.exists():
                continue
            z = open_arrays(f)
            p = len(self.parts)
            self.parts.append(z)
            self._files.append(str(f))
            src_len = np.diff(z["src_off"])
            tgt_len = np.diff(z["clean_off"])[z["pair_clean"]]
            keep = (src_len <= flt.max_src_len) & (tgt_len <= flt.max_tgt_len)
            cl = z["pair_clean"]
            if split_policy is not None and split != "train":
                allowed = split_policy.mask(split, z["clean_id"])
                keep &= allowed[cl]
            if flt.sets is not None:
                keep &= np.isin(z["clean_set"][cl], flt.sets)
            if flt.sources is not None:
                keep &= np.isin(z["pair_source"], flt.sources)
            if flt.max_elements is not None:
                keep &= z["clean_elements"][cl] <= flt.max_elements
            ids = np.nonzero(keep)[0]
            r = int(repeat[di]) if repeat else 1
            self.counts[str(d)] = {"kept": int(len(ids)), "total": int(len(keep))} | ({"repeat": r} if r != 1 else {})
            rows = np.column_stack((np.full(len(ids), p), ids, src_len[ids], tgt_len[ids]))
            index.append(np.tile(rows.astype(np.int32), (r, 1)))
        self.index = np.concatenate(index) if index else np.empty((0, 4), np.int32)
        if limit is not None and len(self.index) > limit:
            self.index = self.index[random.Random(seed).sample(range(len(self.index)), limit)]
        self.layouts = sorted({str(z["layout"]) if "layout" in z else "palette" for z in self.parts})
        self.src_lens = self.index[:, 2]
        self.tgt_lens = self.index[:, 3]

    def __getstate__(self):
        return {**self.__dict__, "parts": None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.parts = [open_arrays(f) for f in self._files]

    def source_mask(self, name):
        mask = np.zeros(len(self), bool)
        for p, z in enumerate(self.parts):
            slots = self.index[:, 0] == p
            mask[slots] = (z["pair_source"] == name)[self.index[slots, 1]]
        return mask

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        draw_seed = None
        if isinstance(k, tuple):
            k, draw_seed = k
        p, i, _, _ = self.index[k]
        z = self.parts[p]
        s0, s1 = z["src_off"][i], z["src_off"][i + 1]
        c = z["pair_clean"][i]
        t0, t1 = z["clean_off"][c], z["clean_off"][c + 1]
        return {
            "src": z["src_tok"][s0:s1].astype(np.int64), "src_role": z["src_role"][s0:s1].astype(np.int64),
            "tgt": z["clean_tok"][t0:t1].astype(np.int64), "tgt_role": z["clean_role"][t0:t1].astype(np.int64),
            "pair_id": str(z["pair_id"][i]), "source": str(z["pair_source"][i]), "draw_seed": draw_seed,
        }


def check_layout(ds: PairDataset, vocab) -> None:
    """Token files must be written in the layout the model reads (palette or inline colours)."""
    wrong = [x for x in ds.layouts if x != vocab.layout]
    if wrong:
        raise ValueError(f"token files are in the {wrong[0]} layout but the model uses {vocab.layout}: "
                         f"re-tokenize (tokenize_dataset.py{' --inline-color' if vocab.inline_color else ''}) "
                         f"or point data.dirs at matching files")


class OnlineMessDataset(PairDataset):
    """Training pairs whose synthetic inputs are generated afresh each time they are drawn.

    A stored synthetic pair is one sample of the corruption process; trained on
    it for many epochs, the model can memorise that particular mess instead of
    learning to undo the process. Here every draw of a synthetic slot decodes
    the clean target, runs make_messy with a new random recipe and tokenizes the
    result, so no messy input repeats. Traced (potrace, VTracer) and identity
    pairs are kept as stored, since tracing at training time would be too slow.

    Batching needs lengths before the mess exists. A synthetic slot is budgeted
    at the longest stored synthetic copy of the same drawing (capped at
    max_src_len); a fresh copy longer than that is redrawn, up to ``tries``
    times, and after that the stored copy is used. Memory checks done with the
    budget lengths therefore stay valid.

    With ``augment_p`` > 0, that share of draws also rotates or mirrors the pair
    by one of the seven non-trivial maps of svgclean.augment: the clean target is
    transformed and re-canonicalized, a synthetic input is made fresh from it, a
    traced input is transformed with it, and an identity pair stays an identity
    pair. That multiplies the distinct clean drawings by up to eight. A pair whose
    transformed form would exceed its length budget is used untransformed.
    """

    def __init__(self, dirs: Sequence[str], split: str, flt: DataFilter, vocab, min_iou: float = 0.97,
                 min_color_iou: float = 0.95, check_size: int = 128, tries: int = 3, p_fresh: float = 1.0,
                 augment_p: float = 0.0, limit: Optional[int] = None, seed: int = 0,
                 repeat: Optional[Sequence[int]] = None):
        super().__init__(dirs, split, flt, limit=limit, seed=seed, repeat=repeat)
        self.vocab, self.min_iou, self.min_color_iou = vocab, min_iou, min_color_iou
        self.check_size, self.tries, self.p_fresh, self.seed = check_size, tries, p_fresh, seed
        self.augment_p = augment_p
        self.synthetic = self.source_mask("synthetic")
        budget = self.src_lens.copy()
        for p, z in enumerate(self.parts):
            syn = z["pair_source"] == "synthetic"
            longest = np.zeros(len(z["clean_off"]) - 1, np.int64)
            np.maximum.at(longest, z["pair_clean"][syn], np.diff(z["src_off"])[syn])
            slots = self.synthetic & (self.index[:, 0] == p)
            clean = z["pair_clean"][self.index[slots, 1]]
            budget[slots] = np.minimum(longest[clean], flt.max_src_len)
        self.src_lens = budget
        self._rng, self._pid = None, None

    def rng(self) -> random.Random:
        pid = os.getpid()
        if self._pid != pid:  # one stream per DataLoader worker
            info = torch.utils.data.get_worker_info()
            self._rng, self._pid = random.Random(info.seed if info else self.seed), pid
        return self._rng

    def _augment(self, item: dict, k: int, rng: random.Random):
        """Rotate or mirror the pair in place; returns the transformed clean Doc, or None if not applied."""
        from .augment import TRANSFORMS, augment_clean, transform_doc, was_reoriented
        from .tokenizer import decode, encode, roles

        name = rng.choice(TRANSFORMS[1:])
        try:
            clean = decode(item["tgt"].tolist(), self.vocab)
            new_clean = augment_clean(clean, name, was_reoriented(clean))
            tgt = encode(new_clean, self.vocab)
            if item["source"] == "identity":
                src = tgt
            else:  # traced or stored synthetic input: the same map applied to it
                src = encode(transform_doc(decode(item["src"].tolist(), self.vocab), name), self.vocab)
        except Exception:  # noqa: BLE001  (a drawing the tokenizer cannot take after the map)
            return None
        if len(tgt) > self.tgt_lens[k] or len(src) > self.src_lens[k]:
            return None
        item["tgt"], item["tgt_role"] = np.asarray(tgt, np.int64), np.asarray(roles(tgt, self.vocab), np.int64)
        item["src"], item["src_role"] = np.asarray(src, np.int64), np.asarray(roles(src, self.vocab), np.int64)
        item["aug"] = name
        return new_clean

    def __getitem__(self, k: int):
        from .corrupt import make_messy
        from .tokenizer import decode, encode, roles

        item = super().__getitem__(k)
        item["fresh"], item["aug"] = 0, "id"
        if isinstance(k, tuple):
            k, draw_seed = k
            rng = random.Random(draw_seed)
        else:
            rng = self.rng()
        clean = self._augment(item, k, rng) if self.augment_p and rng.random() < self.augment_p else None
        if not self.synthetic[k] or rng.random() >= self.p_fresh:
            return item
        if clean is None:
            clean = decode(item["tgt"].tolist(), self.vocab)
        for _ in range(self.tries):
            try:
                messy, _, _ = make_messy(clean, rng, self.min_iou, self.min_color_iou, check_size=self.check_size)
                if messy is None:
                    continue
                t = encode(messy, self.vocab)
            except Exception:  # e.g. a corrupted coordinate beyond the grid margin: draw again
                continue
            if len(t) > self.src_lens[k]:
                continue
            item["src"] = np.asarray(t, np.int64)
            item["src_role"] = np.asarray(roles(t, self.vocab), np.int64)
            item["fresh"] = 1
            break
        return item


def collate(items: List[dict]) -> dict:
    """Pad to the longest sequence. Decoder input = target without its last token,
    decoder output = target without its first token (teacher forcing)."""
    B = len(items)
    S = max(len(x["src"]) for x in items)
    T = max(len(x["tgt"]) for x in items) - 1
    src = torch.full((B, S), PAD, dtype=torch.long)
    src_role = torch.full((B, S), R_PAD, dtype=torch.long)
    tin = torch.full((B, T), PAD, dtype=torch.long)
    tin_role = torch.full((B, T), R_PAD, dtype=torch.long)
    tout = torch.full((B, T), PAD, dtype=torch.long)
    for b, x in enumerate(items):
        n, m = len(x["src"]), len(x["tgt"]) - 1
        src[b, :n] = torch.from_numpy(x["src"])
        src_role[b, :n] = torch.from_numpy(x["src_role"])
        tin[b, :m] = torch.from_numpy(x["tgt"][:-1])
        tin_role[b, :m] = torch.from_numpy(x["tgt_role"][:-1])
        tout[b, :m] = torch.from_numpy(x["tgt"][1:])
    # what the count head predicts: shapes, contours and tokens of the clean target
    counts = torch.tensor([[float(np.isin(x["tgt"], (PATH, CIRCLE, RECT)).sum()), float((x["tgt"] == M).sum()),
                            float(len(x["tgt"]))] for x in items])
    return {"src": src, "src_role": src_role, "tgt_in": tin, "tgt_role": tin_role, "tgt_out": tout, "counts": counts,
            "pair_id": [x["pair_id"] for x in items], "source": [x["source"] for x in items],
            "fresh": [x.get("fresh", 0) for x in items], "aug": [x.get("aug", "id") for x in items]}


class TokenBudgetSampler(Sampler[List[int]]):
    """Length-grouped batches whose padded size stays within ``max_tokens``.

    Cost of a batch is taken as batch_size x (longest source + longest target),
    the number of positions the model processes including padding.
    """

    def __init__(self, src_lens: np.ndarray, tgt_lens: np.ndarray, max_tokens: int,
                 shuffle: bool = True, pool: int = 4096, seed: int = 0, max_batch: int = 512,
                 focus=None, focus_every: int = 0, seed_draws: bool = False):
        self.src, self.tgt = src_lens, tgt_lens
        self.max_tokens, self.shuffle, self.pool = max_tokens, shuffle, pool
        self.seed, self.epoch, self.max_batch = seed, 0, max_batch

        self.focus, self.focus_every, self.seed_draws = focus, focus_every, seed_draws
        if focus_every and (focus_every < 2 or focus is None or not np.any(focus) or np.all(focus)):
            raise ValueError("Long VTracer sampling needs both long VTracer and other pairs, and an interval >= 2")
        self.start_batch = 0
        self._cached = None

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        if epoch != self.epoch:
            self._cached = None
        self.epoch, self.start_batch = epoch, start_batch

    def _pack(self, order, rng):
        n = len(order)
        if self.shuffle:
            rng.shuffle(order)
        batches = []
        for p0 in range(0, n, self.pool):
            chunk = sorted(order[p0:p0 + self.pool], key=lambda i: (self.src[i], self.tgt[i]))
            cur, ms, mt = [], 0, 0
            for i in chunk:
                s, t = int(self.src[i]), int(self.tgt[i])
                ns, nt = max(ms, s), max(mt, t)
                if cur and ((len(cur) + 1) * (ns + nt) > self.max_tokens or len(cur) >= self.max_batch):
                    batches.append(cur)
                    cur, ns, nt = [], s, t
                cur.append(i)
                ms, mt = ns, nt
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def _batches(self) -> List[List[int]]:
        if self._cached is not None:
            return self._cached
        rng = random.Random(self.seed + self.epoch)
        if self.focus_every:
            # Reserve one in every N microbatches. Cover both pools at least once
            # per epoch, reshuffling the smaller pool on every additional pass.
            focus = self._pack(np.flatnonzero(self.focus).tolist(), rng)
            other = self._pack(np.flatnonzero(~self.focus).tolist(), rng)
            n = self.focus_every - 1
            cycles = max(len(focus), (len(other) + n - 1) // n)

            def repeat(pool, count):
                out = []
                while len(out) < count:
                    out.extend(pool[:count - len(out)])
                    if len(out) < count:
                        rng.shuffle(pool)
                return out

            focus, other = repeat(focus, cycles), repeat(other, cycles * n)
            self._cached = []
            for i, batch in enumerate(focus):
                self._cached.extend(other[i * n:(i + 1) * n])
                self._cached.append(batch)
        else:
            self._cached = self._pack(list(range(len(self.src))), rng)
        return self._cached

    def __iter__(self) -> Iterator:
        batches = self._batches()
        for number in range(self.start_batch, len(batches)):
            batch = batches[number]
            if self.seed_draws:
                # Draw IDs depend on the consumed batch, never on a worker PID or prefetch queue.
                batch_seed = ((self.seed << 32) + self.epoch) << 48 | number << 16
                yield [(k, batch_seed + pos) for pos, k in enumerate(batch)]
            else:
                yield batch

    def __len__(self) -> int:
        return len(self._batches()) - self.start_batch

    def worst_batch(self) -> List[int]:
        """The batch with the largest padded size, for memory checks."""
        return max(self._batches(), key=lambda b: len(b) * (max(self.src[i] for i in b) + max(self.tgt[i] for i in b)))
