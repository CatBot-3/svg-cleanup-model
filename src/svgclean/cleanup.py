"""Model output behind a render check, with a rule-based fallback.

A learned model can fail silently: greedy decoding that slips on one token can
drop a contour or flip a hole, and the result is still a perfectly valid SVG.
At inference time there is no clean target to compare with, but there is the
input, and the whole point of cleanup is to keep the input's appearance. So
every candidate the model writes is rendered and compared with the input:

  * shape IoU and colour IoU, as everywhere else in the project;
  * thick difference: the pixels where the two renders disagree, after a
    one-pixel erosion. Boundary jitter of about a pixel erodes away; a missing
    dot, a filled-in hole or an extra blob does not. IoU alone is blind to small
    parts: losing a dot of 1% of the ink still scores 0.99.

A candidate that passes all three is kept. With several candidates (greedy
plus samples), the one with the fewest anchors among those that pass wins,
because the goal is the simplest drawing that still looks the same. If none
passes, a rule-based simplifier (Inkscape, or RDP + Schneider when Inkscape is
not installed) cleans the input instead, and if even that fails the check the
input is returned unchanged, so the result never looks different from the input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .doc import Doc, n_anchors
from .render import Prepared, compare, prepare
from .tokenizer import EOS, decode


@dataclass
class Check:
    """Thresholds chosen on 300 validation pairs (results/eval/stage_a_single_path_v2_val_calib).

    IoU is set low on purpose: a traced input is itself off by IoU 0.93 to 0.98
    from the clean drawing, so a perfect cleanup of it scores that against the
    input, and a 0.97 threshold would reject a third of them. The thick
    difference does the real guarding: a perfect output scores about 0 on it.
    """
    min_iou: float = 0.93
    min_color_iou: float = 0.95
    max_thick: float = 0.002     # thick-difference pixels as a share of the input's inked pixels
    size: int = 256              # render size of the check
    radius: int = 1              # erosion before counting thick difference (pixels at ``size``)


def _erode(m: np.ndarray) -> np.ndarray:
    """Pixels whose whole 3x3 neighbourhood is set."""
    p = np.pad(m, 1, constant_values=False)
    out = m.copy()
    h, w = m.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out &= p[dy:dy + h, dx:dx + w]
    return out


def check_scores(cand: Doc, ref: Prepared, size: int, radius: int = 1) -> Dict[str, float]:
    """IoU, colour IoU and thick difference of a candidate against a prepared input render.

    ``thick`` erodes the disagreement ``radius`` times; ``thick2`` always erodes
    twice, which tolerates the 1 to 2 pixel boundary shifts of a traced input.
    """
    pc = prepare(cand, size)
    s = compare(pc, ref, size)
    a, b = pc.rgba[..., 3] > 0.5, ref.rgba[..., 3] > 0.5
    ink = max(1, int(b.sum()))
    x = a ^ b
    er = []
    for _ in range(max(radius, 2)):
        x = _erode(x)
        er.append(float(x.sum()) / ink)
    return {"iou": s["iou"], "color_iou": s["color_iou"], "thick": er[radius - 1], "thick2": er[1]}


def passes(s: Dict[str, float], c: Check) -> bool:
    return s["iou"] >= c.min_iou and s["color_iou"] >= c.min_color_iou and s["thick"] <= c.max_thick


def completed_candidate(tokens, vocab):
    """Only finished sequences can be accepted by the deployed render check."""
    return decode(tokens, vocab) if tokens and tokens[-1] == EOS else None


def choose(cands: Sequence[Optional[Doc]], ref: Prepared, c: Check):
    """Index of the candidate to keep (fewest anchors among those that pass, ties to the
    better IoU) and every candidate's scores. Index None when nothing passes."""
    scored = []
    for k, d in enumerate(cands):
        if d is None or not d.shapes:
            scored.append(None)
            continue
        scored.append(check_scores(d, ref, c.size, c.radius))
    ok = [k for k, s in enumerate(scored) if s is not None and passes(s, c)]
    if not ok:
        return None, scored
    best = min(ok, key=lambda k: (n_anchors(cands[k]), -scored[k]["iou"]))
    return best, scored


@dataclass
class Result:
    doc: Doc
    source: str                  # "model", "model sample", "fallback <name>" or "input"
    scores: Optional[Dict[str, float]]
    n_passed: int                # model candidates that passed the check


class Cleaner:
    """Load a checkpoint once, then clean batches of normalized Docs.

        cl = Cleaner("runs/stage_a_single_path_v2/last.pt")
        results = cl.clean([normalize(svg) for svg in svgs])
    """

    def __init__(self, ckpt: str, device: Optional[str] = None, check: Check = Check(),
                 fallback: Optional[str] = "auto", samples: int = 0, temperature: float = 0.7,
                 top_p: float = 0.95, batch: int = 24):
        import torch

        from .model import ModelConfig, Seq2Seq
        from .tokenizer import Vocab

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt, map_location=self.device)
        self.cfg, self.vocab = ck["config"], Vocab(**ck["vocab"])
        self.model = Seq2Seq(ModelConfig(**ck["model_config"])).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.check, self.samples, self.temperature, self.top_p, self.batch = check, samples, temperature, top_p, batch
        if fallback == "auto":
            from .baselines.external import inkscape_path
            fallback = "inkscape:0.002" if inkscape_path() else "rdp_schneider:1.0"
        self.fallback = fallback

    def _generate(self, docs: List[Doc]) -> List[List[Optional[Doc]]]:
        """Greedy output plus ``samples`` sampled outputs per input; [] for inputs the model cannot read."""
        from .data import collate
        from .tokenizer import TokenizeError, encode, roles

        torch, d = self.torch, self.cfg["data"]
        items, where = [], []
        for k, doc in enumerate(docs):
            try:
                t = encode(doc, self.vocab)
            except TokenizeError:
                continue
            if len(t) > d["max_src_len"]:
                continue  # longer than anything seen in training: leave it to the fallback
            r = roles(t, self.vocab)
            items.append({"src": np.asarray(t), "src_role": np.asarray(r), "tgt": np.asarray(t[:2]),
                          "tgt_role": np.asarray(r[:2]), "pair_id": str(k), "source": ""})
            where.append(k)
        out: List[List[Optional[Doc]]] = [[] for _ in docs]
        order = sorted(range(len(items)), key=lambda i: len(items[i]["src"]))
        gen = torch.Generator(device=self.device).manual_seed(0)
        amp = self.device.type == "cuda"
        for b0 in range(0, len(order), self.batch):
            ks = order[b0:b0 + self.batch]
            b = collate([items[i] for i in ks])
            src, srole = b["src"].to(self.device), b["src_role"].to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp):
                runs = [self.model.generate(src, srole, self.vocab, max_len=d["max_tgt_len"])]
                if self.samples:
                    rep = self.model.generate(src.repeat_interleave(self.samples, 0),
                                              srole.repeat_interleave(self.samples, 0), self.vocab,
                                              max_len=d["max_tgt_len"], temperature=self.temperature,
                                              top_p=self.top_p, generator=gen)
                    runs += [rep[j::self.samples] for j in range(self.samples)]
            for j, i in enumerate(ks):
                out[where[i]] = [completed_candidate(r[j], self.vocab) for r in runs]
        return out

    def split(self, doc: Doc, cap: Optional[int] = None, balanced: bool = False) -> List[Doc]:
        """Cut a drawing too long for the model into runs of consecutive shapes that fit.

        Shapes stay in drawing order and each run is a contiguous slice, so putting the
        cleaned runs back one after another keeps every overlap and stacking exactly as
        it was. A shape that alone exceeds the cap becomes a run of its own; the model
        skips it and the fallback cleans it. Shapes are never cut, since contours and
        their holes must stay together for the fill to stay the same.

        Greedy packing fills each run up to the cap, which leaves runs right at the edge
        of what the model was trained on. With ``balanced``, the drawing is cut into the
        same number of runs, but with the longest run as short as possible. On 300 long
        emoji the two came out even (results/eval/split_long_v2), so greedy stays the default.
        """
        from .tokenizer import TokenizeError, encode

        cap = cap or self.cfg["data"]["max_src_len"]
        sizes = []
        for sh in doc.shapes:
            try:
                sizes.append(len(encode(Doc([sh], doc.grid), self.vocab)) - 2)  # without BOS / EOS
            except TokenizeError:
                sizes.append(cap + 1)

        def cuts(limit):
            groups, cur, used = [], [], 2
            for k, n in enumerate(sizes):
                if cur and used + n > limit:
                    groups.append(cur)
                    cur, used = [], 2
                cur.append(k)
                used += n
            if cur:
                groups.append(cur)
            return groups

        groups = cuts(cap)
        if balanced and len(groups) > 1:
            lo, hi = 2 + max(min(n, cap) for n in sizes), cap
            while lo < hi:  # smallest limit that needs no more runs than the cap does
                mid = (lo + hi) // 2
                if len(cuts(mid)) <= len(groups):
                    hi = mid
                else:
                    lo = mid + 1
            groups = cuts(lo)
        return [Doc([doc.shapes[k] for k in g], doc.grid) for g in groups]

    def clean(self, docs: List[Doc], split_long: bool = True, balanced: bool = False) -> List[Result]:
        """Clean each drawing. With ``split_long``, a drawing longer than the model's input
        cap is cut by ``split`` (balanced or greedy), its runs are cleaned (each with its own check and
        fallback), and the joined result must pass the check against the whole input;
        otherwise the whole drawing goes to the fallback as before."""
        from .tokenizer import TokenizeError, encode

        if not split_long:
            return self._clean(docs)
        cap = self.cfg["data"]["max_src_len"]
        long_k, parts, owner = [], [], []
        for k, doc in enumerate(docs):
            try:
                n = len(encode(doc, self.vocab))
            except TokenizeError:
                continue
            if n > cap and len(doc.shapes) > 1:
                runs = self.split(doc, cap, balanced)
                if len(runs) > 1:
                    long_k.append(k)
                    parts += runs
                    owner += [k] * len(runs)
        is_long = set(long_k)
        results = self._clean([d for k, d in enumerate(docs) if k not in is_long])
        it = iter(results)
        out: List[Optional[Result]] = [None if k in is_long else next(it) for k in range(len(docs))]
        if not long_k:
            return out
        part_res = self._clean(parts)
        whole_fallback = []
        for k in long_k:
            mine = [r for r, o in zip(part_res, owner) if o == k]
            joined = Doc([s for r in mine for s in r.doc.shapes], docs[k].grid)
            ref = prepare(docs[k], self.check.size)
            s = check_scores(joined, ref, self.check.size, self.check.radius)
            if s is not None and passes(s, self.check):
                kinds = sorted({r.source.split(" ")[0] for r in mine})
                out[k] = Result(joined, f"split into {len(mine)} ({'+'.join(kinds)})", s,
                                sum(r.n_passed for r in mine))
            else:
                whole_fallback.append(k)
        if whole_fallback:
            for k, r in zip(whole_fallback, self._clean([docs[k] for k in whole_fallback], skip_model=True)):
                out[k] = r
        return out

    def _clean(self, docs: List[Doc], skip_model: bool = False) -> List[Result]:
        from .baselines import run_baseline

        cands = [[] for _ in docs] if skip_model else self._generate(docs)
        results: List[Optional[Result]] = [None] * len(docs)
        need_fallback = []
        for k, (doc, cs) in enumerate(zip(docs, cands)):
            ref = prepare(doc, self.check.size)
            best, scored = choose(cs, ref, self.check) if cs else (None, [])
            n_ok = sum(1 for s in scored if s is not None and passes(s, self.check))
            if best is not None:
                results[k] = Result(cs[best], "model" if best == 0 else "model sample", scored[best], n_ok)
            else:
                need_fallback.append((k, ref, n_ok))
        if need_fallback and self.fallback:
            name, _, val = self.fallback.partition(":")
            fb = run_baseline(name, float(val) if val else None, [docs[k] for k, _, _ in need_fallback])
            still = []
            for (k, ref, n_ok), d in zip(need_fallback, fb):
                s = check_scores(d, ref, self.check.size, self.check.radius) if d is not None and d.shapes else None
                if s is not None and passes(s, self.check):
                    results[k] = Result(d, f"fallback {self.fallback}", s, n_ok)
                else:
                    still.append((k, ref, n_ok))
            need_fallback = still
        for k, _, n_ok in need_fallback:
            results[k] = Result(docs[k], "input", None, n_ok)
        return results
