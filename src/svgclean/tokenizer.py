"""Tokenizer: normalized Doc <-> token sequence, plus the grammar every sequence follows.

Sequence layout (one token per symbol, absolute integer coordinates):

    BOS
    PALETTE  r g b  r g b  ...  END_PALETTE         per-drawing palette, colours in order of first use
    PATH   COL_k [EVENODD]  M x y  (L x y | C x1 y1 x2 y2 x y)*  Z  (M ... Z)*
    CIRCLE COL_k cx cy r
    RECT   COL_k x y w h
    ...
    EOS

Why a per-drawing palette: colour vectorizers return many near-duplicate
colours (#dc2e44 and #db2f44 for one region). With a palette, merging them is an
explicit, visible step: the clean palette is shorter and several messy shapes
point at one entry. Channels are exact 8-bit values, so clean colours survive
the round trip unchanged; an icon's palette is one entry.

Each contour's closing line is left implicit (Z draws it), exactly as the SVG
writer does, so a token sequence and the SVG text agree anchor for anchor.

Inline colours (``Vocab(inline_color=True)``, used from the second stage C run on):

    BOS
    PATH   r g b [EVENODD]  M x y ... Z ...
    CIRCLE r g b cx cy r
    RECT   r g b x y w h
    EOS

The palette layout makes the model write every colour before any shape, in
order of first use by the canonical shape order, so it has to plan the whole
shape order up front; the first stage C model mostly copied the input's palette
order instead and painted right colours on wrong shapes. With the colour
written on the shape itself, keeping a shape's colour is a local copy from the
matching input shape. It costs two tokens per shape over a palette reference
and saves the palette header (an icon gets two tokens shorter). The flag is part
of the vocabulary saved in every checkpoint, and token files record which
layout they were written in.

``Grammar`` is a small state machine over this layout. It gives every token a
role (structure, red/green/blue channel, palette reference, x, y, first handle
x, ..., circle radius) for the model's role embedding, and at generation time it
lists the tokens allowed next, so constrained decoding can only produce
sequences that parse.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .doc import Contour, Doc, Seg, Shape

PAD, BOS, EOS, PALETTE, END_PALETTE, PATH, CIRCLE, RECT, EVENODD, M, L, C, Z = range(13)
N_SPECIAL = 13
SPECIAL_NAMES = ["<pad>", "<bos>", "<eos>", "PALETTE", "END_PALETTE", "PATH", "CIRCLE", "RECT",
                 "EVENODD", "M", "L", "C", "Z"]

# token roles (embedded alongside the token so the model knows what a number means)
(R_PAD, R_STRUCT, R_CH_R, R_CH_G, R_CH_B, R_COL, R_X, R_Y, R_H1X, R_H1Y, R_H2X, R_H2Y,
 R_CX, R_CY, R_R, R_RX, R_RY, R_RW, R_RH) = range(19)
N_ROLES = 19
ROLE_NAMES = ["pad", "struct", "red", "green", "blue", "colour", "x", "y", "h1x", "h1y", "h2x", "h2y",
              "cx", "cy", "r", "rect_x", "rect_y", "rect_w", "rect_h"]


class TokenizeError(ValueError):
    pass


@dataclass(frozen=True)
class Vocab:
    grid: int = 256
    margin: int = 32
    max_colors: int = 64
    inline_color: bool = False     # colour on each shape instead of a palette header

    @property
    def layout(self) -> str:
        return "inline" if self.inline_color else "palette"

    @property
    def col0(self) -> int:
        return N_SPECIAL

    @property
    def chan0(self) -> int:
        return N_SPECIAL + self.max_colors

    @property
    def coord0(self) -> int:
        return self.chan0 + 256

    @property
    def cmin(self) -> int:
        return -self.margin

    @property
    def cmax(self) -> int:
        return self.grid + self.margin

    @property
    def size(self) -> int:
        return self.coord0 + (self.cmax - self.cmin + 1)

    # ---- token <-> value
    def coord(self, v: float) -> int:
        iv = int(round(v))
        if iv < self.cmin or iv > self.cmax:
            raise TokenizeError(f"coordinate {v} outside [{self.cmin}, {self.cmax}]")
        return self.coord0 + iv - self.cmin

    def coord_value(self, t: int) -> int:
        return t - self.coord0 + self.cmin

    def is_coord(self, t: int) -> bool:
        return t >= self.coord0

    def is_chan(self, t: int) -> bool:
        return self.chan0 <= t < self.coord0

    def is_col(self, t: int) -> bool:
        return self.col0 <= t < self.chan0

    def name(self, t: int) -> str:
        if t < N_SPECIAL:
            return SPECIAL_NAMES[t]
        if self.is_col(t):
            return f"COL{t - self.col0}"
        if self.is_chan(t):
            return f"ch{t - self.chan0}"
        return str(self.coord_value(t))

    def ranges(self) -> dict:
        return {"col": (self.col0, self.chan0 - 1), "chan": (self.chan0, self.coord0 - 1),
                "coord": (self.coord0, self.size - 1)}


def _hex_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#").lower()
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def encode(doc: Doc, vocab: Vocab) -> List[int]:
    """Doc -> token ids. Raises TokenizeError if it does not fit the vocabulary."""
    if doc.grid != vocab.grid:
        raise TokenizeError(f"doc grid {doc.grid} != vocab grid {vocab.grid}")
    palette: List[str] = []
    for sh in doc.shapes:
        f = sh.fill.lower()
        if f not in palette:
            palette.append(f)
    if len(palette) > vocab.max_colors:
        raise TokenizeError(f"{len(palette)} colours > {vocab.max_colors}")
    if vocab.inline_color:
        t = [BOS]
    else:
        t = [BOS, PALETTE]
        for f in palette:
            t += [vocab.chan0 + c for c in _hex_rgb(f)]
        t.append(END_PALETTE)
    for sh in doc.shapes:
        if vocab.inline_color:
            col = [vocab.chan0 + c for c in _hex_rgb(sh.fill)]
        else:
            col = [vocab.col0 + palette.index(sh.fill.lower())]
        if sh.kind == "circle":
            t += [CIRCLE] + col + [vocab.coord(v) for v in sh.params]
        elif sh.kind == "rect":
            t += [RECT] + col + [vocab.coord(v) for v in sh.params]
        else:
            t += [PATH] + col
            if sh.fill_rule == "evenodd":
                t.append(EVENODD)
            for c in sh.contours:
                segs = c.segs
                if segs and segs[-1].kind == "L" and segs[-1].end == c.start:
                    segs = segs[:-1]
                if not segs:
                    raise TokenizeError("contour with no segment")
                t += [M, vocab.coord(c.start[0]), vocab.coord(c.start[1])]
                for s in segs:
                    t.append(L if s.kind == "L" else C)
                    for p in s.pts:
                        t += [vocab.coord(p[0]), vocab.coord(p[1])]
                t.append(Z)
    t.append(EOS)
    return t


class Grammar:
    """State machine over the token layout: roles for consumed tokens, allowed next tokens."""

    def __init__(self, vocab: Vocab):
        self.v = vocab
        self.state = "bos"
        self.pending: List[int] = []   # roles of the coordinates/channels still owed
        self.n_colors = 0
        self.n_shapes = 0
        self.n_segs = 0                # segments in the current contour
        self._kind = None              # PATH, CIRCLE or RECT of the current shape

    @property
    def done(self) -> bool:
        return self.state == "done"

    def allowed(self) -> List[Tuple[int, int]]:
        """Inclusive token-id ranges that may come next."""
        v = self.v
        if self.pending:
            head = self.pending[0]
            if head in (R_CH_R, R_CH_G, R_CH_B):
                return [(v.chan0, v.coord0 - 1)]
            return [(v.coord0, v.size - 1)]
        s = self.state
        if s == "bos":
            return [(BOS, BOS)]
        if s == "pal_open":
            return [(PALETTE, PALETTE)]
        if s == "pal":
            out = []
            if self.n_colors < v.max_colors:
                out.append((v.chan0, v.coord0 - 1))
            if self.n_colors >= 1:
                out.append((END_PALETTE, END_PALETTE))
            return out
        if s == "shape":
            out = [(PATH, RECT)]
            if self.n_shapes >= 1:
                out.append((EOS, EOS))
            return out
        if s == "col":
            return [(v.col0, v.col0 + self.n_colors - 1)]
        if s == "path_head":
            return [(EVENODD, EVENODD), (M, M)]
        if s == "need_m":
            return [(M, M)]
        if s == "seg_first":
            return [(L, C)]
        if s == "seg":
            return [(L, Z)]
        if s == "after_z":
            return [(M, M), (PATH, RECT), (EOS, EOS)]
        return [(PAD, PAD)]  # done

    def step(self, t: int) -> int:
        """Consume one token, return its role. Raises TokenizeError if it is not allowed."""
        if not any(lo <= t <= hi for lo, hi in self.allowed()):
            raise TokenizeError(f"token {self.v.name(t)} not allowed in state {self.state}")
        v = self.v
        if self.pending:
            role = self.pending.pop(0)
            if role == R_CH_B:
                if self.state == "col_inline":   # the shape's own colour is complete
                    self._after_colour()
                else:
                    self.n_colors += 1
            return role
        s = self.state
        if s == "bos":
            self.state = "shape" if v.inline_color else "pal_open"
        elif s == "pal_open":
            self.state = "pal"
        elif s == "pal":
            if t == END_PALETTE:
                self.state = "shape"
            else:
                self.pending = [R_CH_G, R_CH_B]
                return R_CH_R
        elif s in ("shape", "after_z") and t in (PATH, CIRCLE, RECT):
            self.n_shapes += 1
            self._kind = t
            if v.inline_color:
                self.state = "col_inline"
                self.pending = [R_CH_R, R_CH_G, R_CH_B]
            else:
                self.state = "col"
        elif s == "col":
            self._after_colour()
            return R_COL
        elif t == EVENODD:
            self.state = "need_m"
        elif t == M:
            self.pending = [R_X, R_Y]
            self.n_segs = 0
            self.state = "seg_first"
        elif t == L:
            self.pending = [R_X, R_Y]
            self.n_segs += 1
            self.state = "seg"
        elif t == C:
            self.pending = [R_H1X, R_H1Y, R_H2X, R_H2Y, R_X, R_Y]
            self.n_segs += 1
            self.state = "seg"
        elif t == Z:
            self.state = "after_z"
        elif t == EOS:
            self.state = "done"
        return R_STRUCT


    def _after_colour(self):
        if self._kind == PATH:
            self.state = "path_head"
        elif self._kind == CIRCLE:
            self.pending = [R_CX, R_CY, R_R]
            self.state = "shape"
        else:
            self.pending = [R_RX, R_RY, R_RW, R_RH]
            self.state = "shape"


def roles(tokens: Sequence[int], vocab: Vocab) -> List[int]:
    """Role of every token of a complete or partial sequence (raises on a grammar error)."""
    g = Grammar(vocab)
    return [g.step(int(t)) for t in tokens]


def decode(tokens: Sequence[int], vocab: Vocab, strict: bool = False) -> Doc:
    """Token ids -> Doc. Stops at EOS; with strict=False an unfinished tail is dropped."""
    g = Grammar(vocab)
    palette: List[str] = []
    shapes: List[Shape] = []
    cur_shape: Optional[Shape] = None
    contour_start = None
    segs: List[Seg] = []
    buf: List[int] = []
    chan: List[int] = []
    seg_kind = None
    kind = None

    def close_contour():
        nonlocal segs, contour_start
        if cur_shape is not None and contour_start is not None and segs:
            if segs[-1].end != contour_start:
                segs.append(Seg("L", (contour_start,)))
            cur_shape.contours.append(Contour(contour_start, segs))
        segs, contour_start = [], None

    try:
        for t in tokens:
            t = int(t)
            role = g.step(t)
            if role in (R_CH_R, R_CH_G, R_CH_B):
                chan.append(t - vocab.chan0)
                if len(chan) < 3:
                    continue
                colour = "#" + "".join(f"{c:02x}" for c in chan)
                chan = []
                if not vocab.inline_color:
                    palette.append(colour)
                    continue
            if role == R_COL or (vocab.inline_color and role == R_CH_B):
                fill = colour if vocab.inline_color else palette[t - vocab.col0]
                if kind == PATH:
                    cur_shape = Shape("path", [], (), fill, "nonzero")
                    shapes.append(cur_shape)
                else:
                    cur_shape = Shape("circle" if kind == CIRCLE else "rect", [], (), fill)
                buf = []
                continue
            if role >= R_X:  # a coordinate
                buf.append(vocab.coord_value(t))
                if role in (R_CX, R_CY, R_R, R_RX, R_RY, R_RW, R_RH):
                    if (kind == CIRCLE and len(buf) == 3) or (kind == RECT and len(buf) == 4):
                        cur_shape.params = tuple(float(b) for b in buf)
                        shapes.append(cur_shape)
                        buf = []
                    continue
                need = 6 if seg_kind == "C" else 2
                if len(buf) == need:
                    pts = [(float(buf[i]), float(buf[i + 1])) for i in range(0, need, 2)]
                    if seg_kind == "M":
                        contour_start = pts[0]
                    else:
                        segs.append(Seg(seg_kind, tuple(pts)))
                    buf = []
                continue
            # structural token
            if t in (PATH, CIRCLE, RECT):
                close_contour()
                kind = t
            elif t == EVENODD:
                cur_shape.fill_rule = "evenodd"
            elif t == M:
                close_contour()
                seg_kind = "M"
            elif t in (L, C):
                seg_kind = "L" if t == L else "C"
            elif t == Z:
                close_contour()
            elif t == EOS:
                break
    except TokenizeError:
        if strict:
            raise
    # an unfinished tail (no Z, or a circle missing its radius) is dropped
    return Doc([s for s in shapes if s.kind != "path" or s.contours], vocab.grid)
