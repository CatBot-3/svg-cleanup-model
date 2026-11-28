"""Synthetic corruptions: turn a clean canonical Doc into a messy Doc that looks the same.

Each operation imitates one kind of mess seen in real SVGs. Some are exact
(the picture is unchanged up to quantization), some are approximate on purpose
(jitter, broken joins, polylines), and every one is guarded by a render check
against the clean drawing so a pair never teaches the model to change the
picture.

Exact operations and why they are exact:
* ``subdivide``: de Casteljau splitting reproduces the same curve.
* ``straight_curves``: a cubic with both handles on its chord, at 1/3 and 2/3,
  traces the chord.
* ``chord_fragment``: cutting a contour along a chord between two anchors
  into two contours that share the chord in opposite directions. Winding
  numbers add, and the two chord copies cancel, so the summed winding (and so
  the fill, under nonzero and even-odd alike) is unchanged inside one element.
* ``restart_shuffle``: start point, contour order within an element, and
  reversing every contour of an element at once (winding n becomes -n, which
  nonzero and even-odd both treat the same) never change the fill.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .doc import Contour, Doc, Seg, Shape
from .geometry import (anchor_tangents, bboxes_overlap, circle_contour, contour_depths,
                       contour_poly, cubic_eval, is_smooth_join, rect_contour,
                       reverse_contour, rotate_contour, shape_bbox, split_cubic)
from .normalize import quantize_doc

Op = Callable[[Doc, random.Random], Doc]


def _paths(doc: Doc):
    return [s for s in doc.shapes if s.kind == "path"]


# ---------------------------------------------------------------- exact ops

def op_subdivide(doc: Doc, rng: random.Random, frac: Optional[float] = None) -> Doc:
    """Insert redundant anchors by splitting segments at random parameters."""
    frac = frac if frac is not None else rng.uniform(0.15, 0.6)
    doc = doc.copy()
    for sh in _paths(doc):
        for ci, c in enumerate(sh.contours):
            cur = c.start
            new: List[Seg] = []
            for s in c.segs:
                if rng.random() < frac:
                    t = rng.uniform(0.25, 0.75)
                    if s.kind == "L":
                        m = (cur[0] + (s.end[0] - cur[0]) * t, cur[1] + (s.end[1] - cur[1]) * t)
                        new += [Seg("L", (m,)), Seg("L", (s.end,))]
                    else:
                        a, b = split_cubic(cur, *s.pts, t)
                        new += [Seg("C", a[1:]), Seg("C", b[1:])]
                else:
                    new.append(s)
                cur = s.end
            sh.contours[ci] = Contour(c.start, new)
    return doc


def op_straight_curves(doc: Doc, rng: random.Random) -> Doc:
    """Write some lines as cubics (handles on the chord), as many exporters do."""
    p = rng.uniform(0.2, 0.8)
    doc = doc.copy()
    for sh in _paths(doc):
        for c in sh.contours:
            cur = c.start
            for k, s in enumerate(c.segs):
                if s.kind == "L" and rng.random() < p:
                    e = s.end
                    h1 = (cur[0] + (e[0] - cur[0]) / 3, cur[1] + (e[1] - cur[1]) / 3)
                    h2 = (cur[0] + (e[0] - cur[0]) * 2 / 3, cur[1] + (e[1] - cur[1]) * 2 / 3)
                    c.segs[k] = Seg("C", (h1, h2, e))
                cur = s.end
    return doc


def op_chord_fragment(doc: Doc, rng: random.Random) -> Doc:
    """Cut one or more contours into two pieces along a chord between anchors."""
    doc = doc.copy()
    for sh in _paths(doc):
        out = []
        for c in sh.contours:
            n = len(c.segs)
            if n >= 4 and rng.random() < 0.5:
                i = rng.randrange(n)
                j = (i + rng.randint(2, n - 2)) % n
                i, j = min(i, j), max(i, j)
                anchors = c.anchors()
                a_segs = [s.copy() for s in c.segs[i:j]] + [Seg("L", (anchors[i],))]
                b_segs = [s.copy() for s in c.segs[j:] + c.segs[:i]] + [Seg("L", (anchors[j],))]
                out += [Contour(anchors[i], a_segs), Contour(anchors[j], b_segs)]
            else:
                out.append(c)
        sh.contours = out
    return doc


def op_restart_shuffle(doc: Doc, rng: random.Random) -> Doc:
    """Random start anchors, contour order, element direction and (safe) element order."""
    doc = doc.copy()
    for sh in _paths(doc):
        flip = rng.random() < 0.5
        cs = []
        for c in sh.contours:
            if flip:
                c = reverse_contour(c)
            cs.append(rotate_contour(c, rng.randrange(len(c.segs))))
        rng.shuffle(cs)
        sh.contours = cs
    # random topological order: shapes that overlap with different fills keep their order
    n = len(doc.shapes)
    boxes = [shape_bbox(s) for s in doc.shapes]
    must = {(i, j) for i in range(n) for j in range(i + 1, n)
            if doc.shapes[i].fill != doc.shapes[j].fill and bboxes_overlap(boxes[i], boxes[j])}
    remaining = list(range(n))
    order = []
    while remaining:
        free = [j for j in remaining if not any((i, j) in must for i in remaining if i != j)]
        k = rng.choice(free)
        order.append(k)
        remaining.remove(k)
    doc.shapes = [doc.shapes[k] for k in order]
    return doc


# ---------------------------------------------------------------- structural ops (render-checked)

def _components(contours: List[Contour]) -> List[List[int]]:
    """Group contours into top-level outer contours plus everything nested inside them."""
    polys = [contour_poly(c) for c in contours]
    depths = contour_depths(contours, polys)
    from .geometry import winding_number
    roots = [i for i, d in enumerate(depths) if d == 0]
    groups = {r: [r] for r in roots}
    for i, d in enumerate(depths):
        if d == 0:
            continue
        p = polys[i][0]
        for r in roots:
            if winding_number(p, polys[r]) != 0:
                groups[r].append(i)
                break
        else:
            groups.setdefault(i, [i])
    return list(groups.values())


def op_explode(doc: Doc, rng: random.Random) -> Doc:
    """Split path elements into one element per connected piece (fragmented paths)."""
    shapes = []
    for sh in doc.shapes:
        if sh.kind != "path" or len(sh.contours) < 2 or rng.random() < 0.3:
            shapes.append(sh.copy())
            continue
        for g in _components(sh.contours):
            shapes.append(Shape("path", [sh.contours[i].copy() for i in g], (), sh.fill, sh.fill_rule))
    return Doc(shapes, doc.grid)


def op_primitive_to_path(doc: Doc, rng: random.Random) -> Doc:
    """Convert circles to 4 cubics and rects to 4 lines."""
    shapes = []
    for sh in doc.shapes:
        if sh.kind == "circle":
            shapes.append(Shape("path", [circle_contour(*sh.params)], (), sh.fill, sh.fill_rule))
        elif sh.kind == "rect":
            shapes.append(Shape("path", [rect_contour(*sh.params)], (), sh.fill, sh.fill_rule))
        else:
            shapes.append(sh.copy())
    return Doc(shapes, doc.grid)


def op_duplicate(doc: Doc, rng: random.Random) -> Doc:
    """Stack an exact copy of one element on top of itself (invisible redundancy)."""
    doc = doc.copy()
    if not doc.shapes:
        return doc
    k = rng.randrange(len(doc.shapes))
    doc.shapes.insert(k + 1, doc.shapes[k].copy())
    return doc


# ---------------------------------------------------------------- approximate ops

def op_jitter(doc: Doc, rng: random.Random, sigma: Optional[float] = None) -> Doc:
    """Move anchors slightly (dragging their handles along) and wiggle handles."""
    sigma = sigma if sigma is not None else rng.uniform(0.4, 1.2) * doc.grid / 256
    doc = doc.copy()
    for sh in _paths(doc):
        for ci, c in enumerate(sh.contours):
            n = len(c.segs)
            d = [(rng.uniform(-sigma, sigma), rng.uniform(-sigma, sigma)) for _ in range(n)]
            anchors = c.anchors()
            new_anchor = [(a[0] + dx, a[1] + dy) for a, (dx, dy) in zip(anchors, d)]
            segs = []
            for i, s in enumerate(c.segs):
                j = (i + 1) % n
                if s.kind == "L":
                    segs.append(Seg("L", (new_anchor[j],)))
                else:
                    h1, h2, _ = s.pts
                    hs = sigma * 0.5
                    h1 = (h1[0] + d[i][0] + rng.uniform(-hs, hs), h1[1] + d[i][1] + rng.uniform(-hs, hs))
                    h2 = (h2[0] + d[j][0] + rng.uniform(-hs, hs), h2[1] + d[j][1] + rng.uniform(-hs, hs))
                    segs.append(Seg("C", (h1, h2, new_anchor[j])))
            sh.contours[ci] = Contour(new_anchor[0], segs)
    return doc


def _rot(p, center, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    x, y = p[0] - center[0], p[1] - center[1]
    return (center[0] + ca * x - sa * y, center[1] + sa * x + ca * y)


def op_break_smooth(doc: Doc, rng: random.Random, max_deg: float = 9.0) -> Doc:
    """Rotate one handle at some smooth anchors so the join gets a small kink."""
    doc = doc.copy()
    for sh in _paths(doc):
        for c in sh.contours:
            n = len(c.segs)
            tans = anchor_tangents(c)
            anchors = c.anchors()
            for i in range(n):
                s = c.segs[i]
                if s.kind != "C" or not is_smooth_join(*tans[i]) or rng.random() < 0.5:
                    continue
                ang = math.radians(rng.uniform(2.0, max_deg)) * rng.choice((-1, 1))
                h1, h2, e = s.pts
                c.segs[i] = Seg("C", (_rot(h1, anchors[i], ang), h2, e))
    return doc


def op_polylineize(doc: Doc, rng: random.Random) -> Doc:
    """Replace some curves by short line segments, as low-quality exporters do."""
    p = rng.uniform(0.2, 0.7)
    doc = doc.copy()
    for sh in _paths(doc):
        for ci, c in enumerate(sh.contours):
            cur = c.start
            new = []
            for s in c.segs:
                if s.kind == "C" and rng.random() < p:
                    k = rng.randint(3, 8)
                    pts = cubic_eval(cur, *s.pts, np.arange(1, k + 1) / k)
                    new += [Seg("L", ((float(x), float(y)),)) for x, y in pts[:-1]] + [Seg("L", (s.end,))]
                else:
                    new.append(s)
                cur = s.end
            sh.contours[ci] = Contour(c.start, new)
    return doc


# ---------------------------------------------------------------- colour ops

def _shift_color(hexcol: str, rng: random.Random, max_delta: int) -> str:
    h = hexcol.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    while True:
        d = [rng.randint(-max_delta, max_delta) for _ in range(3)]
        if any(d):
            break
    return "#" + "".join(f"{min(255, max(0, v + dv)):02x}" for v, dv in zip(rgb, d))


def op_palette_fragment(doc: Doc, rng: random.Random) -> Doc:
    """Palette fragmentation: one colour region becomes several pieces in near-identical colours.

    Colour vectorizers quantize colours per region, so one flat area of the
    original often comes back as several shapes that differ by a few levels per
    channel (#dc2e44 next to #db2f44). Shifts stay within 6/255 per channel,
    below what the eye (and the colour check) notices; 30% of pieces keep the
    exact colour so the original is usually still present for the model to snap to.
    """
    shapes = []
    for sh in doc.shapes:
        if sh.kind != "path" or rng.random() < 0.5:
            shapes.append(sh.copy())
            continue
        groups = _components(sh.contours) if len(sh.contours) > 1 and rng.random() < 0.6 \
            else [list(range(len(sh.contours)))]
        for g in groups:
            fill = _shift_color(sh.fill, rng, rng.randint(1, 6)) if rng.random() < 0.7 else sh.fill
            shapes.append(Shape("path", [sh.contours[i].copy() for i in g], (), fill, sh.fill_rule))
    return Doc(shapes, doc.grid)


def op_stacked_layers(doc: Doc, rng: random.Random, size: int = 128) -> Doc:
    """Stacked layers: fill in holes that shapes painted later cover completely.

    Designers usually cut a hole where a detail sits (the face has holes for the
    eyes); vectorizers in "stacked" mode instead paint the face solid and the
    eyes on top. The picture is the same because the hole is hidden either way.
    A hole is filled only if at most 2% of it is left uncovered at 128 px.
    """
    from .render import render_alpha
    out = doc.copy()
    n = len(out.shapes)
    for i, sh in enumerate(out.shapes):
        if sh.kind != "path" or i == n - 1 or len(sh.contours) < 2 or rng.random() < 0.3:
            continue
        depths = contour_depths(sh.contours)
        holes = [k for k, d in enumerate(depths) if d % 2 == 1]
        if not holes:
            continue
        cover = render_alpha(Doc([s.copy() for s in out.shapes[i + 1:]], doc.grid), size) > 0.5
        keep = []
        for k, c in enumerate(sh.contours):
            if k in holes:
                m = render_alpha(Doc([Shape("path", [c])], doc.grid), size) > 0.5
                if m.sum() and (m & ~cover).sum() <= 0.02 * m.sum():
                    continue  # hidden hole: drop it, the shape becomes solid underneath
            keep.append(c)
        sh.contours = keep
    return out


OPS: Dict[str, Tuple[Op, float]] = {
    # name: (function, probability of being picked when drawing a mess recipe)
    "subdivide": (op_subdivide, 0.8),
    "straight_curves": (op_straight_curves, 0.3),
    "chord_fragment": (op_chord_fragment, 0.35),
    "explode": (op_explode, 0.35),
    "duplicate": (op_duplicate, 0.15),
    "jitter": (op_jitter, 0.5),
    "break_smooth": (op_break_smooth, 0.4),
    "polylineize": (op_polylineize, 0.35),
}
# only drawn for multi-colour drawings (emoji): on a black icon a near-black
# fragment is not the mess vectorizers make
COLOR_OPS: Dict[str, Tuple[Op, float]] = {
    "palette_fragment": (op_palette_fragment, 0.45),
    "stacked_layers": (op_stacked_layers, 0.45),
}
GUARDED = {"explode", "jitter", "break_smooth", "polylineize", "palette_fragment", "stacked_layers"}


def scores(a: Doc, b, size: int = 256) -> Dict[str, float]:
    """Shape IoU and colour IoU of two docs (see render.compare); b may be a render.prepare()d reference."""
    from .render import compare
    return compare(a, b, size)


def _iou(a: Doc, b: Doc, size: int = 256) -> float:
    return scores(a, b, size)["iou"]


def _ok(s: Dict[str, float], min_iou: float, min_color_iou: float) -> bool:
    return s["iou"] >= min_iou and s["color_iou"] >= min_color_iou


def make_messy(clean: Doc, rng: random.Random, min_iou: float = 0.97, min_color_iou: float = 0.95,
               ops: Optional[List[str]] = None, max_tries: int = 4, check_size: int = 256):
    """Draw a random recipe of corruptions and apply it. Returns (messy Doc, ops applied, scores).

    ``scores`` holds the shape IoU and colour IoU of the messy copy against the
    clean one. Primitives are always converted to paths (that is the mess the
    model must undo for primitive recovery); a final restart/shuffle is applied
    90% of the time so the model learns the canonical start, direction and order.
    Colour ops are drawn only when the drawing has more than one fill.
    ``check_size`` is the render size of the picture checks; training generates
    mess on the fly with 128 px checks, which cost a few milliseconds each.
    """
    from .render import prepare
    ref = prepare(clean, check_size)  # the clean side of every check below, rendered once
    table = dict(OPS)
    if len({s.fill for s in clean.shapes}) > 1:
        table.update(COLOR_OPS)
    for _ in range(max_tries):
        if ops is None:
            names = [k for k, (_, p) in table.items() if rng.random() < p]
            if not names:
                names = [rng.choice(list(table))]
        else:
            names = list(ops)
        rng.shuffle(names)
        if any(s.kind != "path" for s in clean.shapes):
            names = ["primitive_to_path"] + names
        if ops is None and rng.random() < 0.9:
            names.append("restart_shuffle")
        doc = clean
        applied = []
        for name in names:
            fn = op_primitive_to_path if name == "primitive_to_path" else \
                op_restart_shuffle if name == "restart_shuffle" else \
                COLOR_OPS[name][0] if name in COLOR_OPS else OPS[name][0]
            cand = fn(doc, rng)
            if name in GUARDED and not _ok(scores(quantize_doc(cand), ref, check_size), min_iou, min_color_iou):
                continue  # this op changed the picture too much on this drawing; skip it
            doc = cand
            applied.append(name)
        messy = quantize_doc(doc)
        if not messy.shapes:
            continue
        s = scores(messy, ref, check_size)
        if _ok(s, min_iou, min_color_iou):
            return messy, applied, s
    return None, [], {"iou": 0.0, "color_iou": 0.0, "color_err": 1.0}
