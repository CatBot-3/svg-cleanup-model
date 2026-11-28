"""Rewrite a normalized Doc into one standard form, so equal drawings get equal token sequences.

Why this matters: the training loss compares output and target token by token.
A square alone can be written 8 ways (4 start corners x 2 directions) and 5
contours can be listed in 120 orders; without a canonical form the model is
penalized for correct answers and learns to hedge between contradictory targets.

Rules:
1. Direction is fixed per role, not globally. Under SVG's nonzero fill rule a
   hole only cuts out if it winds opposite to the boundary around it, so outer
   contours (even nesting depth) run clockwise on screen and holes (odd depth)
   run counter-clockwise.
2. Each closed contour starts at its top-most anchor, ties broken by left-most.
3. Contours inside one path element are sorted by their start anchor. This is
   always safe: fill is computed from the summed winding of all contours of the
   element, which does not depend on their order.
4. Elements are reordered only where it cannot change the picture. Later
   elements paint over earlier ones, so two elements may swap only if they share
   a fill or their bounding boxes are disjoint. The order is a topological sort
   over the "must stay before" pairs, always emitting the smallest available key
   (Kahn's algorithm with a heap), which makes it deterministic.

Rule 1 assumes the drawing's fill matches its nesting (alternating filled and
empty regions). Some drawings rely on nonzero winding instead (two same-direction
overlapping contours). ``canonicalize`` therefore renders before and after; if
the pictures differ it falls back to keeping each contour's original direction
(rules 2 to 4 alone are always picture-preserving) and reports it.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .doc import Contour, Doc, Shape
from .geometry import (bboxes_overlap, contour_depths, contour_poly, reverse_contour,
                       rotate_contour, shape_bbox, signed_area)


@dataclass
class CanonInfo:
    reoriented: bool = True
    fallback: bool = False
    render_iou: float = 1.0
    render_maxdiff: float = 0.0


def _start_index(c: Contour) -> int:
    anchors = c.anchors()
    best = 0
    for i, (x, y) in enumerate(anchors):
        bx, by = anchors[best]
        if (y, x) < (by, bx):
            best = i
    # ties on the exact point (self-touching contour): pick the rotation whose
    # segment sequence sorts first, so the result is still unique
    ties = [i for i, p in enumerate(anchors) if p == anchors[best]]
    if len(ties) > 1:
        best = min(ties, key=lambda i: _contour_key(rotate_contour(c, i)))
    return best


def _contour_key(c: Contour) -> Tuple:
    flat: List[float] = []
    for s in c.segs:
        flat.append(0 if s.kind == "L" else 1)
        for p in s.pts:
            flat.extend(p)
    return (c.start[1], c.start[0], len(c.segs), tuple(flat))


def canonical_contours(contours: List[Contour], reorient: bool = True) -> List[Contour]:
    polys = [contour_poly(c) for c in contours]
    out = []
    if reorient:
        depths = contour_depths(contours, polys)
    for i, c in enumerate(contours):
        if reorient:
            area = signed_area(polys[i])
            want_cw = depths[i] % 2 == 0
            if (area > 0) != want_cw and area != 0:
                c = reverse_contour(c)
        c = rotate_contour(c, _start_index(c))
        out.append(c)
    out.sort(key=_contour_key)
    return out


def _shape_key(s: Shape) -> Tuple:
    x0, y0, _, _ = shape_bbox(s)
    if s.kind == "circle":
        cx, cy, r = s.params
        return (cy - r, cx, 1, s.params)
    if s.kind == "rect":
        return (s.params[1], s.params[0], 2, s.params)
    c0 = s.contours[0]
    return (c0.start[1], c0.start[0], 0, _contour_key(c0))


def _commute(a: Shape, b: Shape, ba, bb) -> bool:
    return a.fill == b.fill or not bboxes_overlap(ba, bb)


def order_shapes(shapes: List[Shape]) -> List[Shape]:
    n = len(shapes)
    boxes = [shape_bbox(s) for s in shapes]
    keys = [_shape_key(s) for s in shapes]
    succ = [[] for _ in range(n)]
    indeg = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if not _commute(shapes[i], shapes[j], boxes[i], boxes[j]):
                succ[i].append(j)
                indeg[j] += 1
    heap = [(keys[i], i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        _, i = heapq.heappop(heap)
        out.append(shapes[i])
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(heap, (keys[j], j))
    return out


def canonicalize_doc(doc: Doc, reorient: bool = True) -> Doc:
    shapes = []
    for s in doc.shapes:
        if s.kind == "path":
            shapes.append(Shape("path", canonical_contours(s.contours, reorient), (), s.fill, s.fill_rule))
        else:
            shapes.append(s.copy())
    return Doc(order_shapes(shapes), doc.grid)


def render_match(a: Doc, b: Doc, size: int = 256, tol: float = 0.02) -> Tuple[bool, float, float]:
    """True when two docs render to the same picture (up to anti-aliasing noise).

    Compares colour on white as well as coverage: reordering two overlapping
    shapes of different colours leaves the coverage unchanged but not the picture.
    """
    from .render import on_white, render_rgba
    ra, rb = render_rgba(a, size), render_rgba(b, size)
    A, B = ra[..., 3] > 0.5, rb[..., 3] > 0.5
    iou = float((A & B).sum() / max((A | B).sum(), 1))
    maxdiff = float(np.abs(on_white(ra) - on_white(rb)).max())
    # a handful of pixels may differ by more than tol where anti-aliased edges are
    # accumulated in a different order; the picture is the same if almost none do
    bad = float((np.abs(on_white(ra) - on_white(rb)).max(-1) > tol).mean())
    return (maxdiff <= tol + 1e-6 or (iou >= 0.9999 and bad < 2e-4)), iou, maxdiff


def canonicalize(doc: Doc, check: bool = True, size: int = 256) -> Tuple[Optional[Doc], CanonInfo]:
    """Canonical form plus a render check. Returns (None, info) if no safe form exists."""
    info = CanonInfo()
    out = canonicalize_doc(doc, reorient=True)
    if not check:
        return out, info
    ok, iou, md = render_match(doc, out, size)
    info.render_iou, info.render_maxdiff = iou, md
    if ok:
        return out, info
    info.reoriented, info.fallback = False, True
    out = canonicalize_doc(doc, reorient=False)
    ok, iou, md = render_match(doc, out, size)
    info.render_iou, info.render_maxdiff = iou, md
    return (out if ok else None), info
