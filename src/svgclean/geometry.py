"""Bezier and contour geometry used by canonicalization, corruptions, metrics and baselines."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from .doc import Contour, Point, Seg, Shape

KAPPA = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0  # 0.5523: handle length / radius for a 4-cubic circle


# ---------------------------------------------------------------- single segments

def lerp(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def cubic_eval(p0, p1, p2, p3, t):
    """Evaluate a cubic at scalar or array t. Returns (..., 2)."""
    t = np.asarray(t, dtype=float)[..., None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=float) for p in (p0, p1, p2, p3))
    mt = 1.0 - t
    return mt ** 3 * p0 + 3 * mt ** 2 * t * p1 + 3 * mt * t ** 2 * p2 + t ** 3 * p3


def cubic_deriv(p0, p1, p2, p3, t):
    t = np.asarray(t, dtype=float)[..., None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=float) for p in (p0, p1, p2, p3))
    mt = 1.0 - t
    return 3 * mt ** 2 * (p1 - p0) + 6 * mt * t * (p2 - p1) + 3 * t ** 2 * (p3 - p2)


def split_cubic(p0: Point, p1: Point, p2: Point, p3: Point, t: float):
    """De Casteljau split: returns ((p0, a, b, m), (m, c, d, p3)). Exact."""
    a = lerp(p0, p1, t)
    bc = lerp(p1, p2, t)
    d = lerp(p2, p3, t)
    b = lerp(a, bc, t)
    c = lerp(bc, d, t)
    m = lerp(b, c, t)
    return (p0, a, b, m), (m, c, d, p3)


def seg_points(start: Point, seg: Seg) -> Tuple[Point, ...]:
    """Full control polygon of a segment: (p0, p3) for L, (p0, p1, p2, p3) for C."""
    return (start,) + tuple(seg.pts)


def seg_sample(start: Point, seg: Seg, n: int = 8, include_start: bool = True) -> np.ndarray:
    """Sample a segment at n+1 evenly spaced parameters (n intervals)."""
    t0 = 0 if include_start else 1
    ts = np.arange(t0, n + 1) / n
    if seg.kind == "L":
        a, b = np.asarray(start, float), np.asarray(seg.end, float)
        return a + (b - a) * ts[:, None]
    return cubic_eval(start, *seg.pts, ts)


def seg_tangents(start: Point, seg: Seg) -> Tuple[np.ndarray, np.ndarray]:
    """Unit tangent at the start and at the end of a segment (direction of travel).

    For a cubic whose handle coincides with its anchor, the tangent comes from the
    next control point, as SVG renderers do.
    """
    pts = [np.asarray(p, float) for p in seg_points(start, seg)]

    def unit(v):
        n = np.hypot(*v)
        return v / n if n > 1e-9 else None

    t_in = None
    for q in pts[1:]:
        t_in = unit(q - pts[0])
        if t_in is not None:
            break
    t_out = None
    for q in reversed(pts[:-1]):
        t_out = unit(pts[-1] - q)
        if t_out is not None:
            break
    zero = np.zeros(2)
    return (t_in if t_in is not None else zero), (t_out if t_out is not None else zero)


def cubic_extrema_ts(p0, p1, p2, p3) -> List[Tuple[float, int]]:
    """Parameters t in (0, 1) where dx/dt = 0 (axis 0) or dy/dt = 0 (axis 1)."""
    out = []
    for ax in (0, 1):
        a0, a1, a2, a3 = p0[ax], p1[ax], p2[ax], p3[ax]
        # derivative / 3 = A t^2 + B t + C
        A = -a0 + 3 * a1 - 3 * a2 + a3
        B = 2 * (a0 - 2 * a1 + a2)
        C = a1 - a0
        roots = []
        if abs(A) < 1e-12:
            if abs(B) > 1e-12:
                roots = [-C / B]
        else:
            disc = B * B - 4 * A * C
            if disc >= 0:
                sq = math.sqrt(disc)
                roots = [(-B + sq) / (2 * A), (-B - sq) / (2 * A)]
        for r in roots:
            if 1e-6 < r < 1 - 1e-6:
                out.append((r, ax))
    return out


# ---------------------------------------------------------------- contours

def contour_poly(c: Contour, n: int = 8) -> np.ndarray:
    """Closed polyline approximation (first point not repeated at the end)."""
    pts = [np.asarray([c.start], float)]
    cur = c.start
    for s in c.segs:
        pts.append(seg_sample(cur, s, n if s.kind == "C" else 1, include_start=False))
        cur = s.end
    poly = np.concatenate(pts, axis=0)
    return poly[:-1] if len(poly) > 1 else poly


def signed_area(poly: np.ndarray) -> float:
    """Shoelace area. In SVG's y-down coordinates, positive means clockwise on screen."""
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def winding_number(pt: Sequence[float], poly: np.ndarray) -> int:
    """Winding number of a closed polyline around pt."""
    x, y = pt
    a = poly
    b = np.roll(poly, -1, axis=0)
    up = (a[:, 1] <= y) & (b[:, 1] > y)
    down = (a[:, 1] > y) & (b[:, 1] <= y)
    cross = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])
    return int(np.sum(up & (cross > 0)) - np.sum(down & (cross < 0)))


def bbox(poly: np.ndarray) -> Tuple[float, float, float, float]:
    return float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())


def shape_bbox(shape: Shape) -> Tuple[float, float, float, float]:
    if shape.kind == "circle":
        cx, cy, r = shape.params
        return cx - r, cy - r, cx + r, cy + r
    if shape.kind == "rect":
        x, y, w, h = shape.params
        return x, y, x + w, y + h
    polys = [contour_poly(c) for c in shape.contours]
    if not polys:
        return 0.0, 0.0, 0.0, 0.0
    allp = np.concatenate(polys, axis=0)
    return bbox(allp)


def bboxes_overlap(a, b, pad: float = 0.5) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def rotate_contour(c: Contour, k: int) -> Contour:
    """Make anchor k the start. Requires explicit closure (doc.py invariant)."""
    n = len(c.segs)
    k %= n
    if k == 0:
        return c.copy()
    anchors = c.anchors()
    segs = [s.copy() for s in c.segs[k:] + c.segs[:k]]
    return Contour(anchors[k], segs)


def reverse_contour(c: Contour) -> Contour:
    """Same anchors, opposite direction, same start anchor."""
    anchors = c.anchors()
    new = []
    for i in reversed(range(len(c.segs))):
        s = c.segs[i]
        target = anchors[i]
        if s.kind == "L":
            new.append(Seg("L", (target,)))
        else:
            c1, c2, _ = s.pts
            new.append(Seg("C", (c2, c1, target)))
    return Contour(c.start, new)


def contour_depths(contours: List[Contour], polys: List[np.ndarray] | None = None) -> List[int]:
    """Nesting depth of each contour: how many other contours contain it.

    A contour's containment is decided by majority vote over a few points sampled
    along it, so contours that touch at a point are still classified correctly.
    """
    if polys is None:
        polys = [contour_poly(c) for c in contours]
    boxes = [bbox(p) for p in polys]
    depths = []
    for i, pi in enumerate(polys):
        idx = np.linspace(0, len(pi) - 1, num=min(len(pi), 7), dtype=int)
        probes = pi[idx]
        d = 0
        for j, pj in enumerate(polys):
            if i == j:
                continue
            bi, bj = boxes[i], boxes[j]
            if bi[0] < bj[0] - 1e-9 or bi[1] < bj[1] - 1e-9 or bi[2] > bj[2] + 1e-9 or bi[3] > bj[3] + 1e-9:
                continue  # i's bbox is not inside j's bbox, so j cannot contain i
            inside = sum(1 for q in probes if winding_number(q, pj) != 0)
            if inside * 2 > len(probes):
                d += 1
        depths.append(d)
    return depths


def is_smooth_join(t_in: np.ndarray, t_out: np.ndarray, tol_deg: float = 2.0) -> bool:
    """True when the incoming and outgoing tangents at an anchor point the same way."""
    if not t_in.any() or not t_out.any():
        return False
    cosang = float(np.clip(np.dot(t_in, t_out), -1, 1))
    return math.degrees(math.acos(cosang)) <= tol_deg


def anchor_tangents(c: Contour) -> List[Tuple[np.ndarray, np.ndarray]]:
    """For each anchor i: (tangent arriving at it, tangent leaving it)."""
    n = len(c.segs)
    anchors = c.anchors()
    starts = [anchors[i] for i in range(n)]
    tans = [seg_tangents(starts[i], c.segs[i]) for i in range(n)]
    return [(tans[(i - 1) % n][1], tans[i][0]) for i in range(n)]


def circle_contour(cx: float, cy: float, r: float) -> Contour:
    """Four-cubic circle starting at the top anchor, clockwise on screen."""
    k = KAPPA * r
    top, right, bottom, left = (cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)
    segs = [
        Seg("C", ((cx + k, cy - r), (cx + r, cy - k), right)),
        Seg("C", ((cx + r, cy + k), (cx + k, cy + r), bottom)),
        Seg("C", ((cx - k, cy + r), (cx - r, cy + k), left)),
        Seg("C", ((cx - r, cy - k), (cx - k, cy - r), top)),
    ]
    return Contour(top, segs)


def rect_contour(x: float, y: float, w: float, h: float) -> Contour:
    return Contour((x, y), [Seg("L", ((x + w, y),)), Seg("L", ((x + w, y + h),)),
                            Seg("L", ((x, y + h),)), Seg("L", ((x, y),))])


def detect_circle(c: Contour, tol: float = 0.04):
    """If a contour is a 4-cubic circle (handles near 0.5523 r), return (cx, cy, r)."""
    if len(c.segs) != 4 or any(s.kind != "C" for s in c.segs):
        return None
    anchors = np.asarray(c.anchors(), float)
    center = anchors.mean(axis=0)
    radii = np.hypot(*(anchors - center).T)
    r = float(radii.mean())
    if r < 1 or np.abs(radii - r).max() > tol * r + 0.75:
        return None
    start = c.start
    for s in c.segs:
        p0 = np.asarray(start, float)
        p1, p2, p3 = (np.asarray(p, float) for p in s.pts)
        for h, a in ((p1, p0), (p2, p3)):
            ratio = np.hypot(*(h - a)) / r
            if abs(ratio - KAPPA) > tol + 0.75 / r:
                return None
        start = s.end
    return float(center[0]), float(center[1]), r
