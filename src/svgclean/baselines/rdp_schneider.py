"""Rule-based baseline: Ramer-Douglas-Peucker for straight runs, Schneider fitting for curves.

This mirrors DeepSVG's preprocessing. Per contour:

1. Split at corners: anchors where the incoming and outgoing tangents differ by
   more than ``corner_deg``. A contour with no corner is split at its first
   anchor and fitted with the same tangent at both ends, so the seam stays smooth.
2. A piece made only of lines is simplified with RDP. If RDP keeps several
   interior points and the polyline only turns gently (every turn below
   ``corner_deg``), it is a sampled curve rather than a polygon, so it goes to
   step 3 instead.
3. Any other piece is sampled densely and fitted with Schneider's algorithm
   ("An Algorithm for Automatically Fitting Digitized Curves", Graphics Gems,
   1990): least-squares cubic with fixed end tangents, Newton reparameterization,
   recursive split at the worst point.
4. Fitted cubics whose handles lie within ``tol / 2`` of their chord become lines.

``tol`` (grid units) is the slider that trades fidelity for simplicity.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ..doc import Contour, Doc, Seg, Shape
from ..geometry import anchor_tangents, circle_contour, rect_contour, seg_sample
from ..normalize import quantize_doc


# ---------------------------------------------------------------- RDP

def rdp(points: np.ndarray, eps: float) -> List[int]:
    """Indices of points kept by Ramer-Douglas-Peucker (endpoints always kept)."""
    keep = [0, len(points) - 1]
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i], points[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = points[i + 1:j]
        if L < 1e-12:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > eps:
            m = i + 1 + k
            keep.append(m)
            stack += [(i, m), (m, j)]
    return sorted(set(keep))


# ---------------------------------------------------------------- Schneider

def _unit(v):
    n = np.hypot(*v)
    return v / n if n > 1e-12 else v


def _bez(ctrl, t):
    t = np.asarray(t)[:, None]
    mt = 1 - t
    return mt ** 3 * ctrl[0] + 3 * mt ** 2 * t * ctrl[1] + 3 * mt * t ** 2 * ctrl[2] + t ** 3 * ctrl[3]


def _bez_d1(ctrl, t):
    t = np.asarray(t)[:, None]
    mt = 1 - t
    return 3 * mt ** 2 * (ctrl[1] - ctrl[0]) + 6 * mt * t * (ctrl[2] - ctrl[1]) + 3 * t ** 2 * (ctrl[3] - ctrl[2])


def _bez_d2(ctrl, t):
    t = np.asarray(t)[:, None]
    return 6 * (1 - t) * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + 6 * t * (ctrl[3] - 2 * ctrl[2] + ctrl[1])


def _chord_params(pts):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _generate(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    A1 = t1[None, :] * (3 * (1 - u) ** 2 * u)[:, None]
    A2 = t2[None, :] * (3 * (1 - u) * u ** 2)[:, None]
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    base = _bez(np.array([p0, p0, p3, p3]), u)
    tmp = pts - base
    X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg_len = np.hypot(*(p3 - p0))
    eps = 1e-6 * seg_len
    if abs(det) > 1e-12:
        al = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        ar = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    else:
        al = ar = 0.0
    if al < eps or ar < eps:  # degenerate least-squares solution: Wu/Barsky heuristic
        al = ar = seg_len / 3.0
    return np.array([p0, p0 + t1 * al, p3 + t2 * ar, p3])


def _reparam(ctrl, pts, u):
    d = _bez(ctrl, u) - pts
    d1, d2 = _bez_d1(ctrl, u), _bez_d2(ctrl, u)
    num = np.sum(d * d1, axis=1)
    den = np.sum(d1 * d1 + d * d2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = np.where(np.abs(den) > 1e-12, u - num / den, u)
    return np.clip(nu, 0, 1)


def _max_err(ctrl, pts, u):
    d = np.sum((_bez(ctrl, u) - pts) ** 2, axis=1)
    k = int(np.argmax(d))
    return float(d[k]), k


def fit_cubics(pts: np.ndarray, t1: np.ndarray, t2: np.ndarray, err2: float, depth: int = 0):
    """Schneider fit. t1 points into the curve from pts[0]; t2 points into it from pts[-1]."""
    if len(pts) == 2 or depth > 12:
        d = np.hypot(*(pts[-1] - pts[0])) / 3
        return [np.array([pts[0], pts[0] + t1 * d, pts[-1] + t2 * d, pts[-1]])]
    u = _chord_params(pts)
    ctrl = _generate(pts, u, t1, t2)
    e, split = _max_err(ctrl, pts, u)
    if e < err2:
        return [ctrl]
    if e < err2 * 4:
        for _ in range(20):
            u = _reparam(ctrl, pts, u)
            ctrl = _generate(pts, u, t1, t2)
            e, split = _max_err(ctrl, pts, u)
            if e < err2:
                return [ctrl]
    split = min(max(split, 1), len(pts) - 2)
    tc = _unit(pts[split - 1] - pts[split + 1])
    if not tc.any():
        tc = _unit(pts[split - 1] - pts[split])
    return (fit_cubics(pts[:split + 1], t1, tc, err2, depth + 1)
            + fit_cubics(pts[split:], -tc, t2, err2, depth + 1))


# ---------------------------------------------------------------- driver

def _sample_piece(start, segs, spacing: float) -> np.ndarray:
    pts = [np.asarray([start], float)]
    cur = start
    for s in segs:
        if s.kind == "L":
            L = math.hypot(s.end[0] - cur[0], s.end[1] - cur[1])
        else:
            L = float(np.sum(np.hypot(*np.diff(seg_sample(cur, s, 8), axis=0).T)))
        n = max(1, int(math.ceil(L / spacing)))
        pts.append(seg_sample(cur, s, n, include_start=False))
        cur = s.end
    out = np.concatenate(pts, axis=0)
    keep = np.concatenate([[True], np.hypot(*np.diff(out, axis=0).T) > 1e-9])
    return out[keep]


def _straight(ctrl, tol) -> bool:
    a, b = ctrl[0], ctrl[3]
    ab = b - a
    L = np.hypot(*ab)
    if L < 1e-9:
        return True
    for h in (ctrl[1], ctrl[2]):
        if abs(ab[0] * (h[1] - a[1]) - ab[1] * (h[0] - a[0])) / L > tol / 2:
            return False
        proj = np.dot(h - a, ab) / L
        if proj < -tol or proj > L + tol:
            return False
    return True


def _turns_gently(poly: np.ndarray, corner_deg: float) -> bool:
    v = np.diff(poly, axis=0)
    ang = np.degrees(np.abs(np.arctan2(v[1:, 0] * v[:-1, 1] - v[1:, 1] * v[:-1, 0],
                                       np.sum(v[1:] * v[:-1], axis=1))))
    return bool(len(ang)) and float(ang.max()) < corner_deg


def simplify_contour(c: Contour, tol: float, corner_deg: float = 30.0) -> Contour:
    n = len(c.segs)
    anchors = c.anchors()
    tans = anchor_tangents(c)
    corners = []
    for i, (ti, to) in enumerate(tans):
        cos = float(np.clip(np.dot(ti, to), -1, 1)) if ti.any() and to.any() else -1
        if math.degrees(math.acos(cos)) > corner_deg:
            corners.append(i)
    smooth_loop = not corners
    if smooth_loop:
        corners = [0]
    pieces = []
    for k, i in enumerate(corners):
        j = corners[(k + 1) % len(corners)]
        idx = list(range(i, j)) if j > i else list(range(i, n)) + list(range(0, j))
        pieces.append((i, [c.segs[m] for m in idx], idx))
    out: List[Seg] = []
    spacing = max(0.5, tol / 2)
    for i, segs, idx in pieces:
        start = anchors[i]
        if all(s.kind == "L" for s in segs):
            poly = np.asarray([start] + [s.end for s in segs], float)
            keep = rdp(poly, tol)
            if not (len(keep) > 4 and _turns_gently(poly[keep], corner_deg)):
                out += [Seg("L", (tuple(map(float, poly[m])),)) for m in keep[1:]]
                continue
        pts = _sample_piece(start, segs, spacing)
        if len(pts) < 2:
            continue
        t1 = tans[idx[0]][1]
        t2 = -tans[(idx[-1] + 1) % n][0]
        if smooth_loop:
            t2 = -tans[0][0]
        for ctrl in fit_cubics(pts, _unit(t1), _unit(t2), tol * tol):
            end = tuple(map(float, ctrl[3]))
            if _straight(ctrl, tol):
                out.append(Seg("L", (end,)))
            else:
                out.append(Seg("C", (tuple(map(float, ctrl[1])), tuple(map(float, ctrl[2])), end)))
    if not out:
        return c.copy()
    start = anchors[corners[0]]
    if out[-1].end != start:
        out[-1] = Seg(out[-1].kind, out[-1].pts[:-1] + (start,))
    return Contour(start, out)


def simplify_doc(doc: Doc, tol: float = 1.0, corner_deg: float = 30.0) -> Doc:
    shapes = []
    for sh in doc.shapes:
        if sh.kind == "path":
            cs = [simplify_contour(c, tol, corner_deg) for c in sh.contours]
            shapes.append(Shape("path", cs, (), sh.fill, sh.fill_rule))
        else:
            shapes.append(sh.copy())
    return quantize_doc(Doc(shapes, doc.grid))
