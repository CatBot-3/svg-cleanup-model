"""Evaluation on the plan's four axes: fidelity, complexity, construction quality, validity.

Fidelity has a shape part (IoU of coverage masks) and a colour part: colour
IoU is the fraction of inked pixels whose colour on white matches within 6% on
every channel, and colour error is the mean largest channel difference there.

Construction quality, in detail:

* ``anchors_at_extrema``: of the anchors touching a curve, the fraction whose
  tangent is horizontal or vertical. Designers put anchors at a curve's x/y
  extremes, where the tangent is axis-aligned; redundant mid-curve anchors
  lower this. Inflections and corners legitimately lower it too, so compare a
  method against the clean target's own value, not against 1.
* ``extrema_covered``: of the places where the outline reaches an x/y extreme,
  the fraction that carry an anchor. A significant extreme inside a segment
  (bulging more than half a grid unit past both ends) counts as a miss.
* ``smooth_preserved``: of the clean target's smooth anchors, the fraction where
  the output has no kink within 1.5 grid units (either a smooth output anchor
  there, or no anchor at all, i.e. the inside of a curve).
* ``spurious_corners``: output anchors with a kink that are more than 1.5 grid
  units from every corner of the target: the visible bumps that polylines and
  broken joins add. Zero for the target itself.
  For both, the kink tolerance grows as handles get shorter, because a short
  handle quantized to the grid can only point in a few directions.
* ``primitives_recovered``: of the target's circles and rects, the fraction
  present in the output as real elements. ``path_circles`` counts circles drawn
  as 4 cubics with handles near 0.5523 x radius (a traced circle).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Union

import numpy as np

from .doc import Doc, n_anchors, n_contours, n_tokens, to_svg
from .geometry import cubic_eval, cubic_extrema_ts, detect_circle, seg_points
from .normalize import NormalizeError, normalize
from .render import compare, render_alpha

AXIS_TOL_DEG = 3.0


def fidelity(a: Union[Doc, str], b: Union[Doc, str], size: int = 512) -> Dict[str, float]:
    """Shape IoU, RMSE of coverage, colour IoU and mean colour error (see render.compare)."""
    return compare(a, b, size)


def complexity(doc: Doc, raw_svg: Optional[str] = None) -> Dict[str, float]:
    out = {
        "anchors": n_anchors(doc),
        "contours": n_contours(doc),
        "elements": len(doc.shapes),
        "colours": len({s.fill.lower() for s in doc.shapes}),
        "primitives": sum(1 for s in doc.shapes if s.kind != "path"),
        "bytes": len(to_svg(doc).encode()),
        "tokens": n_tokens(doc),
    }
    if raw_svg is not None:
        out["raw_bytes"] = len(raw_svg.encode())
    return out


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.hypot(*u), np.hypot(*v)
    if nu < 1e-9 or nv < 1e-9:
        return 180.0
    c = float(np.clip(np.dot(u, v) / (nu * nv), -1, 1))
    return math.degrees(math.acos(c))


def _anchor_info(doc: Doc):
    """Per anchor: position, whether it touches a curve, its in/out tangent vectors."""
    out = []
    for sh in doc.shapes:
        if sh.kind != "path":
            continue
        for c in sh.contours:
            n = len(c.segs)
            anchors = c.anchors()
            starts = anchors
            for i in range(n):
                prev = c.segs[(i - 1) % n]
                nxt = c.segs[i]
                p = np.asarray(anchors[i], float)
                prev_pts = [np.asarray(q, float) for q in seg_points(starts[(i - 1) % n], prev)]
                next_pts = [np.asarray(q, float) for q in seg_points(starts[i], nxt)]
                t_in = next((p - q for q in reversed(prev_pts[:-1]) if np.hypot(*(p - q)) > 1e-9), np.zeros(2))
                t_out = next((q - p for q in next_pts[1:] if np.hypot(*(q - p)) > 1e-9), np.zeros(2))
                out.append({
                    "p": p, "curve": prev.kind == "C" or nxt.kind == "C",
                    "t_in": t_in, "t_out": t_out,
                    "in_curve": prev.kind == "C", "out_curve": nxt.kind == "C",
                })
    return out


def _axis_aligned(v: np.ndarray, tol: float = AXIS_TOL_DEG) -> bool:
    if not v.any():
        return False
    ang = math.degrees(math.atan2(abs(v[1]), abs(v[0])))
    return ang <= tol or ang >= 90 - tol


def _kinked(a, quant: float = 0.75) -> bool:
    """Tangent direction jumps at this anchor by more than grid rounding can explain.

    Rounding each control point to the grid moves it by up to ~0.7 units, which
    turns a handle (or line) of length L by up to atan(0.75 / L); a join counts
    as a kink only beyond 1 degree plus that slack on both sides.
    """
    li, lo = np.hypot(*a["t_in"]), np.hypot(*a["t_out"])
    if li < 1e-9 or lo < 1e-9:
        return True
    tol = 1.0 + math.degrees(math.atan2(quant, li)) + math.degrees(math.atan2(quant, lo))
    return _angle_deg(a["t_in"], a["t_out"]) > tol


def _smooth(a) -> bool:
    return a["curve"] and not _kinked(a)


def construction(doc: Doc, target: Optional[Doc] = None) -> Dict[str, Optional[float]]:
    g = doc.grid / 256.0
    info = _anchor_info(doc)
    curve_anchors = [a for a in info if a["curve"]]
    hits = 0
    for a in curve_anchors:
        tangents = ([a["t_in"]] if a["in_curve"] else []) + ([a["t_out"]] if a["out_curve"] else [])
        if any(_axis_aligned(t) for t in tangents):
            hits += 1
    misses = 0
    for sh in doc.shapes:
        if sh.kind != "path":
            continue
        for c in sh.contours:
            cur = c.start
            for s in c.segs:
                if s.kind == "C":
                    pts = seg_points(cur, s)
                    for t, ax in cubic_extrema_ts(*pts):
                        v = float(cubic_eval(*pts, t)[ax])
                        e0, e1 = pts[0][ax], pts[3][ax]
                        if (v > max(e0, e1) + 0.5 * g) or (v < min(e0, e1) - 0.5 * g):
                            misses += 1
                cur = s.end
    out: Dict[str, Optional[float]] = {
        "anchors_at_extrema": hits / len(curve_anchors) if curve_anchors else None,
        "extrema_covered": hits / (hits + misses) if (hits + misses) else None,
        "path_circles": float(sum(1 for sh in doc.shapes if sh.kind == "path"
                                  for c in sh.contours if detect_circle(c) is not None)),
        "smooth_preserved": None,
        "spurious_corners": None,
        "primitives_recovered": None,
    }
    if target is not None:
        r = 1.5 * g
        t_all = _anchor_info(target)
        t_smooth = [a for a in t_all if _smooth(a)]
        t_corner = np.stack([a["p"] for a in t_all if _kinked(a)]) if any(_kinked(a) for a in t_all) \
            else np.zeros((0, 2))
        P = np.stack([a["p"] for a in info]) if info else np.zeros((0, 2))
        if t_smooth:
            kept = 0
            for a in t_smooth:
                # no output anchor nearby means the output curve passes through
                # this spot without a join, which is smooth by construction
                if len(P) == 0:
                    kept += 1
                    continue
                d = np.hypot(*(P - a["p"]).T)
                k = int(np.argmin(d))
                if d[k] > r or not _kinked(info[k]):
                    kept += 1
            out["smooth_preserved"] = kept / len(t_smooth)
        spurious = 0
        for a in info:
            if _kinked(a) and (len(t_corner) == 0 or np.hypot(*(t_corner - a["p"]).T).min() > r):
                spurious += 1
        out["spurious_corners"] = float(spurious)
        prims = [s for s in target.shapes if s.kind != "path"]
        if prims:
            found = 0
            mine = [s for s in doc.shapes if s.kind != "path"]
            for p in prims:
                for m in mine:
                    if m.kind == p.kind and max(abs(x - y) for x, y in zip(m.params, p.params)) <= 1.5 * g:
                        found += 1
                        break
            out["primitives_recovered"] = found / len(prims)
    return out


def validity(svg_text: str, grid: int = 256):
    """(is_valid, Doc or None). Valid = parses, normalizes, and renders some ink."""
    try:
        doc = normalize(svg_text, grid, skip_strokes=False)
    except (NormalizeError, Exception):
        return False, None
    try:
        if render_alpha(doc, 64).max() <= 0:
            return False, doc
    except Exception:
        return False, doc
    return True, doc


def evaluate(output: Optional[Union[str, Doc]], messy: Doc, clean: Optional[Doc] = None,
             size: int = 512) -> Dict[str, Optional[float]]:
    """All metrics for one output. Fidelity is reported against the messy input
    (what the plan specifies) and, when known, against the clean target."""
    if isinstance(output, str):
        ok, doc = validity(output, messy.grid)
        raw = output
    else:
        ok, doc, raw = bool(output and output.shapes), output, None
    row: Dict[str, Optional[float]] = {"valid": float(ok)}
    if not ok or doc is None:
        row.update(iou_vs_input=0.0, color_iou_vs_input=0.0)
        if clean is not None:
            row.update(iou_vs_clean=0.0, color_iou_vs_clean=0.0)
        return row
    f_in = fidelity(doc, messy, size)
    row.update({"iou_vs_input": f_in["iou"], "rmse_vs_input": f_in["rmse"],
                "color_iou_vs_input": f_in["color_iou"], "color_err_vs_input": f_in["color_err"]})
    if clean is not None:
        f_cl = fidelity(doc, clean, size)
        row.update({"iou_vs_clean": f_cl["iou"], "rmse_vs_clean": f_cl["rmse"],
                    "color_iou_vs_clean": f_cl["color_iou"], "color_err_vs_clean": f_cl["color_err"]})
    row.update(complexity(doc, raw))
    row.update(construction(doc, clean))
    return row
