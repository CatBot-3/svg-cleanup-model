"""Parse an arbitrary SVG into the project's normalized ``Doc`` form.

Steps, in order (following RefineSVG's normalization of SVG-Stack):

1. Parse with svgelements, which resolves groups, inherited styles, ``<use>``
   and transforms (``reify``), so every shape ends up in absolute user units.
2. Map the viewBox onto a square ``grid`` x ``grid`` canvas (aspect preserved,
   centered).
3. Rewrite every drawing command into M, L, C, Z: H/V become L, quadratics are
   degree-elevated to cubics (exact), arcs become cubics (approximate, at most
   90 degrees per piece), relative coordinates become absolute.
4. Keep ``<circle>`` and axis-aligned unrounded ``<rect>`` as primitives when
   ``keep_primitives`` is set; everything else becomes a path.
5. Quantize every coordinate to the integer grid, then drop what quantization
   made degenerate: zero-length segments and zero-area contours (Material
   Symbols ends many icons with a bare ``M x y Z`` that draws nothing).
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import svgelements as se

from .doc import Contour, Doc, Seg, Shape
from .geometry import contour_poly, signed_area


class NormalizeError(ValueError):
    pass


@dataclass
class NormalizeInfo:
    dropped_invisible: int = 0
    dropped_degenerate: int = 0
    had_stroke: bool = False
    had_opacity: bool = False
    had_arcs: bool = False
    warnings: List[str] = field(default_factory=list)


def _opacity(el) -> float:
    o = 1.0
    for key in ("opacity", "fill-opacity"):
        v = el.values.get(key)
        if v is None:
            continue
        try:
            o *= float(v)
        except (TypeError, ValueError):
            pass
    try:
        if el.fill is not None and el.fill.value is not None:
            o *= el.fill.opacity
    except AttributeError:
        pass
    return o


def _has_stroke(el) -> bool:
    st = getattr(el, "stroke", None)
    if st is None or st.value is None:
        return False
    w = getattr(el, "stroke_width", 1.0)
    try:
        return float(w) > 0
    except (TypeError, ValueError):
        return True


_ROOT = re.compile(r"<svg\b[^>]*>", re.S)
_ATTR = re.compile(r'\s(width|height|preserveAspectRatio)\s*=\s*("[^"]*"|\'[^\']*\')')
_SIZE = re.compile(r'\s(width|height)\s*=\s*["\']\s*([0-9.]+)\s*(px)?\s*["\']')


def viewbox_from_size(root_tag: str):
    """(width, height) from a root tag's numeric width/height attributes, else None."""
    vals = {k: float(v) for k, v, _ in _SIZE.findall(root_tag)}
    if vals.get("width", 0) > 0 and vals.get("height", 0) > 0:
        return vals["width"], vals["height"]
    return None


def _set_root_size(svg_text: str, grid: int) -> str:
    """Pin the root viewport to grid x grid so svgelements maps the viewBox onto the grid.

    svgelements bakes the viewBox-to-viewport transform into the coordinates it
    returns. Material Symbols declare width="48" with viewBox="0 -960 960 960", so
    without this the shapes would land in a 48 px box. Forcing the viewport to the
    grid (with the default xMidYMid meet) gives exactly the mapping we want:
    aspect preserved, centered, origin at the top-left of the grid.
    """
    m = _ROOT.search(svg_text)
    if not m:
        raise NormalizeError("no <svg> root")
    head = _ATTR.sub("", m.group(0))
    if "viewBox" not in head and "viewbox" not in head:
        # vectorizer output (VTracer, potrace) often has only width/height in pixels;
        # those then define the user coordinate system, so they become the viewBox
        vb = viewbox_from_size(m.group(0))
        if vb is None:
            raise NormalizeError("SVG has neither a viewBox nor a numeric width and height")
        head = head[:-1].rstrip("/") + f' viewBox="0 0 {vb[0]} {vb[1]}">'
    head = head[:-1].rstrip("/") + f' width="{grid}" height="{grid}">'
    if m.group(0).endswith("/>"):
        head = head[:-1] + "/>"
    return svg_text[:m.start()] + head + svg_text[m.end():]


class _Mapper:
    """Identity map with a hook for the scale factor (radii and sizes need it)."""

    def __init__(self, vb, grid: int):
        if vb is None:
            raise NormalizeError("SVG has no viewBox")
        w, h = float(vb.width), float(vb.height)
        if w <= 0 or h <= 0:
            raise NormalizeError("empty viewBox")
        self.s = grid / max(w, h)

    def __call__(self, p) -> Tuple[float, float]:
        return (float(p[0]), float(p[1]))


def _path_to_contours(path: se.Path, m: _Mapper, info: NormalizeInfo) -> List[Contour]:
    contours: List[Contour] = []
    start = None
    segs: List[Seg] = []

    def flush():
        nonlocal start, segs
        if start is not None and segs:
            if segs[-1].end != start:
                segs.append(Seg("L", (start,)))
            contours.append(Contour(start, segs))
        segs = []

    cur = None
    for s in path.segments():
        if isinstance(s, se.Move):
            flush()
            start = m(s.end)
            cur = start
            continue
        if isinstance(s, se.Close):
            if not segs:
                info.dropped_degenerate += 1  # "M x y Z": a subpath that draws nothing
            flush()
            cur = start
            continue
        if start is None:  # drawing without a leading move: start at segment start
            start = m(s.start)
            cur = start
        if not segs and cur != start:  # drawing resumed after Z without a move
            start = cur
        if isinstance(s, se.Line):
            segs.append(Seg("L", (m(s.end),)))
        elif isinstance(s, se.CubicBezier):
            segs.append(Seg("C", (m(s.control1), m(s.control2), m(s.end))))
        elif isinstance(s, se.QuadraticBezier):
            p0, q, p3 = m(s.start), m(s.control), m(s.end)
            c1 = (p0[0] + 2 / 3 * (q[0] - p0[0]), p0[1] + 2 / 3 * (q[1] - p0[1]))
            c2 = (p3[0] + 2 / 3 * (q[0] - p3[0]), p3[1] + 2 / 3 * (q[1] - p3[1]))
            segs.append(Seg("C", (c1, c2, p3)))
        elif isinstance(s, se.Arc):
            info.had_arcs = True
            # one cubic per started 90 degrees, so a full circle becomes the
            # standard 4 cubics with anchors at its extrema
            pieces = max(1, math.ceil(abs(float(s.sweep)) / (math.pi / 2) - 1e-6))
            for cb in s.as_cubic_curves(pieces):
                segs.append(Seg("C", (m(cb.control1), m(cb.control2), m(cb.end))))
        else:
            info.warnings.append(f"unknown segment {type(s).__name__}")
            segs.append(Seg("L", (m(s.end),)))
        cur = segs[-1].end
    flush()
    return contours


def _q(p, step: float = 1.0):
    return (round(p[0] / step) * step, round(p[1] / step) * step)


def quantize_contour(c: Contour, step: float = 1.0) -> Optional[Contour]:
    """Snap to the grid and remove zero-length segments. Returns None if nothing is left."""
    start = _q(c.start, step)
    out: List[Seg] = []
    cur = start
    for s in c.segs:
        pts = tuple(_q(p, step) for p in s.pts)
        if s.kind == "C" and all(p == cur for p in pts):
            continue
        if s.kind == "C" and pts[0] == cur and pts[1] == pts[2]:
            s2 = Seg("L", (pts[2],))  # both handles collapsed onto the anchors: a line
        else:
            s2 = Seg(s.kind, pts)
        if s2.kind == "L" and s2.end == cur:
            continue
        out.append(s2)
        cur = s2.end
    if not out:
        return None
    if out[-1].end != start:
        out.append(Seg("L", (start,)))
    return Contour(start, out)


def _degenerate(c: Contour, grid: int) -> bool:
    if len(c.segs) < 2:
        return True
    a = abs(signed_area(contour_poly(c)))
    return a < 0.5 * (grid / 256.0) ** 2


def quantize_doc(doc: Doc, step: float = 1.0, info: Optional[NormalizeInfo] = None) -> Doc:
    shapes = []
    for sh in doc.shapes:
        if sh.kind == "circle":
            cx, cy, r = (round(v / step) * step for v in sh.params)
            if r <= 0:
                continue
            shapes.append(Shape("circle", [], (cx, cy, r), sh.fill, sh.fill_rule))
        elif sh.kind == "rect":
            x, y, w, h = (round(v / step) * step for v in sh.params)
            if w <= 0 or h <= 0:
                continue
            shapes.append(Shape("rect", [], (x, y, w, h), sh.fill, sh.fill_rule))
        else:
            cs = []
            for c in sh.contours:
                qc = quantize_contour(c, step)
                if qc is None or _degenerate(qc, doc.grid):
                    if info is not None:
                        info.dropped_degenerate += 1
                    continue
                cs.append(qc)
            if cs:
                shapes.append(Shape("path", cs, (), sh.fill, sh.fill_rule))
    return Doc(shapes, doc.grid)


def normalize_svg(svg_text: str, grid: int = 256, keep_primitives: bool = True,
                  quantize: bool = True, skip_strokes: bool = True):
    """Return (Doc, NormalizeInfo). Raises NormalizeError if nothing visible remains."""
    info = NormalizeInfo()
    svg_text = _set_root_size(svg_text, grid)
    try:
        svg = se.SVG.parse(io.StringIO(svg_text), reify=True)
    except Exception as e:  # svgelements raises many types
        raise NormalizeError(f"parse failed: {e}") from e
    m = _Mapper(svg.viewbox, grid)
    shapes: List[Shape] = []
    for el in svg.elements():
        if not isinstance(el, se.Shape):
            continue
        if _has_stroke(el):
            info.had_stroke = True
            if skip_strokes:
                raise NormalizeError("stroked shapes are out of scope for v1")
        if el.fill is None or el.fill.value is None:
            info.dropped_invisible += 1
            continue
        op = _opacity(el)
        if op < 0.05:
            info.dropped_invisible += 1
            continue
        if op < 0.999:
            info.had_opacity = True
        fill = el.fill.hexrgb.lower()
        rule = "evenodd" if str(el.values.get("fill-rule", "")).strip() == "evenodd" else "nonzero"
        if keep_primitives and isinstance(el, se.Circle) and el.transform.is_identity() \
                and abs(float(el.rx) - float(el.ry)) < 1e-9:
            c = m((el.cx, el.cy))
            shapes.append(Shape("circle", [], (c[0], c[1], float(el.rx)), fill, rule))
            continue
        if keep_primitives and isinstance(el, se.Rect) and el.transform.is_identity() \
                and not el.rx and not el.ry:
            p = m((el.x, el.y))
            shapes.append(Shape("rect", [], (p[0], p[1], float(el.width),
                                             float(el.height)), fill, rule))
            continue
        path = abs(se.Path(el)) if not isinstance(el, se.Path) else abs(el)
        cs = _path_to_contours(path, m, info)
        if cs:
            shapes.append(Shape("path", cs, (), fill, rule))
    doc = Doc(shapes, grid)
    if quantize:
        doc = quantize_doc(doc, 1.0, info)
    if not doc.shapes:
        raise NormalizeError("nothing visible after normalization")
    return doc, info


def normalize(svg_text: str, grid: int = 256, **kw) -> Doc:
    return normalize_svg(svg_text, grid, **kw)[0]
