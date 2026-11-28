"""In-memory representation of a normalized SVG.

Every SVG in the project, clean or messy, is converted into a ``Doc``: a list of
filled shapes on a square integer grid (``grid`` x ``grid``), using only the
commands M, L, C and Z plus two primitives (circle, rect).

Invariant for every ``Contour``: it is closed and its closure is explicit, i.e.
``segs[-1].end == start``. A contour with n segments therefore has exactly n
anchors, and segment i runs from anchor i to anchor (i + 1) % n. The SVG writer
drops a final line segment that returns to the start, because ``Z`` already
draws it. Keeping the closure explicit internally makes rotating the start
point and reversing the direction simple list operations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

Point = Tuple[float, float]


@dataclass
class Seg:
    kind: str  # "L" or "C"
    pts: Tuple[Point, ...]  # L: (end,)  C: (c1, c2, end)

    @property
    def end(self) -> Point:
        return self.pts[-1]

    def copy(self) -> "Seg":
        return Seg(self.kind, tuple(self.pts))


@dataclass
class Contour:
    start: Point
    segs: List[Seg]

    def anchors(self) -> List[Point]:
        return [self.start] + [s.end for s in self.segs[:-1]]

    def copy(self) -> "Contour":
        return Contour(self.start, [s.copy() for s in self.segs])


@dataclass
class Shape:
    kind: str = "path"  # "path" | "circle" | "rect"
    contours: List[Contour] = field(default_factory=list)
    params: Tuple[float, ...] = ()  # circle: (cx, cy, r)   rect: (x, y, w, h)
    fill: str = "#000000"
    fill_rule: str = "nonzero"

    def copy(self) -> "Shape":
        return Shape(self.kind, [c.copy() for c in self.contours], tuple(self.params),
                     self.fill, self.fill_rule)


@dataclass
class Doc:
    shapes: List[Shape]
    grid: int = 256

    def copy(self) -> "Doc":
        return Doc([s.copy() for s in self.shapes], self.grid)


# ---------------------------------------------------------------- formatting

def _num(v: float) -> str:
    """Integers print without a decimal point; others with at most 2 decimals."""
    r = round(v)
    if abs(v - r) < 1e-6:
        return str(int(r))
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pt(p: Point) -> str:
    return f"{_num(p[0])} {_num(p[1])}"


def contour_d(c: Contour) -> str:
    parts = [f"M{_pt(c.start)}"]
    segs = c.segs
    if segs and segs[-1].kind == "L" and segs[-1].end == c.start:
        segs = segs[:-1]  # Z draws the closing line
    for s in segs:
        if s.kind == "L":
            parts.append(f"L{_pt(s.end)}")
        else:
            parts.append("C" + " ".join(_pt(p) for p in s.pts))
    parts.append("Z")
    return "".join(parts)


def shape_d(shape: Shape) -> str:
    return "".join(contour_d(c) for c in shape.contours)


def shape_to_svg(shape: Shape) -> str:
    fill = "" if shape.fill.lower() in ("#000000", "#000", "black") else f' fill="{shape.fill}"'
    if shape.kind == "circle":
        cx, cy, r = shape.params
        return f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r)}"{fill}/>'
    if shape.kind == "rect":
        x, y, w, h = shape.params
        return f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}"{fill}/>'
    rule = ' fill-rule="evenodd"' if shape.fill_rule == "evenodd" else ""
    return f'<path d="{shape_d(shape)}"{fill}{rule}/>'


def to_svg(doc: Doc, size: Optional[int] = None) -> str:
    """Serialize to a minimal SVG string (viewBox 0 0 grid grid)."""
    g = doc.grid
    wh = f' width="{size}" height="{size}"' if size else ""
    body = "".join(shape_to_svg(s) for s in doc.shapes)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {g} {g}"{wh}>{body}</svg>'


# ---------------------------------------------------------------- simple stats

def n_anchors(doc: Doc) -> int:
    return sum(len(c.segs) for s in doc.shapes if s.kind == "path" for c in s.contours)


def n_contours(doc: Doc) -> int:
    return sum(len(s.contours) if s.kind == "path" else 1 for s in doc.shapes)


def n_tokens(doc: Doc) -> int:
    """Sequence length under the planned custom tokenizer.

    One token per command, one per coordinate, one per element boundary, plus EOS:
    M/L = 3 tokens, C = 7, Z = 1, circle = 4, rect = 5.
    """
    t = 1
    for s in doc.shapes:
        t += 1
        if s.kind == "circle":
            t += 3
        elif s.kind == "rect":
            t += 4
        else:
            for c in s.contours:
                segs = c.segs
                if segs and segs[-1].kind == "L" and segs[-1].end == c.start:
                    segs = segs[:-1]
                t += 3 + 1 + sum(3 if g.kind == "L" else 7 for g in segs)
    return t


# ---------------------------------------------------------------- reading our own SVG back

_ELEM = None


def from_svg(svg: str) -> Doc:
    """Exact inverse of ``to_svg`` for SVGs this project wrote (absolute M/L/C/Z, plain attributes).

    About 10x faster than normalize(), which matters when tokenizing ~180k SVGs.
    Raises ValueError on anything else; use normalize() for arbitrary SVG.
    """
    import re
    global _ELEM
    if _ELEM is None:
        _ELEM = {
            "vb": re.compile(r'viewBox="0 0 (\d+) (\d+)"'),
            "el": re.compile(r"<(path|circle|rect)\b([^>]*)/>"),
            "attr": re.compile(r'([a-z-]+)="([^"]*)"'),
            "cmd": re.compile(r"([MLCZ])([^MLCZ]*)"),
        }
    m = _ELEM["vb"].search(svg)
    if not m:
        raise ValueError("not a project SVG (no 0-origin viewBox)")
    grid = int(m.group(1))
    shapes: List[Shape] = []
    for kind, attrs in _ELEM["el"].findall(svg):
        a = dict(_ELEM["attr"].findall(attrs))
        fill = a.get("fill", "#000000").lower()
        if kind == "circle":
            shapes.append(Shape("circle", [], (float(a["cx"]), float(a["cy"]), float(a["r"])), fill))
            continue
        if kind == "rect":
            shapes.append(Shape("rect", [], (float(a["x"]), float(a["y"]), float(a["width"]),
                                             float(a["height"])), fill))
            continue
        contours: List[Contour] = []
        start = None
        segs: List[Seg] = []
        for cmd, args in _ELEM["cmd"].findall(a["d"]):
            nums = [float(x) for x in args.split()]
            pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
            if cmd == "M":
                start, segs = pts[0], []
            elif cmd == "L":
                segs.append(Seg("L", (pts[0],)))
            elif cmd == "C":
                segs.append(Seg("C", tuple(pts)))
            else:  # Z
                if segs and segs[-1].end != start:
                    segs.append(Seg("L", (start,)))
                contours.append(Contour(start, segs))
                start, segs = None, []
        shapes.append(Shape("path", contours, (), fill,
                            "evenodd" if a.get("fill-rule") == "evenodd" else "nonzero"))
    return Doc(shapes, grid)
